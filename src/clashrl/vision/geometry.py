"""Map geometry: where each tile of the 44x44 village is in a screenshot.

A screenshot is tied to the map by the pixel positions of the map's four
corners: tile corners (0,0), (44,0), (44,44), (0,44), which appear as the top,
right, bottom and left points of the diamond (x grows right-down, y grows
left-down, exactly like `iso()` in the replay viewer).

Pixel coordinates are continuous with the origin at the image's top-left
corner: pixel (i, j) covers [i, i+1) x [j, j+1), so its centre is (i+.5, j+.5).

Four point pairs define a homography (a plane-to-plane projective map). The
game camera is orthographic, so in practice the map is affine and the
homography's projective part only absorbs small errors in the corners.

Only numpy and torch are used (torch for the resampling, Pillow for image IO).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..world import MAP_SIZE

CORNER_ORDER = ("top", "right", "bottom", "left")
# Tile coordinates of the four corners, in CORNER_ORDER.
TILE_CORNERS = np.array([[0, 0], [MAP_SIZE, 0], [MAP_SIZE, MAP_SIZE], [0, MAP_SIZE]], dtype=np.float64)


def corners_to_array(corners) -> np.ndarray:
    """Accepts the label format ({"top": [x, y], ...}) or a 4x2 sequence in
    top, right, bottom, left order. Returns a (4, 2) float array."""
    if isinstance(corners, dict):
        corners = [corners[k] for k in CORNER_ORDER]
    arr = np.asarray(corners, dtype=np.float64)
    if arr.shape != (4, 2):
        raise ValueError(f"expected 4 corner points, got shape {arr.shape}")
    return arr


def corners_to_dict(corners) -> dict[str, list[float]]:
    arr = corners_to_array(corners)
    return {k: [round(float(arr[i, 0]), 2), round(float(arr[i, 1]), 2)] for i, k in enumerate(CORNER_ORDER)}


def parse_corners(text: str) -> np.ndarray:
    """"x,y x,y x,y x,y" (top right bottom left) -> (4, 2) array."""
    pts = [[float(v) for v in tok.split(",")] for tok in text.replace(";", " ").split()]
    return corners_to_array(pts)


def fit_homography(src, dst) -> np.ndarray:
    """3x3 matrix H with H @ [src, 1] ~ [dst, 1] (least squares for >4 points).

    Standard DLT with Hartley normalisation so pixel-sized numbers stay well
    conditioned.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    def norm(p):
        c = p.mean(0)
        s = math.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    ts, td = norm(src), norm(dst)
    a = apply_homography(ts, src)
    b = apply_homography(td, dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ h @ ts
    return h / h[2, 2]


def apply_homography(h: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    out = flat @ h[:2, :2].T + h[:2, 2]
    w = flat @ h[2, :2] + h[2, 2]
    return (out / w[:, None]).reshape(pts.shape)


@dataclass
class MapGeometry:
    """Tile <-> pixel mapping for one screenshot."""

    corners: np.ndarray  # (4, 2) pixels: top, right, bottom, left

    def __post_init__(self):
        self.corners = corners_to_array(self.corners)
        self.tile_to_px = fit_homography(TILE_CORNERS, self.corners)
        self.px_to_tile = np.linalg.inv(self.tile_to_px)

    def tile_to_pixel(self, tiles) -> np.ndarray:
        """Tile coordinates (float, corner-based) -> pixel positions."""
        return apply_homography(self.tile_to_px, tiles)

    def pixel_to_tile(self, pixels) -> np.ndarray:
        return apply_homography(self.px_to_tile, pixels)

    def tile_axes(self, at=(MAP_SIZE / 2, MAP_SIZE / 2)) -> tuple[np.ndarray, np.ndarray]:
        """Screen vectors of one tile step along +x and along +y near `at`."""
        at = np.asarray(at, dtype=np.float64)
        p = self.tile_to_pixel(np.stack([at, at + (1, 0), at + (0, 1)]))
        return p[1] - p[0], p[2] - p[0]

    def tile_size(self) -> tuple[float, float]:
        """(width, height) in pixels of one tile's diamond at the map centre."""
        ex, ey = self.tile_axes()
        return float(np.linalg.norm(ex - ey)), float(np.linalg.norm(ex + ey))

    def footprint_polygon(self, x: float, y: float, size: float, lift: float = 0.0) -> np.ndarray:
        """Pixel corners (top, right, bottom, left) of a size x size footprint.
        `lift` raises it by that many tile-heights (screen up)."""
        t = np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], dtype=np.float64)
        p = self.tile_to_pixel(t)
        if lift:
            p[:, 1] -= lift * self.tile_size()[1]
        return p

    def scaled(self, sx: float, sy: float | None = None) -> "MapGeometry":
        """The same camera after resizing the image by (sx, sy)."""
        return MapGeometry(self.corners * np.array([sx, sx if sy is None else sy]))


def tiles_in_view(corners, width: int, height: int, samples: int = 4) -> np.ndarray:
    """(44, 44) array, [x, y]: the share (0..1) of each tile's ground that
    lies inside a `width` x `height` picture whose map corners are `corners`.

    Layout screenshots are wider than tall and the map's diamond is taller
    than the picture, so the tiles around the map's top corner (0, 0) and
    bottom corner (43, 43) are usually cut off: whatever stands there cannot
    be seen, and a parse says nothing about it. A sprite rises above its
    tiles, so a building on tiles that are in view at the picture's top edge
    may still show only its foot."""
    geom = MapGeometry(corners)
    sub = (np.arange(samples) + 0.5) / samples
    gx, gy = np.meshgrid(np.arange(MAP_SIZE), np.arange(MAP_SIZE), indexing="ij")
    share = np.zeros((MAP_SIZE, MAP_SIZE))
    for a in sub:
        for b in sub:
            p = geom.tile_to_pixel(np.stack([gx + a, gy + b], axis=-1).reshape(-1, 2).astype(np.float64))
            inside = (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)
            share += inside.reshape(MAP_SIZE, MAP_SIZE)
    return share / samples ** 2


# --------------------------------------------------------------- resampling

def to_tensor(image) -> torch.Tensor:
    """PIL image or HxWx3 uint8 array -> float tensor (3, H, W) in [0, 1]."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = np.array(arr[:, :, :3], copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def warp(image, out_to_px: np.ndarray, out_w: int, out_h: int, supersample: int | None = None) -> torch.Tensor:
    """Resample `image` onto an out_h x out_w grid.

    `out_to_px` is a 3x3 homography from output pixel coordinates to source
    pixel coordinates. Returns a float tensor (3, out_h, out_w) in [0, 1];
    samples that fall outside the source image are 0.

    When the output is coarser than the source, each output pixel averages
    `supersample`^2 bilinear taps (chosen from the local scale when None), so
    shrinking does not alias.
    """
    src = image if isinstance(image, torch.Tensor) else to_tensor(image)
    _, h, w = src.shape
    if supersample is None:
        c = np.array([out_w / 2, out_h / 2])
        p = apply_homography(out_to_px, np.stack([c, c + (1, 0), c + (0, 1)]))
        area = abs(np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0]])))
        supersample = int(min(max(math.ceil(math.sqrt(area) - 0.25), 1), 4))
    s = supersample
    m = torch.as_tensor(out_to_px, dtype=torch.float64)
    xs = (torch.arange(out_w * s, dtype=torch.float64) + 0.5) / s
    ys = (torch.arange(out_h * s, dtype=torch.float64) + 0.5) / s
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    den = m[2, 0] * gx + m[2, 1] * gy + m[2, 2]
    px = (m[0, 0] * gx + m[0, 1] * gy + m[0, 2]) / den
    py = (m[1, 0] * gx + m[1, 1] * gy + m[1, 2]) / den
    grid = torch.stack([px / w * 2 - 1, py / h * 2 - 1], dim=-1).float()[None]
    out = F.grid_sample(src[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if s > 1:
        out = F.avg_pool2d(out, s)
    return out[0]


def topdown_matrix(geom: MapGeometry, px_per_tile: int, pad_lo: int = 0) -> np.ndarray:
    """Output pixel -> source pixel for a top-down view where tile (x, y)
    covers the px_per_tile square at column pad_lo + x, row pad_lo + y."""
    k = float(px_per_tile)
    out_to_tile = np.array([[1 / k, 0, -pad_lo], [0, 1 / k, -pad_lo], [0, 0, 1]], dtype=np.float64)
    return geom.tile_to_px @ out_to_tile


def rectify(image, geom: MapGeometry, px_per_tile: int = 8, pad_lo: int = 0, pad_hi: int = 0,
            supersample: int | None = None) -> torch.Tensor:
    """Top-down view of the ground plane: (3, G*k, G*k) with G = pad_lo + 44 +
    pad_hi tiles per side and k pixels per tile. Columns follow tile x, rows
    follow tile y. `pad_lo` tiles are added before tile 0 on both axes (this is
    where the tops of buildings near the top corner land), `pad_hi` after 43."""
    n = (pad_lo + MAP_SIZE + pad_hi) * px_per_tile
    return warp(image, topdown_matrix(geom, px_per_tile, pad_lo), n, n, supersample)


@dataclass(frozen=True)
class IsoFrame:
    """A canonical isometric view: the screenshot rescaled so every tile is
    tile_w x tile_h pixels and the map's top corner sits at a fixed place.
    Buildings stay upright, so sprites cut from different screenshots line up.
    """

    tile_w: int = 16
    tile_h: int = 12
    headroom: int = 4   # tile-heights of space kept above the top corner
    margin: int = 1     # tiles of space on the other three sides

    @property
    def width(self) -> int:
        return (MAP_SIZE + 2 * self.margin) * self.tile_w

    @property
    def height(self) -> int:
        return (MAP_SIZE + self.headroom + self.margin) * self.tile_h

    @property
    def tile_to_frame(self) -> np.ndarray:
        hw, hh = self.tile_w / 2, self.tile_h / 2
        ox = self.width / 2
        oy = self.headroom * self.tile_h
        return np.array([[hw, -hw, ox], [hh, hh, oy], [0, 0, 1]], dtype=np.float64)

    def project(self, tiles) -> np.ndarray:
        return apply_homography(self.tile_to_frame, tiles)

    def geometry(self) -> MapGeometry:
        """The MapGeometry of an image already in this frame."""
        return MapGeometry(self.project(TILE_CORNERS))


def shift_corners(corners, shift: tuple[int, int], frame: IsoFrame) -> np.ndarray:
    """Map corners moved by `shift` frame pixels of `frame`: the corners at
    which a picture's sprites stand where they stood `shift` pixels away."""
    if tuple(shift) == (0, 0):
        return np.asarray(corners, dtype=np.float64)
    dx, dy = shift[0] / frame.tile_w, shift[1] / frame.tile_h
    delta = np.array([dx + dy, dy - dx])
    n = MAP_SIZE
    return MapGeometry(corners).tile_to_pixel(np.array([[0, 0], [n, 0], [n, n], [0, n]], dtype=np.float64) + delta)


def to_iso_frame(image, geom: MapGeometry, frame: IsoFrame = IsoFrame(), supersample: int | None = None) -> torch.Tensor:
    """Warp a screenshot into the canonical isometric frame: (3, H, W)."""
    frame_to_px = geom.tile_to_px @ np.linalg.inv(frame.tile_to_frame)
    return warp(image, frame_to_px, frame.width, frame.height, supersample)


def footprint_crop(image, geom: MapGeometry, x: int, y: int, size: int, headroom: float = 2.0,
                   tile_w: int = 24, tile_h: int | None = None) -> torch.Tensor:
    """Upright screen-space crop of one footprint with `headroom` tile-heights
    of space above it (buildings are drawn above their tiles). The crop is
    size*tile_w wide and (size + headroom)*tile_h tall; the footprint diamond
    touches the left, right and bottom edges."""
    tile_h = tile_h if tile_h is not None else round(tile_w * 0.75)
    hw, hh = tile_w / 2, tile_h / 2
    # Crop pixel -> tile: invert the iso projection anchored at this footprint.
    ox = size * hw                     # footprint's top corner is centred
    oy = headroom * tile_h
    tile_to_crop = np.array([[hw, -hw, ox - hw * x + hw * y], [hh, hh, oy - hh * x - hh * y], [0, 0, 1]])
    crop_to_px = geom.tile_to_px @ np.linalg.inv(tile_to_crop)
    return warp(image, crop_to_px, size * tile_w, int(round((size + headroom) * tile_h)))
