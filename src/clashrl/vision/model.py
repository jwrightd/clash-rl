"""A small learned detector: rectified picture in, one building list out.

Design, and why
---------------
The output is unusual for a detector: every building sits on an integer tile
of a known 44x44 grid, has one of a few fixed footprint sizes, and buildings
never overlap. So instead of boxes, the network answers one question per
tile: "does a building have its top-left tile here, and which one?"

* Input. The screenshot is warped to a top-down view of the ground with a
  fixed number of pixels per tile (`dataset.make_input`). The game's camera
  is orthographic, so this is an exact, zoom-independent normalisation: a
  tile is always the same k x k pixels, wherever the base is on screen and
  whatever the zoom. Buildings rise above the ground, so in this view they
  lean toward tile (0, 0); a few padding tiles before tile 0 keep the tops of
  buildings near the top corner in the picture.
* Backbone. A plain convolutional network that reduces resolution by exactly
  k, giving one feature vector per tile, followed by a few residual blocks
  (two of them dilated) so each tile sees about +-9 tiles: enough for the
  largest footprint (4x4), its lean, and its neighbours (wall pieces are
  drawn differently depending on which neighbours they join).
* Heads, per tile: `cls` (no building / which building starts here), `level`
  (read only where a building starts, and only among the levels that
  building has) and `occ` (is this tile covered by any footprint; used only
  as an extra training signal).
* Decoding is not learned: candidates (tile, building, probability) are taken
  best first and kept when their footprint is inside the map and free
  (`decode_grid`). The result is a list of `Placement`, the same thing the
  simulator loads.

Fully convolutional, about 0.5 M weights at the default width: it trains in
minutes on a laptop, and translation equivariance means a building learned in
one place is known everywhere. The class list, footprint sizes and level
ranges come from `catalog.building_catalog()` (so from `clashrl.stats`) and
are stored in the checkpoint; nothing about the building set is hard-coded.

This model learns only what its training pictures show. Trained on the
synthetic renderer alone it does not transfer to real screenshots (the
renderer does not draw the game's art); it needs labelled real screenshots,
many more than the exemplar matcher does. See `exemplar` for the path that
works from a handful of labels.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .dataset import InputSpec, make_input

N = MAP_SIZE


@dataclass(frozen=True)
class DetectorConfig:
    px_per_tile: int = 8        # must be a power of two, at least 2
    pad_lo: int = 4
    pad_hi: int = 1
    width: int = 64
    blocks: int = 5
    threshold: float = 0.5

    @property
    def spec(self) -> InputSpec:
        return InputSpec(self.px_per_tile, self.pad_lo, self.pad_hi)


class _Block(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        return F.relu(x + self.n2(self.c2(y)))


class Detector(nn.Module):
    def __init__(self, catalog: Catalog | None = None, config: DetectorConfig = DetectorConfig()):
        super().__init__()
        self.catalog = catalog or building_catalog()
        self.config = config
        k, w = config.px_per_tile, config.width
        if k < 2 or k & (k - 1):
            raise ValueError("px_per_tile must be a power of two")
        layers, ch, out = [], 3, max(w // 4, 16)
        for _ in range(int(np.log2(k))):                   # each stage halves the resolution
            layers += [nn.Conv2d(ch, out, 3, padding=1, bias=False), nn.GroupNorm(8, out), nn.ReLU(),
                       nn.Conv2d(out, out, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, out), nn.ReLU()]
            ch, out = out, min(out * 2, w)
        layers += [nn.Conv2d(ch, w, 3, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU()]
        self.stem = nn.Sequential(*layers)
        self.body = nn.Sequential(*[_Block(w, dilation=2 if i % 2 else 1) for i in range(config.blocks)])
        self.cls_head = nn.Conv2d(w, 1 + len(self.catalog), 1)
        self.level_head = nn.Conv2d(w, self.catalog.top_level, 1)
        self.occ_head = nn.Conv2d(w, 1, 1)
        nn.init.constant_(self.cls_head.bias, 0.0)
        with torch.no_grad():
            self.cls_head.bias[0] = 3.0                    # most tiles start nothing
        valid = torch.zeros(len(self.catalog), self.catalog.top_level, dtype=torch.bool)
        for i, top in enumerate(self.catalog.max_levels):
            valid[i, :top] = True
        self.register_buffer("valid_levels", valid, persistent=False)

    # ---------------------------------------------------------------- core

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """image (B, 3, S, S) -> per-tile logits: cls (B, 1+K, 44, 44),
        level (B, L, 44, 44), occ (B, 44, 44)."""
        f = self.body(self.stem(image))
        lo = self.config.pad_lo
        f = f[:, :, lo:lo + N, lo:lo + N]
        return {"cls": self.cls_head(f), "level": self.level_head(f), "occ": self.occ_head(f)[:, 0]}

    def loss(self, out: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cls = F.cross_entropy(out["cls"], target["cls"])
        occ = F.binary_cross_entropy_with_logits(out["occ"], target["occ"])
        anchors = target["cls"] > 0
        if anchors.any():
            logits = out["level"].permute(0, 2, 3, 1)[anchors]                     # (A, L)
            logits = logits.masked_fill(~self.valid_levels[target["cls"][anchors] - 1], -1e4)
            level = F.cross_entropy(logits, target["level"][anchors])
        else:
            level = out["level"].sum() * 0.0
        # anchors are ~3% of tiles: weight the terms so none is drowned out
        return {"loss": cls * 20.0 + level + occ, "cls": cls, "level": level, "occ": occ}

    # ----------------------------------------------------------- inference

    @torch.no_grad()
    def predict(self, image: torch.Tensor, threshold: float | None = None) -> list[tuple[list[Placement], list[float]]]:
        """Rectified pictures (B, 3, S, S) -> a decoded (layout, scores) per picture."""
        self.eval()
        out = self(image)
        prob = out["cls"].softmax(dim=1).cpu().numpy()
        level = out["level"].cpu().numpy()
        thr = self.config.threshold if threshold is None else threshold
        return [decode_grid(prob[b], level[b], self.catalog, thr) for b in range(prob.shape[0])]

    def parse(self, image, corners) -> tuple[list[Placement], list[float]]:
        """Screenshot + map corners -> (layout, score of each placement)."""
        x = make_input(image, corners, self.config.spec)[None]
        return self.predict(x.to(next(self.parameters()).device))[0]

    # -------------------------------------------------------------- saving

    def save(self, path: str | Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "detector", "config": asdict(self.config), "catalog": self.catalog.to_dict(),
                    "state": {k: v.cpu() for k, v in self.state_dict().items()}, "extra": extra}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(Catalog.from_dict(blob["catalog"]), DetectorConfig(**blob["config"]))
        model.load_state_dict(blob["state"])
        return model.eval()


def decode_grid(cls_prob: np.ndarray, level_logits: np.ndarray, catalog: Catalog,
                threshold: float = 0.5) -> tuple[list[Placement], list[float]]:
    """Per-tile class probabilities -> a legal layout.

    cls_prob (1+K, 44, 44) and level_logits (L, 44, 44) are indexed
    [channel, tile y, tile x]; channel 0 of cls_prob is "nothing starts here".
    Candidates above `threshold` are taken best first; one is kept when its
    footprint lies inside the map and none of its tiles is taken. The level is
    the most likely one among the levels the building has."""
    k, ys, xs = np.nonzero(cls_prob[1:] >= threshold)
    order = np.argsort(-cls_prob[1:][k, ys, xs], kind="stable")
    occ = np.zeros((N, N), dtype=bool)                     # [y, x]
    layout, scores = [], []
    for j in order:
        i, y, x = int(k[j]), int(ys[j]), int(xs[j])
        s = catalog.sizes[i]
        if x + s > N or y + s > N or occ[y:y + s, x:x + s].any():
            continue
        occ[y:y + s, x:x + s] = True
        level = int(np.argmax(level_logits[:catalog.max_levels[i], y, x])) + 1
        layout.append(Placement(catalog.names[i], x, y, level))
        scores.append(float(cls_prob[1 + i, y, x]))
    return layout, scores


def train(model: Detector, batches, steps: int, lr: float = 2e-3, device: str = "cpu",
          log_every: int = 0, log=print, max_seconds: float = 0.0) -> list[float]:
    """Run `steps` optimisation steps over `batches` (an iterable of collated
    examples, cycled as needed), stopping early after `max_seconds` if given.
    Returns the loss at every step."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 2), pct_start=0.15)
    losses: list[float] = []
    started = time.monotonic()
    while len(losses) < steps:
        for batch in batches:
            if max_seconds and time.monotonic() - started > max_seconds:
                log(f"time limit reached after {len(losses)} steps")
                return losses
            batch = {k: v.to(device) for k, v in batch.items()}
            parts = model.loss(model(batch["image"]), batch)
            opt.zero_grad(set_to_none=True)
            parts["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(parts["loss"].item())
            if log_every and len(losses) % log_every == 0:
                log(f"step {len(losses):5d}/{steps}  loss {np.mean(losses[-log_every:]):.3f}  "
                    f"(cls {parts['cls'].item():.4f} level {parts['level'].item():.3f} occ {parts['occ'].item():.3f})")
            if len(losses) >= steps:
                break
    return losses
