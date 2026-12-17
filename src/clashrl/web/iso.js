// Shared isometric drawing code for the replay viewer and the base editor.
//
// This file is inlined into both pages at build time (see clashrl/web/__init__.py),
// so each page stays one self-contained HTML file and both draw identically.
// Everything here is drawn in code: there are no image assets.
//
// It is a classic script: the declarations below are page globals. A page
// calls useCanvas(canvas) once, then layoutView() + the draw functions.

// ================================================================ state
let board = null;   // the canvas being drawn on
let c = null;       // its 2D context (`let`: withContext() swaps it to draw into caches)
let DPR = 1, N = 44, TW = 16, TH = 8, U = 16, OX = 0, OY = 0;
let animFrame = 0;  // drives small flicker animations (fuses)
const view = { zoom: 1, panX: 0, panY: 0 };

function useCanvas(canvas) { board = canvas; c = canvas.getContext("2d"); }

const NICE = (s) => String(s).replace(/_/g, " ");

// Short label for things that have no art: "air_defense" -> "AD", "tesla" -> "Tes".
function shortLabel(name) {
  const words = String(name).split(/[_\s]+/).filter(Boolean);
  if (!words.length) return "?";
  if (words.length === 1) return words[0][0].toUpperCase() + words[0].slice(1, 3);
  return words.slice(0, 3).map((w) => w[0].toUpperCase()).join("");
}

// ================================================================ colors
const _shadeCache = new Map();
function shade(hex, f) {
  const key = hex + f;
  if (_shadeCache.has(key)) return _shadeCache.get(key);
  const n = parseInt(hex.slice(1), 16);
  const cl = (v) => Math.max(0, Math.min(255, Math.round(v * f)));
  const out = `rgb(${cl((n >> 16) & 255)},${cl((n >> 8) & 255)},${cl(n & 255)})`;
  _shadeCache.set(key, out);
  return out;
}
const pal = (hex) => ({ base: hex, top: shade(hex, 1.12), left: shade(hex, 0.9), right: shade(hex, 0.7) });
const P = {
  stone: pal("#b8b0a0"), wallStone: pal("#aaa69d"), cream: pal("#ecdcb6"), wood: pal("#9c6232"),
  plank: pal("#c28a4e"), roof: pal("#cc4a2e"), roofBlue: pal("#4d78bd"), iron: pal("#43464e"),
  gold: pal("#f6c632"), purple: pal("#b34fd0"), dirt: pal("#c29d63"), slate: pal("#6d6a7c"),
};
const OUTLINE = "rgba(30, 20, 10, .45)";

// One color per category: generic (art-less) buildings and editor outlines use it.
const CATEGORY_COLORS = { town_hall: "#f6c632", defense: "#e8674a", trap: "#d05fd6", wall: "#d9d5cc",
  resource: "#e8c05a", other: "#6fc3e0" };
const categoryColor = (cat) => CATEGORY_COLORS[cat] || "#9fb0c0";
const CATEGORY_PAL = { town_hall: P.cream, defense: pal("#9aa3b5"), trap: pal("#6a6272"), wall: P.wallStone,
  resource: pal("#d9b85a"), other: P.stone };

const TROOP_COLORS = { barbarian: "#f5c93a", archer: "#ee5cb6", giant: "#f08c32", wall_breaker: "#e8e8e8",
  goblin: "#6fce4a", balloon: "#e2483d", wizard: "#5c8df0", lightning_spell: "#7fd4ff" };
// Troops this file has no color for get the next unused one, in order of first use.
const _EXTRA_COLORS = ["#4fc3f7", "#b39ddb", "#ff8a65", "#4db6ac", "#fff176", "#a1887f", "#90caf9", "#c5e1a5"];
const _assignedColors = new Map();
function troopColor(name) {
  if (TROOP_COLORS[name]) return TROOP_COLORS[name];
  if (!_assignedColors.has(name)) _assignedColors.set(name, _EXTRA_COLORS[_assignedColors.size % _EXTRA_COLORS.length]);
  return _assignedColors.get(name);
}

// ================================================================ projection
// Tile (x, y, z) -> screen. x grows right-down, y grows left-down, z is up
// (in half-tile units). This is the classic 2:1 isometric diamond.
// `fit` sizes the map to fill the canvas in both directions (the editor uses
// it; the viewer keeps its width-based scale).
function layoutView(fit = false) {
  let base = board.width / (N + 6);
  if (fit) base = Math.min(board.width / (N + 3), (2 * board.height) / (N + 5));
  TW = base * view.zoom; TH = TW / 2; U = TW;
  OX = board.width / 2 + view.panX * DPR;
  OY = board.height / 2 - (N * TH) / 2 + view.panY * DPR + TH * 1.5;
}
const iso = (x, y, z = 0) => [OX + ((x - y) * TW) / 2, OY + ((x + y) * TH) / 2 - z * TH];
function unIso(sx, sy) {
  const a = (sx - OX) / (TW / 2), b = (sy - OY) / (TH / 2);
  return [(a + b) / 2, (b - a) / 2];
}
// Zoom and pan so the given things fill the canvas: `boxes` is a list of
// [x, y, size] footprints (size 0 for a point). The fit is made on what they
// cover on screen, so a base that leaves the corners of its bounding square
// empty is shown larger. `pad` tiles of ground stay visible around them,
// `topPx` canvas pixels stay clear above (a HUD), and the view never goes
// further out than the whole map or further in than `maxZoom`.
function fitBoxes(boxes, fit = false, maxZoom = 2.5, pad = 3, topPx = 0) {
  view.zoom = 1; view.panX = view.panY = 0;
  layoutView(fit);
  if (!boxes.length) return;
  // Screen position in tile units: u = x - y runs right, v = x + y runs down.
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const [x, y, s] of boxes) {
    u0 = Math.min(u0, x - (y + s)); u1 = Math.max(u1, x + s - y);
    v0 = Math.min(v0, x + y); v1 = Math.max(v1, x + y + 2 * s);
  }
  u0 -= pad; u1 += pad; v0 -= pad + 6; v1 += pad;   // 6: about three tiles of height for the art
  const z = Math.min(board.width / (((u1 - u0) * TW) / 2), (board.height - topPx) / (((v1 - v0) * TH) / 2));
  view.zoom = Math.min(maxZoom, Math.max(1, z));
  layoutView(fit);
  const cx = OX + (((u0 + u1) / 2) * TW) / 2, cy = OY + (((v0 + v1) / 2) * TH) / 2;
  view.panX = (board.width / 2 - cx) / DPR;
  view.panY = ((board.height + topPx) / 2 - cy) / DPR;
  layoutView(fit);
}
// Wheel zoom that keeps the point under the cursor fixed. Works for any view
// whose screen position is `center + pan + zoom * something`.
function wheelZoom(v, e, rect, min = 0.6, max = 4) {
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const old = v.zoom, z = Math.min(max, Math.max(min, old * Math.exp(-e.deltaY * 0.0015)));
  const k = z / old;
  v.panX = mx - rect.width / 2 - (mx - (rect.width / 2 + v.panX)) * k;
  v.panY = my - rect.height / 2 - (my - (rect.height / 2 + v.panY)) * k;
  v.zoom = z;
}

// ================================================================ primitives
function poly(pts, fill, stroke = OUTLINE) {
  c.beginPath(); c.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
  c.closePath();
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke(); }
}
// Axis-aligned box on footprint (x, y, w, d) from height z0 to z0 + h.
function box(x, y, w, d, z0, h, p) {
  const Nt = iso(x, y, z0 + h), Et = iso(x + w, y, z0 + h), St = iso(x + w, y + d, z0 + h), Wt = iso(x, y + d, z0 + h);
  const Eb = iso(x + w, y, z0), Sb = iso(x + w, y + d, z0), Wb = iso(x, y + d, z0);
  poly([Wt, St, Sb, Wb], p.left);
  poly([St, Et, Eb, Sb], p.right);
  poly([Nt, Et, St, Wt], p.top);
}
function pyramid(x, y, w, d, z0, h, p) {
  const Nb = iso(x, y, z0), Eb = iso(x + w, y, z0), Sb = iso(x + w, y + d, z0), Wb = iso(x, y + d, z0);
  const A = iso(x + w / 2, y + d / 2, z0 + h);
  poly([Nb, Eb, A], p.top); poly([Wb, Nb, A], p.top);
  poly([Wb, Sb, A], p.left); poly([Sb, Eb, A], p.right);
}
function cylinder(cx, cy, r, z0, h, p) {
  const rx = r * TW * 0.7071, ry = rx / 2;
  const [bx, by] = iso(cx, cy, z0), [tx, ty] = iso(cx, cy, z0 + h);
  const g = c.createLinearGradient(bx - rx, 0, bx + rx, 0);
  g.addColorStop(0, p.top); g.addColorStop(0.45, p.left); g.addColorStop(1, p.right);
  c.beginPath(); c.ellipse(bx, by, rx, ry, 0, 0, Math.PI); c.lineTo(tx - rx, ty); c.lineTo(tx + rx, ty); c.closePath();
  c.fillStyle = g; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
  c.beginPath(); c.ellipse(tx, ty, rx, ry, 0, 0, Math.PI * 2); c.fillStyle = p.top; c.fill(); c.stroke();
}
function sphere(cx, cy, z, r, light, dark) {
  const [sx, sy] = iso(cx, cy, z), R = r * U * 0.7071;
  const g = c.createRadialGradient(sx - R * 0.35, sy - R * 0.4, R * 0.1, sx, sy, R);
  g.addColorStop(0, light); g.addColorStop(1, dark);
  c.beginPath(); c.arc(sx, sy, R, 0, Math.PI * 2); c.fillStyle = g; c.fill();
  c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
}
function groundEllipse(cx, cy, r, fill, stroke, z = 0) {
  const [sx, sy] = iso(cx, cy, z), rx = r * TW * 0.7071;
  c.beginPath(); c.ellipse(sx, sy, rx, rx / 2, 0, 0, Math.PI * 2);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.stroke(); }
}
// A piece of a ring on the ground around (cx, cy): from angle a0 to a1
// (radians; 0 points along +x, pi/2 along +y), between r0 and r1 tiles out.
// An air sweeper's cone is one of these.
function groundSector(cx, cy, r0, r1, a0, a1, fill, stroke, z = 0) {
  const n = Math.max(4, Math.ceil(Math.abs(a1 - a0) / 0.12));
  c.beginPath();
  for (let i = 0; i <= n; i++) {
    const a = a0 + ((a1 - a0) * i) / n, [sx, sy] = iso(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1, z);
    if (i) c.lineTo(sx, sy); else c.moveTo(sx, sy);
  }
  for (let i = n; i >= 0; i--) {
    const a = a0 + ((a1 - a0) * i) / n, [sx, sy] = iso(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0, z);
    c.lineTo(sx, sy);
  }
  c.closePath();
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.stroke(); }
}
function circle(x, y, r, fill, stroke) {
  c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke(); }
}
function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
function lerp(a, b, p) { return a + (b - a) * p; }
// Run a draw function against another 2D context (primitives use `c`).
function withContext(ctx, fn) { const saved = c; c = ctx; try { fn(); } finally { c = saved; } }

function outlinedText(text, x, y, size, align = "center", color = "#fff") {
  c.font = `800 ${size}px ui-rounded, "SF Pro Rounded", "Arial Rounded MT Bold", system-ui, sans-serif`;
  c.textAlign = align; c.textBaseline = "middle"; c.lineJoin = "round";
  c.strokeStyle = "rgba(0,0,0,.85)"; c.lineWidth = size * 0.22; c.strokeText(text, x, y);
  c.fillStyle = color; c.fillText(text, x, y);
}
function star(cx, cy, R, filled) {
  c.beginPath();
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? R * 0.45 : R;
    c.lineTo(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr);
  }
  c.closePath();
  c.fillStyle = filled ? "#ffd23f" : "rgba(30,30,30,.55)"; c.fill();
  c.strokeStyle = filled ? "#8a5a00" : "rgba(0,0,0,.6)"; c.lineWidth = Math.max(1.5, R * 0.12); c.stroke();
}

// ================================================================ ground (cached)
let ground = null, groundKey = "";
const TREES = (() => {
  const rand = rng(7), out = [];
  for (let i = 0; i < 900; i++) {
    const x = -14 + rand() * (44 + 28), y = -14 + rand() * (44 + 28);
    if (x > -1.2 && x < 45.2 && y > -1.2 && y < 45.2) continue;
    out.push({ x, y, s: 0.75 + rand() * 0.6, v: rand() });
  }
  return out.sort((a, b) => a.x + a.y - (b.x + b.y));
})();

function drawGround() {
  const key = `${board.width}x${board.height}:${N}:${TW}:${view.panX}:${view.panY}`;
  if (ground && groundKey === key) { c.drawImage(ground, 0, 0); return; }
  ground = ground || document.createElement("canvas");
  ground.width = board.width; ground.height = board.height;
  const real = c;
  // Draw into the cache using the same primitives.
  const gc = ground.getContext("2d");
  withContext(gc, () => {
    gc.fillStyle = "#2f5e28"; gc.fillRect(0, 0, ground.width, ground.height);
    // Dirt rim just outside the village.
    poly([iso(-1, -1), iso(N + 1, -1), iso(N + 1, N + 1), iso(-1, N + 1)], "#3d7330", null);
    // Grass checkerboard.
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) {
      poly([iso(x, y), iso(x + 1, y), iso(x + 1, y + 1), iso(x, y + 1)],
        ((x >> 1) + (y >> 1)) & 1 ? "#86c047" : "#8fc84e", null);
    }
    poly([iso(0, 0), iso(N, 0), iso(N, N), iso(0, N)], null, "rgba(20,40,10,.35)");
    // Forest around the village.
    for (const t of TREES) {
      const [sx, sy] = iso(t.x, t.y);
      if (sx < -U * 2 || sx > ground.width + U * 2 || sy < -U * 3 || sy > ground.height + U * 2) continue;
      const s = t.s * U;
      gc.fillStyle = "rgba(0,0,0,.18)";
      gc.beginPath(); gc.ellipse(sx, sy, s * 0.5, s * 0.22, 0, 0, Math.PI * 2); gc.fill();
      gc.fillStyle = "#6b4a2a"; gc.fillRect(sx - s * 0.06, sy - s * 0.45, s * 0.12, s * 0.45);
      const greens = t.v < 0.5 ? ["#2a6127", "#357a2f", "#4a9440"] : ["#2f6a2a", "#3d8434", "#55a046"];
      [[0, -0.75, 0.42], [-0.22, -0.55, 0.32], [0.22, -0.55, 0.32]].forEach(([dx, dy, r], i) => {
        gc.fillStyle = greens[i === 0 ? 1 : 0];
        gc.beginPath(); gc.arc(sx + dx * s, sy + dy * s, r * s, 0, Math.PI * 2); gc.fill();
      });
      gc.fillStyle = greens[2];
      gc.beginPath(); gc.arc(sx - s * 0.1, sy - s * 0.88, s * 0.16, 0, Math.PI * 2); gc.fill();
    }
  });
  groundKey = key;
  real.drawImage(ground, 0, 0);
}

// ================================================================ buildings
// A building is {name, category, x, y, size} (+ id for rubble). Heights are in
// half-tile units. Names without an entry in BUILDING_ART get genericBuilding.
const TOPZ = { town_hall: 4.6, cannon: 1.6, archer_tower: 4.1, mortar: 1.5, wall: 1.3, gold_mine: 2.2,
  elixir_collector: 2.4, gold_storage: 2.4, elixir_storage: 2.6, barracks: 2.4, army_camp: 0.9,
  builder_hut: 1.8, clan_castle: 2.8, laboratory: 2.6, air_defense: 2.9, wizard_tower: 4.4,
  spell_factory: 2.0, hero_hall: 3.6, bomb: 0.9, giant_bomb: 1.3, air_bomb: 1.9, spring_trap: 0.7 };
const MUZZLE_Z = { cannon: 0.9, archer_tower: 3.0, mortar: 1.0, air_defense: 2.2, wizard_tower: 3.9 };
const genericHeight = (b) => (b.category === "trap" ? 0.25 : (b.size || 1) <= 1 ? 0.7 : 0.7 + 0.25 * b.size);
// Height at which to float a health bar (or a label) above a building.
const topZ = (b) => TOPZ[b.name] || genericHeight(b) + 1;

function plate(b) {
  const s = b.size, x = b.x, y = b.y;
  poly([iso(x + 0.08, y + 0.08), iso(x + s - 0.08, y + 0.08), iso(x + s - 0.08, y + s - 0.08), iso(x + 0.08, y + s - 0.08)],
    "rgba(70, 100, 35, .35)", null);
}
function flag(cx, cy, z0, z1, color, len = 0.45) {
  const [fx, fy] = iso(cx, cy, z0), [px, py] = iso(cx, cy, z1);
  c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, U * 0.05);
  c.beginPath(); c.moveTo(fx, fy); c.lineTo(px, py); c.stroke();
  poly([[px, py], [px + U * len, py + U * len * 0.27], [px, py + U * len * 0.54]], color);
}
// `lit`: the fuse is burning (a trap that has been set off), so the spark flickers.
function bombBall(cx, cy, z, r, lit = false) {
  sphere(cx, cy, z, r, "#6a6a72", "#131316");
  const [sx, sy] = iso(cx, cy, z), R = r * U * 0.7071;
  c.strokeStyle = "#c8a060"; c.lineWidth = Math.max(1, U * 0.05);
  c.beginPath(); c.moveTo(sx + R * 0.3, sy - R * 0.85); c.lineTo(sx + R * 0.75, sy - R * 1.45); c.stroke();
  if (lit) {
    const big = animFrame & 1;
    circle(sx + R * 0.8, sy - R * 1.5, Math.max(2, R * (big ? 0.75 : 0.5)), "rgba(255, 190, 60, .45)");
    circle(sx + R * 0.8, sy - R * 1.5, Math.max(1, R * 0.32), big ? "#fff3b0" : "#ff7a1e");
  } else circle(sx + R * 0.8, sy - R * 1.5, Math.max(1, R * 0.28), "#ffb52e");
}
// An air bomb in flight: a small red balloon carrying a bomb, at height z.
function airBombFlying(x, y, z, lit = true) {
  const [sx, sy] = iso(x, y, z), [bx, by] = iso(x, y, z + 1.0);
  c.strokeStyle = "#e9dfc8"; c.lineWidth = Math.max(1, U * 0.04);
  c.beginPath(); c.moveTo(sx, sy); c.lineTo(bx, by); c.stroke();
  bombBall(x, y, z, 0.3, lit);
  sphere(x, y, z + 1.1, 0.38, "#ff9c92", "#c22a22");
}

const BUILDING_ART = {
  town_hall(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.6, P.stone);
    box(x + 0.6, y + 0.6, s - 1.2, s - 1.2, 0.6, 1.5, P.cream);
    poly([iso(x + 1.6, y + s - 0.6, 0.6), iso(x + 2.4, y + s - 0.6, 0.6), iso(x + 2.4, y + s - 0.6, 1.45),
          iso(x + 1.6, y + s - 0.6, 1.45)], "#6a4322");
    poly([iso(x + s - 0.6, y + 1.3, 1.1), iso(x + s - 0.6, y + 1.9, 1.1), iso(x + s - 0.6, y + 1.9, 1.6),
          iso(x + s - 0.6, y + 1.3, 1.6)], "#5b8fd6");
    pyramid(x + 0.4, y + 0.4, s - 0.8, s - 0.8, 2.1, 1.8, P.roof);
    sphere(cx, cy, 4.0, 0.2, "#fff1a6", "#c99a10");
    const [fx, fy] = iso(cx, cy, 4.1), [px, py] = iso(cx, cy, 5.0);
    c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, U * 0.05);
    c.beginPath(); c.moveTo(fx, fy); c.lineTo(px, py); c.stroke();
    poly([[px, py], [px + U * 0.45, py + U * 0.12], [px, py + U * 0.24]], "#f6c632");
  },
  cannon(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.45, P.plank);
    box(x + 0.6, y + 0.6, s - 1.2, s - 1.2, 0.45, 0.12, P.stone);
    cylinder(cx, cy, 0.55, 0.57, 0.22, P.iron);
    const [dx, dy] = ctx.aim || [0.7071, 0.7071];
    const [ax, ay] = iso(cx, cy, 0.9), [ex, ey] = iso(cx + dx * 1.15, cy + dy * 1.15, 1.0);
    c.lineCap = "round";
    c.strokeStyle = "#24262b"; c.lineWidth = U * 0.3; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
    c.strokeStyle = "#5c606a"; c.lineWidth = U * 0.1; c.beginPath(); c.moveTo(ax, ay - U * 0.05); c.lineTo(ex, ey - U * 0.05); c.stroke();
    c.lineCap = "butt";
    circle(ex, ey, U * 0.12, "#0d0d0f");
  },
  archer_tower(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.4, P.stone);
    for (const [lx, ly] of [[0.55, 0.55], [s - 0.85, 0.55], [0.55, s - 0.85], [s - 0.85, s - 0.85]])
      box(x + lx, y + ly, 0.3, 0.3, 0.4, 2.0, P.wood);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 2.4, 0.3, P.plank);
    const [hx, hy] = iso(cx + 0.3, cy + 0.3, 2.95);
    circle(hx, hy, U * 0.16, "#f2c28c", OUTLINE);
    c.fillStyle = "#ff57b5"; c.beginPath(); c.arc(hx, hy - U * 0.03, U * 0.17, Math.PI, 0); c.fill();
    for (const [lx, ly] of [[0.45, 0.45], [s - 0.6, 0.45], [0.45, s - 0.6], [s - 0.6, s - 0.6]])
      box(x + lx, y + ly, 0.15, 0.15, 2.7, 0.6, P.wood);
    pyramid(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 3.3, 1.0, P.roof);
  },
  mortar(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 1.1, 0, 0.5, P.stone);
    groundEllipse(cx, cy, 0.8, "#5b5245", null, 0.5);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      sphere(cx + Math.cos(a) * 0.95, cy + Math.sin(a) * 0.95, 0.6, 0.18, "#d8cfa8", "#9b8f68");
    }
    cylinder(cx, cy, 0.45, 0.4, 0.65, P.iron);
    groundEllipse(cx, cy, 0.3, "#0b0b0c", null, 1.05);
  },
  wall(b, ctx) {
    const x = b.x, y = b.y;
    if (ctx.wallE) box(x + 0.5, y + 0.3, 1.0, 0.4, 0, 0.65, P.wallStone);
    if (ctx.wallS) box(x + 0.3, y + 0.5, 0.4, 1.0, 0, 0.65, P.wallStone);
    box(x + 0.2, y + 0.2, 0.6, 0.6, 0, 0.95, P.wallStone);
  },
  gold_mine(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.5, y + 0.5, s - 1, s - 1, 0, 0.85, P.wood);
    poly([iso(x + 1.1, y + s - 0.5, 0), iso(x + 1.9, y + s - 0.5, 0), iso(x + 1.9, y + s - 0.5, 0.6),
          iso(x + 1.1, y + s - 0.5, 0.6)], "#2b1a0c");
    sphere(cx, cy, 1.15, 0.5, "#fff3a0", "#c8930c");
    sphere(cx + 0.45, cy - 0.15, 0.95, 0.22, "#fff3a0", "#c8930c");
    sphere(cx - 0.2, cy + 0.45, 0.95, 0.2, "#fff3a0", "#c8930c");
  },
  elixir_collector(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 0.85, 0, 0.4, P.stone);
    box(cx - 0.95, cy - 0.08, 0.16, 0.16, 0.4, 1.4, P.wood);
    box(cx + 0.79, cy - 0.08, 0.16, 0.16, 0.4, 1.4, P.wood);
    sphere(cx, cy, 1.25, 0.72, "#ffd0ff", "#a12bbd");
    box(cx - 0.95, cy - 0.08, 1.9, 0.16, 1.8, 0.15, P.wood);
  },
  gold_storage(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.4, y + 0.4, s - 0.8, s - 0.8, 0, 1.1, P.plank);
    box(x + 0.37, y + 0.37, s - 0.74, s - 0.74, 0.45, 0.14, P.iron);
    sphere(cx, cy, 1.45, 0.75, "#fff3a0", "#d09a10");
    sphere(cx + 0.5, cy + 0.2, 1.25, 0.3, "#fff3a0", "#d09a10");
  },
  elixir_storage(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 1.05, 0, 0.3, P.iron);
    cylinder(cx, cy, 0.92, 0.3, 1.3, P.purple);
    const [hx, hy] = iso(cx - 0.35, cy + 0.35, 0.5), [hx2, hy2] = iso(cx - 0.35, cy + 0.35, 1.4);
    c.strokeStyle = "rgba(255,220,255,.7)"; c.lineWidth = U * 0.09;
    c.beginPath(); c.moveTo(hx, hy); c.lineTo(hx2, hy2); c.stroke();
    cylinder(cx, cy, 0.95, 1.6, 0.16, P.iron);
    cylinder(cx, cy, 0.3, 1.76, 0.2, P.iron);
  },
  barracks(b) {
    const x = b.x, y = b.y, s = b.size;
    plate(b);
    box(x + 0.45, y + 0.45, s - 0.9, s - 0.9, 0, 1.05, P.stone);
    poly([iso(x + 1.15, y + s - 0.45, 0), iso(x + 1.85, y + s - 0.45, 0), iso(x + 1.85, y + s - 0.45, 0.7),
          iso(x + 1.15, y + s - 0.45, 0.7)], "#5a3a1e");
    pyramid(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 1.05, 1.1, P.roof);
  },
  army_camp(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    groundEllipse(cx, cy, 1.8, "#c9a66b", OUTLINE);
    groundEllipse(cx, cy, 1.4, "#93c452", null);
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2;
      sphere(cx + Math.cos(a) * 1.6, cy + Math.sin(a) * 1.6, 0.12, 0.13, "#ddd4bf", "#8e8676");
    }
    const [fx, fy] = iso(cx, cy, 0.05);
    c.strokeStyle = "#5a3a1e"; c.lineWidth = U * 0.1;
    c.beginPath(); c.moveTo(fx - U * 0.25, fy - U * 0.05); c.lineTo(fx + U * 0.25, fy + U * 0.05);
    c.moveTo(fx - U * 0.2, fy + U * 0.08); c.lineTo(fx + U * 0.2, fy - U * 0.08); c.stroke();
    circle(fx, fy - U * 0.18, U * 0.16, "#ff8a1e"); circle(fx, fy - U * 0.22, U * 0.09, "#ffe14d");
  },
  builder_hut(b) {
    const x = b.x, y = b.y, s = b.size;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.75, P.plank);
    pyramid(x + 0.22, y + 0.22, s - 0.44, s - 0.44, 0.75, 0.8, P.roofBlue);
  },
  clan_castle(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 1.4, P.stone);
    const m = 0.42;
    for (const [mx, my] of [[0.35, 0.35], [s - 0.35 - m, 0.35], [0.35, s - 0.35 - m], [s - 0.35 - m, s - 0.35 - m],
                            [cx - x - m / 2, 0.35], [0.35, cy - y - m / 2], [s - 0.35 - m, cy - y - m / 2], [cx - x - m / 2, s - 0.35 - m]])
      box(x + mx, y + my, m, m, 1.4, 0.35, P.stone);
    const [fx, fy] = iso(cx, cy, 1.4), [px, py] = iso(cx, cy, 2.7);
    c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, U * 0.05);
    c.beginPath(); c.moveTo(fx, fy); c.lineTo(px, py); c.stroke();
    poly([[px, py], [px + U * 0.5, py + U * 0.14], [px, py + U * 0.28]], "#d43b2e");
  },
  laboratory(b) {
    const x = b.x, y = b.y, s = b.size;
    plate(b);
    box(x + 0.45, y + 0.45, s - 0.9, s - 0.9, 0, 0.95, P.stone);
    sphere(x + s / 2, y + s / 2, 1.35, 0.78, "#d2f3ff", "#2f7fc1");
  },
  // ---- buildings the simulator is growing into (names are best guesses; anything
  // else falls through to genericBuilding).
  air_defense(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.5, P.stone);
    box(x + 0.7, y + 0.7, s - 1.4, s - 1.4, 0.5, 0.5, P.wood);
    for (const [ox, oy] of [[-0.42, -0.1], [0.1, -0.42], [0.25, 0.25]]) {
      cylinder(cx + ox, cy + oy, 0.2, 1.0, 1.1, P.cream);
      const [tx, ty] = iso(cx + ox, cy + oy, 2.1), w = 0.2 * TW * 0.7071;
      poly([[tx - w, ty], [tx + w, ty], [tx, ty - U * 0.42]], "#d43b2e");
    }
  },
  wizard_tower(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 1.05, 0, 0.6, P.stone);
    cylinder(cx, cy, 0.8, 0.6, 1.2, pal("#8f8a96"));
    cylinder(cx, cy, 0.6, 1.8, 1.0, pal("#a59fb0"));
    cylinder(cx, cy, 0.85, 2.8, 0.25, P.stone);
    sphere(cx, cy, 3.75, 0.5, "#f1d6ff", "#7a2fc0");
  },
  spell_factory(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 1.15, 0, 0.5, P.stone);
    cylinder(cx, cy, 0.95, 0.5, 0.75, P.iron);
    groundEllipse(cx, cy, 0.8, "#c05ae0", null, 1.25);
    sphere(cx - 0.25, cy + 0.1, 1.5, 0.16, "#f6dcff", "#b34fd0");
    sphere(cx + 0.3, cy - 0.2, 1.75, 0.11, "#f6dcff", "#b34fd0");
  },
  hero_hall(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const gold = ["#fff1a6", "#c99a10"];
    const pillar = (lx, ly) => {
      box(x + lx, y + ly, 0.42, 0.42, 0.35, 1.3, P.cream);
      sphere(x + lx + 0.21, y + ly + 0.21, 1.85, 0.2, gold[0], gold[1]);
    };
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.35, P.stone);              // dais
    pillar(0.3, 0.3);
    box(x + 0.9, y + 0.9, s - 1.8, s - 1.8, 0.35, 1.3, P.slate);            // the hall
    const fy = y + s - 0.9, mid = x + s / 2;                                // its front (left) face
    poly([iso(mid - 0.32, fy, 0.35), iso(mid + 0.32, fy, 0.35), iso(mid + 0.32, fy, 1.15), iso(mid, fy, 1.4),
          iso(mid - 0.32, fy, 1.15)], "#2a2030");
    for (const bx of [mid - 0.85, mid + 0.6])                               // banners either side of the door
      poly([iso(bx, fy, 1.5), iso(bx + 0.25, fy, 1.5), iso(bx + 0.25, fy, 0.75), iso(bx + 0.125, fy, 0.9),
            iso(bx, fy, 0.75)], "#d43b2e");
    pillar(s - 0.72, 0.3); pillar(0.3, s - 0.72);
    pyramid(x + 0.75, y + 0.75, s - 1.5, s - 1.5, 1.65, 1.25, P.roofBlue);
    const [ax, ay] = iso(cx, cy, 2.85), w = U * 0.42, h = U * 0.42;         // a crown on the roof
    poly([[ax - w, ay], [ax - w, ay - h], [ax - w / 2, ay - h * 0.45], [ax, ay - h * 1.2], [ax + w / 2, ay - h * 0.45],
          [ax + w, ay - h], [ax + w, ay]], "#f6c632");
    circle(ax, ay - h * 0.28, Math.max(1, U * 0.08), "#d43b2e");
    pillar(s - 0.72, s - 0.72);
  },
  // ---- traps. ctx.lit: set off, fuse burning. ctx.sprung: 0..1, how far the spring is out.
  bomb(b, ctx) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    groundEllipse(cx, cy, 0.42 * b.size, "rgba(60, 45, 30, .35)", null);
    bombBall(cx, cy, 0.4, 0.42 * b.size, !!(ctx && ctx.lit));
  },
  giant_bomb(b, ctx) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    groundEllipse(cx, cy, 0.45 * b.size, "rgba(60, 45, 30, .35)", null);
    bombBall(cx, cy, 0.25 * b.size + 0.2, 0.4 * b.size, !!(ctx && ctx.lit));
    const [sx, sy] = iso(cx, cy, 0.25 * b.size + 0.2), R = 0.4 * b.size * U * 0.7071;
    c.strokeStyle = "#d43b2e"; c.lineWidth = Math.max(1, R * 0.22);
    c.beginPath(); c.ellipse(sx, sy, R * 0.97, R * 0.3, 0, 0.1, Math.PI - 0.1); c.stroke();
  },
  air_bomb(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    groundEllipse(cx, cy, 0.4 * b.size, "rgba(60, 45, 30, .35)", null);
    const [sx, sy] = iso(cx, cy, 0.4), [bx, by] = iso(cx, cy, 1.5);
    c.strokeStyle = "#e9dfc8"; c.lineWidth = Math.max(1, U * 0.04);
    c.beginPath(); c.moveTo(sx, sy); c.lineTo(bx, by); c.stroke();
    sphere(cx, cy, 0.35, 0.3 * b.size, "#6a6a72", "#131316");
    sphere(cx, cy, 1.5, 0.36 * b.size, "#ff9c92", "#c22a22");
  },
  spring_trap(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const out = Math.max(0, Math.min(1, (ctx && ctx.sprung) || 0));
    box(x + 0.12, y + 0.12, s - 0.24, s - 0.24, 0, 0.12, P.plank);
    const coils = 3 + Math.round(out * 3), gap = 0.13 + out * 0.3;
    c.strokeStyle = "#cfd3da"; c.lineWidth = Math.max(1, U * 0.06);
    for (let i = 0; i < coils; i++) {
      const [sx, sy] = iso(cx, cy, 0.2 + i * gap);
      c.beginPath(); c.ellipse(sx, sy, 0.24 * s * TW * 0.7071, 0.12 * s * TW * 0.7071, 0, 0, Math.PI * 2); c.stroke();
    }
    if (out > 0) box(x + 0.22, y + 0.22, s - 0.44, s - 0.44, 0.2 + coils * gap, 0.1, P.plank);   // the launch plate
  },
};

// Anything without art: a box sized to the footprint, tinted by category, with a
// short name label on top.
function genericBuilding(b) {
  const x = b.x, y = b.y, s = b.size || 1, cat = b.category;
  const p = CATEGORY_PAL[cat] || P.stone, h = genericHeight(b);
  const m = cat === "trap" ? 0.1 : Math.min(0.35, 0.18 * s);
  if (s > 1 && cat !== "trap") plate(b);
  box(x + m, y + m, s - 2 * m, s - 2 * m, 0, h, p);
  let top = h;
  if (cat === "defense" && s > 1) {
    // A turret block, so a defense still reads as one.
    box(x + s * 0.3, y + s * 0.3, s * 0.4, s * 0.4, h, 0.45, P.iron);
    top = h + 0.45;
  }
  const [lx, ly] = iso(x + s / 2, y + s / 2, top);
  const size = U * Math.min(0.62, 0.16 + 0.15 * s);
  if (size >= 5) outlinedText(shortLabel(b.name), lx, ly, size, "center", cat === "trap" ? "#ffd6ff" : "#fff");
}

function drawBuilding(b, ctx) {
  const art = BUILDING_ART[b.name];
  if (!art) { genericBuilding(b); return; }
  art(b, ctx || {});
}

function drawRubble(b) {
  const x = b.x, y = b.y, s = b.size, rand = rng(b.id * 9301 + 49297);
  if (b.category === "wall") {
    for (let i = 0; i < 3; i++) box(x + 0.15 + rand() * 0.5, y + 0.15 + rand() * 0.5, 0.22, 0.22, 0, 0.14, P.wallStone);
    return;
  }
  poly([iso(x + 0.2, y + 0.2), iso(x + s - 0.2, y + 0.2), iso(x + s - 0.2, y + s - 0.2), iso(x + 0.2, y + s - 0.2)],
    "#6e5c45", "rgba(40,30,20,.5)");
  const n = Math.round(s * s * 1.6);
  for (let i = 0; i < n; i++) {
    const px = x + 0.35 + rand() * (s - 0.9), py = y + 0.35 + rand() * (s - 0.9);
    box(px, py, 0.25 + rand() * 0.2, 0.25 + rand() * 0.2, 0, 0.1 + rand() * 0.15, rand() < 0.5 ? P.stone : P.wood);
  }
}

// Draw a list of buildings back to front, the way both pages need it: flat
// things first, walls joined to their neighbours. `ctxFor(b)` adds per-building
// context (e.g. where a cannon aims).
function drawBuildings(list, ctxFor) {
  const walls = new Set(list.filter((b) => b.category === "wall").map((b) => b.x * N + b.y));
  const items = [];
  for (const b of list) {
    if (b.name === "army_camp") { drawBuilding(b, {}); continue; }
    items.push({ k: b.x + b.y + b.size, b });
  }
  items.sort((a, b) => a.k - b.k);
  for (const { b } of items) drawBuilding(b, wallContext(b, walls, ctxFor && ctxFor(b)));
}
function wallContext(b, walls, extra) {
  return Object.assign({ wallE: walls.has((b.x + 1) * N + b.y), wallS: walls.has(b.x * N + b.y + 1) }, extra);
}

function hpBar(sx, sy, w, frac) {
  const h = Math.max(3, U * 0.13);
  c.fillStyle = "#1a1a1a"; c.fillRect(sx - w / 2 - 1, sy - 1, w + 2, h + 2);
  c.fillStyle = frac > 0.5 ? "#5ee05a" : frac > 0.25 ? "#f3d23a" : "#ff5a3d";
  c.fillRect(sx - w / 2, sy, w * frac, h);
  c.fillStyle = "rgba(255,255,255,.35)"; c.fillRect(sx - w / 2, sy, w * frac, h / 3);
}

// ================================================================ troops
// How far above the ground (in screen pixels) a troop is drawn.
const FLY_Z = 2.6;
const troopLift = (info) => (info && info.flying ? FLY_Z * TH : 0);

// A troop is drawn in two parts so the viewer can put ground things between
// them: its shadow on the ground, and the figure (lifted when it flies).
// `info` is optional per-type data ({flying, range, housing}); names without
// art get a generic figure.
const isLargeTroop = (name, info) => name === "giant" || (!TROOP_ART[name] && !!info && info.housing >= 5);
function troopShadow(x, y, name, info, flying) {
  const [gx, gy] = iso(x, y, 0), u = U * 1.8;
  const r = (isLargeTroop(name, info) ? 0.42 : name === "balloon" ? 0.34 : 0.24) * (flying ? 0.8 : 1);
  c.fillStyle = flying ? "rgba(0,0,0,.2)" : "rgba(0,0,0,.25)";
  c.beginPath(); c.ellipse(gx, gy, r * u, r * u * 0.5, 0, 0, Math.PI * 2); c.fill();
}
// (px, py): screen position of the figure's feet. hp < 1 adds a health bar.
function troopFigure(px, py, name, info, hp = 1) {
  const u = U * 1.8, art = TROOP_ART[name];
  const headY = art ? art(px, py, u) : genericTroop(px, py, u, name, isLargeTroop(name, info));
  if (hp < 1) hpBar(px, headY - 0.12 * u, 0.5 * u, hp);
  return headY;
}
// t is a replay frame row: [id, type, x, y, hp, ...].
function drawTroop(t, name, ox = 0, oy = 0, info = null, flying = !!(info && info.flying)) {
  troopShadow(t[2] + ox, t[3] + oy, name, info, flying);
  const [gx, gy] = iso(t[2] + ox, t[3] + oy, flying ? FLY_Z : 0);
  return troopFigure(gx, gy, name, info, t[4]);
}

// Each returns the y of the top of the figure (where the health bar goes).
const TROOP_ART = {
  barbarian(px, py, u) {
    circle(px, py - 0.3 * u, 0.17 * u, "#b8763f", OUTLINE);
    circle(px, py - 0.55 * u, 0.13 * u, "#f2c28c", OUTLINE);
    c.fillStyle = "#f7d23a"; c.beginPath(); c.arc(px, py - 0.58 * u, 0.14 * u, Math.PI, 0); c.fill();
    c.strokeStyle = "#c9c9c9"; c.lineWidth = 0.05 * u;
    c.beginPath(); c.moveTo(px + 0.14 * u, py - 0.3 * u); c.lineTo(px + 0.34 * u, py - 0.62 * u); c.stroke();
    return py - 0.72 * u;
  },
  archer(px, py, u) {
    circle(px, py - 0.28 * u, 0.14 * u, "#3f8f3a", OUTLINE);
    c.fillStyle = "#ff57b5"; c.beginPath(); c.arc(px - 0.03 * u, py - 0.5 * u, 0.15 * u, 0, Math.PI * 2); c.fill();
    circle(px + 0.02 * u, py - 0.48 * u, 0.11 * u, "#f2c28c");
    c.strokeStyle = "#7a4a20"; c.lineWidth = 0.04 * u;
    c.beginPath(); c.arc(px + 0.12 * u, py - 0.35 * u, 0.2 * u, -Math.PI / 2.4, Math.PI / 2.4); c.stroke();
    return py - 0.68 * u;
  },
  giant(px, py, u) {
    circle(px - 0.3 * u, py - 0.45 * u, 0.12 * u, "#f0b884", OUTLINE);
    circle(px + 0.3 * u, py - 0.45 * u, 0.12 * u, "#f0b884", OUTLINE);
    circle(px, py - 0.45 * u, 0.3 * u, "#8b5a2b", OUTLINE);
    circle(px, py - 0.88 * u, 0.2 * u, "#f0b884", OUTLINE);
    c.fillStyle = "#f08c32"; c.beginPath(); c.arc(px, py - 0.93 * u, 0.2 * u, Math.PI * 1.05, -0.05 * Math.PI); c.fill();
    return py - 1.12 * u;
  },
  wall_breaker(px, py, u) {
    circle(px, py - 0.25 * u, 0.1 * u, "#dcdcdc", OUTLINE);
    circle(px, py - 0.45 * u, 0.14 * u, "#f4f4f4", OUTLINE);
    circle(px - 0.05 * u, py - 0.47 * u, 0.03 * u, "#111"); circle(px + 0.05 * u, py - 0.47 * u, 0.03 * u, "#111");
    circle(px + 0.16 * u, py - 0.22 * u, 0.15 * u, "#1d1d22", OUTLINE);
    c.strokeStyle = "#c8a060"; c.lineWidth = 0.03 * u;
    c.beginPath(); c.moveTo(px + 0.2 * u, py - 0.36 * u); c.lineTo(px + 0.27 * u, py - 0.46 * u); c.stroke();
    circle(px + 0.28 * u, py - 0.48 * u, 0.05 * u, (animFrame & 2) ? "#ffe14d" : "#ff8a1e");
    return py - 0.64 * u;
  },
  goblin(px, py, u) {
    circle(px - 0.14 * u, py - 0.3 * u, 0.12 * u, "#9a7a4a", OUTLINE);   // loot sack
    circle(px, py - 0.25 * u, 0.12 * u, "#7a5a2f", OUTLINE);
    poly([[px - 0.12 * u, py - 0.5 * u], [px - 0.3 * u, py - 0.58 * u], [px - 0.1 * u, py - 0.42 * u]], "#63c244");
    poly([[px + 0.12 * u, py - 0.5 * u], [px + 0.3 * u, py - 0.58 * u], [px + 0.1 * u, py - 0.42 * u]], "#63c244");
    circle(px, py - 0.46 * u, 0.13 * u, "#6fce4a", OUTLINE);
    circle(px - 0.05 * u, py - 0.48 * u, 0.025 * u, "#111"); circle(px + 0.05 * u, py - 0.48 * u, 0.025 * u, "#111");
    return py - 0.64 * u;
  },
  wizard(px, py, u) {
    poly([[px - 0.17 * u, py - 0.08 * u], [px + 0.17 * u, py - 0.08 * u], [px + 0.09 * u, py - 0.45 * u],
          [px - 0.09 * u, py - 0.45 * u]], "#4d78e0");
    circle(px, py - 0.52 * u, 0.12 * u, "#f2c28c", OUTLINE);
    poly([[px - 0.17 * u, py - 0.58 * u], [px + 0.17 * u, py - 0.58 * u], [px + 0.03 * u, py - 0.9 * u]], "#3b5fc4");
    circle(px + 0.22 * u, py - 0.38 * u, 0.07 * u, (animFrame & 2) ? "#ffd65a" : "#ff8a1e");
    return py - 0.94 * u;
  },
  balloon(px, py, u) {
    c.strokeStyle = "#5a3a1e"; c.lineWidth = Math.max(1, 0.025 * u);
    c.beginPath(); c.moveTo(px - 0.14 * u, py - 0.5 * u); c.lineTo(px - 0.08 * u, py - 0.2 * u);
    c.moveTo(px + 0.14 * u, py - 0.5 * u); c.lineTo(px + 0.08 * u, py - 0.2 * u); c.stroke();
    poly([[px - 0.1 * u, py - 0.22 * u], [px + 0.1 * u, py - 0.22 * u], [px + 0.08 * u, py - 0.06 * u],
          [px - 0.08 * u, py - 0.06 * u]], "#9c6232");
    const g = c.createRadialGradient(px - 0.1 * u, py - 0.75 * u, 0.03 * u, px, py - 0.66 * u, 0.3 * u);
    g.addColorStop(0, "#ff9c92"); g.addColorStop(1, "#c22a22");
    c.beginPath(); c.arc(px, py - 0.66 * u, 0.28 * u, 0, Math.PI * 2); c.fillStyle = g; c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    return py - 0.98 * u;
  },
};

// A plain figure in the troop's own color, with its initial on the body.
function genericTroop(px, py, u, name, large) {
  const k = large ? 1.45 : 1, col = troopColor(name);
  circle(px, py - 0.28 * u * k, 0.17 * u * k, col, OUTLINE);
  circle(px, py - 0.54 * u * k, 0.12 * u * k, "#f2c28c", OUTLINE);
  const size = 0.2 * u * k;
  if (size >= 6) {
    c.font = `700 ${size}px ui-sans-serif, system-ui, sans-serif`;
    c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "rgba(0,0,0,.75)";
    c.fillText(String(name)[0].toUpperCase(), px, py - 0.27 * u * k);
  }
  return py - 0.7 * u * k;
}

// ================================================================ spells
// Icons for the things an attacker drops that are not troops. (px, py) is the
// bottom center, like troop art; each returns the y of the top.
const SPELL_ART = {
  lightning_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    const g = c.createRadialGradient(px - R * 0.3, cy - R * 0.4, R * 0.1, px, cy, R);
    g.addColorStop(0, "#5f7ae0"); g.addColorStop(1, "#1f2a6b");
    c.beginPath(); c.arc(px, cy, R, 0, Math.PI * 2); c.fillStyle = g; c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    boltGlyph(px, cy, R * 0.82, "#fff6a8", "#f6c632");
    return cy - R;
  },
};
// A lightning-bolt shape centered on (x, y), about 2r tall.
function boltGlyph(x, y, r, fill, stroke) {
  const pts = [[0.2, -1], [-0.55, 0.12], [-0.05, 0.12], [-0.3, 1], [0.6, -0.22], [0.08, -0.22], [0.45, -1]];
  c.beginPath();
  pts.forEach(([dx, dy], i) => (i ? c.lineTo(x + dx * r, y + dy * r) : c.moveTo(x + dx * r, y + dy * r)));
  c.closePath(); c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.08); c.lineJoin = "round"; c.stroke(); }
}
function genericSpell(px, py, u, name) {
  const cy = py - 0.42 * u, R = 0.34 * u;
  circle(px, cy, R, troopColor(name), OUTLINE);
  c.font = `700 ${R * 1.1}px ui-sans-serif, system-ui, sans-serif`;
  c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "rgba(0,0,0,.75)";
  c.fillText(String(name)[0].toUpperCase(), px, cy);
  return cy - R;
}

// A small picture of a troop or spell, as a data URL (for lists in the page).
const _unitIcons = new Map();
function unitIcon(name, spell = false, px = 22) {
  const key = `${name}:${spell}:${px}`;
  if (_unitIcons.has(key)) return _unitIcons.get(key);
  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  const cv = document.createElement("canvas");
  cv.width = cv.height = Math.round(px * dpr);
  const savedU = U, savedFrame = animFrame;
  // Size the figure so its tallest art (about 1.15 u) fills the icon.
  const tall = name === "giant" ? 1.15 : name === "balloon" || name === "wizard" ? 1.0 : spell ? 0.8 : 0.78;
  const u = (cv.height * 0.94) / tall;
  U = u / 1.8; animFrame = 0;
  try {
    withContext(cv.getContext("2d"), () => {
      const x = cv.width / 2, y = cv.height * 0.97;
      if (spell) (SPELL_ART[name] || ((a, b2, c2) => genericSpell(a, b2, c2, name)))(x, y, u);
      else if (TROOP_ART[name]) TROOP_ART[name](x, y, u);
      else genericTroop(x, y, u, name, false);
    });
  } finally { U = savedU; animFrame = savedFrame; }
  const url = cv.toDataURL();
  _unitIcons.set(key, url);
  return url;
}
