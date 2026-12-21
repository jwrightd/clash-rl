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
let RING = 0;       // tiles of ground around the map that troops can be dropped on (0 = not shown)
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
  darkStone: pal("#5d5868"), darkRoof: pal("#3b3350"), darkElixir: pal("#3a2850"), brass: pal("#d0a84e"),
  copper: pal("#c9763a"),
};
const OUTLINE = "rgba(30, 20, 10, .45)";

// One color per category: generic (art-less) buildings and editor outlines use it.
const CATEGORY_COLORS = { town_hall: "#f6c632", defense: "#e8674a", trap: "#d05fd6", wall: "#d9d5cc",
  resource: "#e8c05a", other: "#6fc3e0", banner: "#ff8fb0" };
const categoryColor = (cat) => CATEGORY_COLORS[cat] || "#9fb0c0";
const CATEGORY_PAL = { town_hall: P.cream, defense: pal("#9aa3b5"), trap: pal("#6a6272"), wall: P.wallStone,
  resource: pal("#d9b85a"), other: P.stone, banner: P.stone };

const TROOP_COLORS = { barbarian: "#f5c93a", archer: "#ee5cb6", giant: "#f08c32", wall_breaker: "#e8e8e8",
  goblin: "#6fce4a", balloon: "#e2483d", wizard: "#5c8df0", healer: "#f4e3a1", dragon: "#2f9e6e",
  minion: "#2aa7a0", hog_rider: "#b06a3a", barbarian_king: "#8a55e0",
  pekka: "#4a5d9e", valkyrie: "#ff8a2a", golem: "#a59c8a", golemite: "#bcb4a2", archer_queen: "#9b6bd6",
  baby_dragon: "#7fd36a", witch: "#7a4bb0", skeleton: "#e9e4d4", spell_skeleton: "#d9c8f0", trap_skeleton: "#e0d8c0",
  lava_hound: "#e0602a", lava_pup: "#ff9a3a", minion_prince: "#3a7ad0", henchman: "#6b8aa8",
  miner: "#a8743a", bowler: "#6a7fc0", bat: "#6a4a9a",
  grand_warden: "#e8c860", electro_dragon: "#3f7fe0", ice_golem: "#8fd8f0", sneaky_goblin: "#3f8a3a",
  super_wall_breaker: "#c8c8d0", super_archer: "#3aa0c8", invisibility_spell: "#b8c4ff",
  wall_wrecker: "#8a6a4a", battle_blimp: "#d8503a", stone_slammer: "#7a7a86", yeti: "#e8f0f8", yetimite: "#9fd8f0",
  headhunter: "#8a3ab0", overgrowth_spell: "#5aa83a",
  dragon_rider: "#8a2a34", apprentice_warden: "#2f9a8a", royal_champion: "#3a62c8", siege_barracks: "#b07a3a",
  log_launcher: "#7a5228", recall_spell: "#e0a838",
  electro_titan: "#2f8a9a", druid: "#4f7a34", bear: "#6e4426", flame_flinger: "#d8602a", mighty_yak: "#5a3c24",
  unicorn: "#ff8ad0", electro_owl: "#5a7aaa", lassi: "#d8a868", ice_block_spell: "#a8dcff",
  lightning_spell: "#7fd4ff", healing_spell: "#ffe066", rage_spell: "#c04be0",
  poison_spell: "#9ad04a", earthquake_spell: "#c8935a", jump_spell: "#6fe05a", freeze_spell: "#9fe6ff",
  haste_spell: "#ff7ac8", skeleton_spell: "#b8b4c8", clone_spell: "#5ee0e8", bat_spell: "#8a5ac0",
  root_rider: "#7a5230", furnace: "#4a4c56", firemite: "#ff7a1e", battle_drill: "#c88a2a", dragon_duke: "#7a1e1e",
  frosty: "#bfe6f8", diggy: "#8a7a6a", poison_lizard: "#4fa83a", phoenix: "#ff9a2a", revive_spell: "#f0c860",
  angry_spell: "#e0502a",
  thrower: "#4f8a3a", ruin_witch: "#7a5a3e", ruin_knight: "#8a92a4", troop_launcher: "#a8743a", totem: "#c8402e",
  spirit_fox: "#9ac8f0", angry_jelly: "#ff9ac8", totem_spell: "#d8a040",
  meteor_golem: "#8a4a2a", meteormite: "#ff7a2a", sky_wagon: "#c8963a", sneezy: "#8ad04a", booger: "#a8e04a",
  heroic_spell: "#f0b830", longshot: "#5a8ad8", smasher: "#c8402e", logger: "#5a8a3a", greedy_raven: "#30303c" };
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
// further out than the whole map (with its deploy ring, when that is shown)
// or further in than `maxZoom`.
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
  view.zoom = Math.min(maxZoom, Math.max(RING ? N / (N + 2 * RING) : 1, z));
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
  const key = `${board.width}x${board.height}:${N}:${TW}:${view.panX}:${view.panY}:${RING}`;
  if (ground && groundKey === key) { c.drawImage(ground, 0, 0); return; }
  ground = ground || document.createElement("canvas");
  ground.width = board.width; ground.height = board.height;
  const real = c;
  // Draw into the cache using the same primitives.
  const gc = ground.getContext("2d");
  withContext(gc, () => {
    gc.fillStyle = "#2f5e28"; gc.fillRect(0, 0, ground.width, ground.height);
    // Dirt rim just outside the village.
    const rim = Math.max(1, RING + 0.5);
    poly([iso(-rim, -rim), iso(N + rim, -rim), iso(N + rim, N + rim), iso(-rim, N + rim)], "#3d7330", null);
    // The deploy ring: rougher grass around the map that troops can be dropped on.
    for (let x = -RING; x < N + RING; x++) for (let y = -RING; y < N + RING; y++) {
      if (x >= 0 && y >= 0 && x < N && y < N) continue;
      poly([iso(x, y), iso(x + 1, y), iso(x + 1, y + 1), iso(x, y + 1)],
        (((x + 64) >> 1) + ((y + 64) >> 1)) & 1 ? "#6ea63f" : "#75ad44", null);
    }
    if (RING) poly([iso(-RING, -RING), iso(N + RING, -RING), iso(N + RING, N + RING), iso(-RING, N + RING)], null, "rgba(20,40,10,.3)");
    // Grass checkerboard.
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) {
      poly([iso(x, y), iso(x + 1, y), iso(x + 1, y + 1), iso(x, y + 1)],
        ((x >> 1) + (y >> 1)) & 1 ? "#86c047" : "#8fc84e", null);
    }
    poly([iso(0, 0), iso(N, 0), iso(N, N), iso(0, N)], null, "rgba(20,40,10,.35)");
    // Forest around the village.
    const clear = RING + 0.6;   // no trees on the ring
    for (const t of TREES) {
      if (RING && t.x > -clear && t.x < N + clear && t.y > -clear && t.y < N + clear) continue;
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
  spell_factory: 2.0, hero_hall: 3.6, bomb: 0.9, giant_bomb: 1.7, air_bomb: 1.9, spring_trap: 0.7,
  air_sweeper: 2.1, hidden_tesla: 3.3, dark_elixir_drill: 3.0, dark_elixir_storage: 2.7, dark_barracks: 2.5,
  seeking_air_mine: 2.0, bomb_tower: 3.6, x_bow: 2.4, helper_hut: 2.6, dark_spell_factory: 2.0, blacksmith: 2.6,
  squad_barracks: 2.3, skeleton_trap: 0.9, inferno_tower: 3.4, bob_hut: 2.5, eagle_artillery: 4.6,
  crafting_station: 2.4, tornado_trap: 0.6, hero_banner: 6.8, workshop: 3.4, scattershot: 2.9, pet_house: 2.2,
  monolith: 5.2, spell_tower: 3.5, ricochet_cannon: 2.2, multi_archer_tower: 5.0, multi_gear_tower: 3.3,
  firespitter: 2.6, giga_bomb: 2.0, revenge_tower: 4.3, super_wizard_tower: 5.2, spiky_tower: 2.9,
  firecracker_tower: 3.6, guardian_shrine: 2.4 };
const MUZZLE_Z = { cannon: 0.9, archer_tower: 3.0, mortar: 1.0, air_defense: 2.2, wizard_tower: 3.9,
  hidden_tesla: 2.75, air_sweeper: 1.3, bomb_tower: 2.9, x_bow: 1.45, inferno_tower: 2.2, eagle_artillery: 3.8,
  scattershot: 2.4, builder_hut: 1.6, monolith: 4.75, spell_tower: 2.95, ricochet_cannon: 1.25, multi_archer_tower: 3.1,
  multi_gear_tower: 2.4, firespitter: 1.7, town_hall: 4.6, revenge_tower: 3.4, super_wizard_tower: 4.6,
  firecracker_tower: 3.1, spiky_tower: 2.0 };
// A building's mode, as a color: its range ring and the marks on it (an X-Bow's
// pennant, the glow round an inferno tower's bowls).
const MODE_COLORS = { ground: "#f0a040", ground_and_air: "#7fd4ff", single: "#ff7a2a", multi: "#d77bff",
  rage: "#c860ff", poison: "#a8e040", invisibility: "#dce4ff", long_range: "#8ab4ff", fast_attack: "#ffb040" };
const modeColor = (mode) => MODE_COLORS[mode] || MODE_COLORS.ground;
const xbowModeColor = modeColor;
const genericHeight = (b) => (b.category === "trap" ? 0.25 : (b.size || 1) <= 1 ? 0.7 : 0.7 + 0.25 * b.size);
// Height at which to float a health bar (or a label) above a building.
// A town hall with a weapon (level 12: the Giga Tesla) is taller.
// From level 18 the town hall has no weapon (its guardian defends it).
const hasWeapon = (b) => b.name === "town_hall" && (!!b.weapon || (b.level >= 12 && b.level <= 17));
const topZ = (b) => (hasWeapon(b) ? (b.level >= 13 || b.death_slow > 0 ? 6.0 : 5.9)
  : b.name === "town_hall" && b.level >= 18 ? 5.3
  : b.name === "builder_hut" && b.level >= 2 ? 2.4 : TOPZ[b.name] || genericHeight(b) + 1);
// Where the Giga Tesla's beams start: the orb on top of its coil.
const TESLA_ORB_Z = 5.15;
// From level 13 the town hall's weapon is the Giga Inferno (its blast slows: "death_slow").
const hasInferno = (b) => hasWeapon(b) && (b.level >= 13 || b.death_slow > 0);
// Where the Giga Inferno's beams start: the fire in its brazier.
const INFERNO_CORE_Z = 4.9;
// Town hall 17: the inferno artillery (volleys of fireballs, no beams, no blast when it falls).
const hasArtillery = (b) => b.name === "town_hall" && (!!b.artillery || (b.level || 0) === 17);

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

// A seeking air mine: a dark spiked ball under a small black balloon.
function spikedMine(cx, cy, z, r, lit = false) {
  const [sx, sy] = iso(cx, cy, z), R = r * U * 0.7071;
  c.fillStyle = "#2a2a30";
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + 0.2;
    c.beginPath();
    c.moveTo(sx + Math.cos(a) * R * 1.45, sy + Math.sin(a) * R * 1.45);
    c.lineTo(sx + Math.cos(a + 0.3) * R * 0.9, sy + Math.sin(a + 0.3) * R * 0.9);
    c.lineTo(sx + Math.cos(a - 0.3) * R * 0.9, sy + Math.sin(a - 0.3) * R * 0.9);
    c.closePath(); c.fill();
  }
  sphere(cx, cy, z, r, "#77778a", "#16161a");
  const on = lit && (animFrame & 1);
  if (lit) circle(sx, sy, R * 0.75, "rgba(255, 70, 50, .28)");
  circle(sx, sy, Math.max(1, R * 0.34), on ? "#fff0a0" : "#e0392b");
}
function airMineFlying(x, y, z, lit = true) {
  const [sx, sy] = iso(x, y, z), [bx, by] = iso(x, y, z + 1.05);
  c.strokeStyle = "#cfc6b0"; c.lineWidth = Math.max(1, U * 0.04);
  c.beginPath(); c.moveTo(sx, sy); c.lineTo(bx, by); c.stroke();
  spikedMine(x, y, z, 0.28, lit);
  sphere(x, y, z + 1.15, 0.36, "#8a8a9c", "#26262e");
}
// Where a turning thing points, as a unit vector on the map: at what it aims
// at (ctx.aim), else where it faces (ctx.facing, radians), else at the viewer.
function pointing(ctx) {
  if (ctx && ctx.aim) return ctx.aim;
  if (ctx && Number.isFinite(ctx.facing)) return [Math.cos(ctx.facing), Math.sin(ctx.facing)];
  return [0.7071, 0.7071];
}

const BUILDING_ART = {
  town_hall(b, ctx) {
    if ((b.level || 0) >= 18 && !b.weapon) { guardHall(b, ctx); return; }
    if (hasArtillery(b)) { infernoArtilleryHall(b, ctx); return; }
    if (hasInferno(b)) { gigaInfernoHall(b, ctx); return; }
    if (hasWeapon(b)) { gigaHall(b, ctx); return; }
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
    c.lineWidth = Math.max(0.6, U * 0.025);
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
  // A builder's hut. From level 2 it is armed: a stone base with a small
  // turret on its roof, a repeating crossbow that turns to what it aims at.
  builder_hut(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    if (!(b.level >= 2)) {
      box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.75, P.plank);
      pyramid(x + 0.22, y + 0.22, s - 0.44, s - 0.44, 0.75, 0.8, P.roofBlue);
      return;
    }
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.35, P.darkStone);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0.35, 0.65, P.plank);
    poly([iso(cx - 0.22, y + s - 0.3, 0.35), iso(cx + 0.22, y + s - 0.3, 0.35), iso(cx + 0.22, y + s - 0.3, 0.85),
          iso(cx - 0.22, y + s - 0.3, 0.85)], "#5a3a1e");                                // the door
    // Bigger huts get a gold trim (levels 3-4) under a flat roof.
    if (b.level >= 3) box(x + 0.16, y + 0.16, s - 0.32, s - 0.32, 0.94, 0.08, P.brass);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 1.0, 0.12, P.roofBlue);
    cylinder(cx, cy, 0.36, 1.12, 0.16, P.iron);                                        // the turret ring
    box(cx - 0.18, cy - 0.18, 0.36, 0.36, 1.28, 0.3, P.wood);                          // its post
    const [dx, dy] = pointing(ctx), z = 1.75, fired = !!(ctx && ctx.zap);
    const px = -dy, py = dx;
    const at = (a, k, h = 0) => iso(cx + dx * a + px * k, cy + dy * a + py * k, z + h);
    const [ax, ay] = at(-0.45, 0), [bx, by] = at(0.75, 0);
    c.lineCap = "round";
    c.strokeStyle = "#4a2e16"; c.lineWidth = U * 0.2; c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke();   // the stock
    c.strokeStyle = "#8a5a2a"; c.lineWidth = U * 0.1; c.beginPath(); c.moveTo(ax, ay - U * 0.03); c.lineTo(bx, by - U * 0.03); c.stroke();
    // The bow across the front: two limbs swept back, and the string.
    const [l0x, l0y] = at(0.35, 0.62), [l1x, l1y] = at(0.35, -0.62), [mx, my] = at(0.7, 0);
    c.strokeStyle = "#2e3036"; c.lineWidth = U * 0.11;
    c.beginPath(); c.moveTo(l0x, l0y); c.quadraticCurveTo(mx, my, l1x, l1y); c.stroke();
    c.strokeStyle = "#9aa0aa"; c.lineWidth = U * 0.04;
    c.beginPath(); c.moveTo(l0x, l0y); c.quadraticCurveTo(mx, my, l1x, l1y); c.stroke();
    const [nx, ny] = at(fired ? 0.55 : 0.0, 0);
    c.strokeStyle = "rgba(245, 238, 220, .95)"; c.lineWidth = Math.max(0.8, U * 0.03);
    c.beginPath(); c.moveTo(l0x, l0y); c.lineTo(nx, ny); c.lineTo(l1x, l1y); c.stroke();
    if (!fired) {                                                                       // a bolt ready on it
      const [tx, ty] = at(0.95, 0);
      c.strokeStyle = "#e8e0c8"; c.lineWidth = Math.max(1, U * 0.045); c.beginPath(); c.moveTo(nx, ny); c.lineTo(tx, ty); c.stroke();
      circle(tx, ty, U * 0.05, "#c8ccd4");
    }
    c.lineCap = "butt";
    if (fired) { const [fx, fy] = at(1.0, 0); circle(fx, fy, U * 0.2, "rgba(255, 230, 160, .7)"); }
    flag(x + 0.35, y + 0.35, 1.12, 2.3, "#f6c632", 0.35);
  },
  // The pet house: a fenced yard with a round-roofed kennel, a paw on its sign,
  // a water trough and a bowl.
  pet_house(b) {
    const x = b.x, y = b.y, s = b.size;
    plate(b);
    poly([iso(x + 0.15, y + 0.15), iso(x + s - 0.15, y + 0.15), iso(x + s - 0.15, y + s - 0.15), iso(x + 0.15, y + s - 0.15)], "#7cb44a");   // the grass yard
    // The fence round the yard: posts and two rails.
    c.strokeStyle = "#8a5a2a"; c.lineWidth = Math.max(1, U * 0.06);
    const edge = [[x + 0.15, y + 0.15], [x + s - 0.15, y + 0.15], [x + s - 0.15, y + s - 0.15], [x + 0.15, y + s - 0.15], [x + 0.15, y + 0.15]];
    for (const h of [0.25, 0.45]) { c.beginPath(); edge.forEach(([ex, ey], i) => { const [qx, qy] = iso(ex, ey, h); if (i) c.lineTo(qx, qy); else c.moveTo(qx, qy); }); c.stroke(); }
    // The kennel at the back.
    box(x + 0.4, y + 0.4, 1.6, 1.4, 0, 0.9, P.plank);
    const [t0x, t0y] = iso(x + 0.3, y + 1.1, 1.75), [t1x, t1y] = iso(x + 2.1, y + 1.1, 1.75);
    poly([iso(x + 0.3, y + 0.3, 0.9), iso(x + 2.1, y + 0.3, 0.9), iso(x + 2.1, y + 1.1, 1.75), iso(x + 0.3, y + 1.1, 1.75)], "#c0402e");   // roof, back
    poly([iso(x + 0.3, y + 1.9, 0.9), iso(x + 2.1, y + 1.9, 0.9), [t1x, t1y], [t0x, t0y]], "#d8503a");                                     // roof, front
    poly([iso(x + 2.1, y + 0.3, 0.9), iso(x + 2.1, y + 1.9, 0.9), [t1x, t1y]], "#e8c890");                                                // gable
    // The round door in the gable, and a paw on a sign over it.
    const [dx, dy] = iso(x + 2.0, y + 1.1, 0.35);
    c.fillStyle = "#3a2410"; c.beginPath(); c.ellipse(dx, dy, U * 0.26, U * 0.32, 0, Math.PI, 0); c.lineTo(dx + U * 0.26, dy + U * 0.18); c.lineTo(dx - U * 0.26, dy + U * 0.18); c.fill();
    const [gx, gy] = iso(x + 2.15, y + 1.1, 1.25);
    circle(gx, gy, U * 0.2, "#f4e2b8", OUTLINE);
    circle(gx, gy + U * 0.04, U * 0.07, "#7a4a24");
    for (const [ox, oy] of [[-0.09, -0.07], [-0.03, -0.11], [0.04, -0.11], [0.1, -0.07]]) circle(gx + ox * U, gy + oy * U, U * 0.035, "#7a4a24");
    // A trough and a bowl in the yard.
    box(x + 0.5, y + s - 0.75, 1.1, 0.35, 0, 0.25, P.wood);
    poly([iso(x + 0.58, y + s - 0.68, 0.25), iso(x + 1.52, y + s - 0.68, 0.25), iso(x + 1.52, y + s - 0.48, 0.25), iso(x + 0.58, y + s - 0.48, 0.25)], "#5aa8e0");
    const [bx, by] = iso(x + s - 0.6, y + s - 0.6, 0.08);
    c.fillStyle = "#c8443a"; c.beginPath(); c.ellipse(bx, by, U * 0.22, U * 0.11, 0, 0, Math.PI * 2); c.fill();
    c.fillStyle = "#a86a3a"; c.beginPath(); c.ellipse(bx, by - U * 0.03, U * 0.15, U * 0.07, 0, 0, Math.PI * 2); c.fill();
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
  // Level 2 has a purple roof with a gold rim, level 3 (two hero slots) a red one and two crowns.
  hero_hall(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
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
    if (lv >= 2) box(x + 0.7, y + 0.7, s - 1.4, s - 1.4, 1.58, 0.1, P.gold);   // gold rim under the roof
    pyramid(x + 0.75, y + 0.75, s - 1.5, s - 1.5, 1.65, 1.25, lv >= 3 ? HALL_ROOF3 : lv >= 2 ? HALL_ROOF2 : P.roofBlue);
    const crown = (ax, ay, k) => {
      const w = U * 0.42 * k, h = U * 0.42 * k;
      poly([[ax - w, ay], [ax - w, ay - h], [ax - w / 2, ay - h * 0.45], [ax, ay - h * 1.2], [ax + w / 2, ay - h * 0.45],
            [ax + w, ay - h], [ax + w, ay]], "#f6c632");
      circle(ax, ay - h * 0.28, Math.max(1, U * 0.08 * k), lv >= 3 ? "#3ad4ff" : "#d43b2e");
    };
    const [ax, ay] = iso(cx, cy, 2.85);
    if (lv >= 3) { crown(ax - U * 0.42, ay + U * 0.1, 0.72); crown(ax + U * 0.42, ay + U * 0.1, 0.72); }   // two slots
    else crown(ax, ay, 1);
    pillar(s - 0.72, s - 0.72);
  },
  // ---- town hall 6 and 7
  // ctx.aim / ctx.facing: where the horn points. ctx.blow: 0..1 through a gust.
  air_sweeper(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const [dx, dy] = pointing(ctx);
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.4, P.stone);
    cylinder(cx, cy, 0.6, 0.4, 0.3, P.wood);
    // The horn: narrow at the back, a wide brass mouth in front. Drawn back to
    // front, so the mouth hides the tube when it points at the viewer.
    const back = iso(cx - dx * 0.45, cy - dy * 0.45, 1.25), front = iso(cx + dx * 0.7, cy + dy * 0.7, 1.45);
    const len = Math.hypot(front[0] - back[0], front[1] - back[1]) || 1;
    const nx = -(front[1] - back[1]) / len, ny = (front[0] - back[0]) / len;
    const w0 = U * 0.16, w1 = U * 0.5, away = dx + dy < 0;
    const mouth = () => {
      c.beginPath();
      c.ellipse(front[0], front[1], w1, Math.max(w1 * 0.4, w1 * (1 - len / (U * 1.1))), Math.atan2(ny, nx), 0, Math.PI * 2);
      c.fillStyle = away ? P.brass.right : "#3b2a16"; c.fill();
      c.strokeStyle = "#8a6a22"; c.lineWidth = Math.max(1, U * 0.06); c.stroke();
    };
    const tube = () => poly([[back[0] - nx * w0, back[1] - ny * w0], [front[0] - nx * w1, front[1] - ny * w1],
      [front[0] + nx * w1, front[1] + ny * w1], [back[0] + nx * w0, back[1] + ny * w0]], P.brass.base);
    if (away) { mouth(); tube(); } else { tube(); mouth(); }
    circle(back[0], back[1], w0 * 1.15, P.iron.base, OUTLINE);
    if (ctx && ctx.blow > 0 && !away) circle(front[0], front[1], w1 * (0.5 + ctx.blow * 0.6), `rgba(255,255,255,${0.5 * (1 - ctx.blow)})`);
  },
  // ctx.zap: it fired on this frame, so the ball flares.
  hidden_tesla(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.3, P.wood);
    for (const [lx, ly] of [[0.35, 0.35], [s - 0.6, 0.35], [0.35, s - 0.6], [s - 0.6, s - 0.6]])
      box(x + lx, y + ly, 0.25, 0.25, 0.3, 0.5, P.iron);
    cylinder(cx, cy, 0.42, 0.3, 0.5, P.iron);
    cylinder(cx, cy, 0.2, 0.8, 1.6, P.slate);
    // Copper windings up the mast.
    c.strokeStyle = "#e08a3c"; c.lineWidth = Math.max(1, U * 0.07);
    for (let i = 0; i < 4; i++) {
      const [wx, wy] = iso(cx, cy, 1.05 + i * 0.36), rx = 0.3 * TW * 0.7071;
      c.beginPath(); c.ellipse(wx, wy, rx, rx / 2, 0, 0, Math.PI); c.stroke();
    }
    const flare = ctx && ctx.zap, [gx, gy] = iso(cx, cy, 2.75);
    circle(gx, gy, U * (flare ? 0.62 : 0.44), flare ? "rgba(190, 240, 255, .55)" : "rgba(120, 220, 255, .28)");
    sphere(cx, cy, 2.75, 0.36, "#f2fdff", "#3aa9e0");
    // A spark jumping off the ball.
    const a = (animFrame % 6) * 1.05 + b.x, r0 = U * 0.3, r1 = U * 0.5;
    c.strokeStyle = "#e8fbff"; c.lineWidth = Math.max(1, U * 0.04);
    c.beginPath(); c.moveTo(gx + Math.cos(a) * r0, gy + Math.sin(a) * r0 * 0.8);
    c.lineTo(gx + Math.cos(a + 0.35) * (r0 + r1) / 2, gy + Math.sin(a + 0.35) * (r0 + r1) / 2 * 0.8);
    c.lineTo(gx + Math.cos(a) * r1, gy + Math.sin(a) * r1 * 0.8); c.stroke();
  },
  dark_elixir_drill(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.4, y + 0.4, s - 0.8, s - 0.8, 0, 0.35, P.darkStone);
    groundEllipse(cx, cy, 0.62, "#17111f", null, 0.35);                    // the bore hole
    const leg = (lx, ly) => {
      const [fx, fy] = iso(x + lx, y + ly, 0.35), [tx, ty] = iso(cx, cy, 2.5);
      c.strokeStyle = "#6a4322"; c.lineWidth = Math.max(1.5, U * 0.13); c.lineCap = "round";
      c.beginPath(); c.moveTo(fx, fy); c.lineTo(tx, ty); c.stroke(); c.lineCap = "butt";
    };
    leg(0.6, 0.6);
    // The bit: a dark screw going down into the hole.
    const [bx, by] = iso(cx, cy, 0.3), [mx, my] = iso(cx, cy, 2.0), w = U * 0.2;
    poly([[mx - w, my], [mx + w, my], [bx, by]], "#2a2233");
    c.strokeStyle = "#8d7aa8"; c.lineWidth = Math.max(1, U * 0.05);
    for (let i = 1; i <= 3; i++) {
      const q = i / 4, yy = lerp(my, by, q), ww = w * (1 - q);
      c.beginPath(); c.moveTo(mx - ww, yy - U * 0.05); c.lineTo(mx + ww, yy + U * 0.05); c.stroke();
    }
    leg(s - 0.6, 0.6); leg(0.6, s - 0.6); leg(s - 0.6, s - 0.6);
    cylinder(cx, cy, 0.34, 2.0, 0.5, P.iron);
    sphere(cx + 0.75, cy + 0.75, 0.75, 0.4, "#8a64b8", "#1c1228");            // the tank it fills
  },
  dark_elixir_storage(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0, 0.35, P.darkStone);
    // A black cube of the stuff in a gold cage.
    box(x + 0.75, y + 0.75, s - 1.5, s - 1.5, 0.35, 1.5, P.darkElixir);
    const [hx, hy] = iso(x + 0.75, y + s - 0.95, 1.6), [hx2, hy2] = iso(x + 0.75, y + s - 0.95, 0.7);
    c.strokeStyle = "rgba(200, 160, 255, .55)"; c.lineWidth = Math.max(1, U * 0.08);
    c.beginPath(); c.moveTo(hx, hy); c.lineTo(hx2, hy2); c.stroke();
    for (const [lx, ly] of [[0.55, 0.55], [s - 0.85, 0.55], [0.55, s - 0.85], [s - 0.85, s - 0.85]])
      box(x + lx, y + ly, 0.3, 0.3, 0.35, 1.7, P.gold);
    box(x + 0.65, y + 0.65, s - 1.3, s - 1.3, 1.85, 0.18, P.gold);
    sphere(cx, cy, 2.3, 0.3, "#b890e8", "#231433");
  },
  dark_barracks(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.45, y + 0.45, s - 0.9, s - 0.9, 0, 1.05, P.darkStone);
    poly([iso(x + 1.15, y + s - 0.45, 0), iso(x + 1.85, y + s - 0.45, 0), iso(x + 1.85, y + s - 0.45, 0.7),
          iso(x + 1.5, y + s - 0.45, 0.9), iso(x + 1.15, y + s - 0.45, 0.7)], "#160f1f");
    poly([iso(x + s - 0.45, y + 1.2, 0.45), iso(x + s - 0.45, y + 1.8, 0.45), iso(x + s - 0.45, y + 1.8, 0.8),
          iso(x + s - 0.45, y + 1.2, 0.8)], "#b05cf0");
    pyramid(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 1.05, 1.1, P.darkRoof);
    // Horns on the roof instead of a flag.
    const [ax, ay] = iso(cx, cy, 2.1);
    c.strokeStyle = "#e9dfc8"; c.lineWidth = Math.max(1.5, U * 0.09); c.lineCap = "round";
    for (const d of [-1, 1]) {
      c.beginPath(); c.moveTo(ax + d * U * 0.08, ay + U * 0.05);
      c.quadraticCurveTo(ax + d * U * 0.42, ay - U * 0.02, ax + d * U * 0.36, ay - U * 0.42); c.stroke();
    }
    c.lineCap = "butt";
  },

  // ---- town hall 8 and 9
  // ctx.zap: it fired on this frame. The bomb on top flares.
  bomb_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.35, P.stone);
    cylinder(cx, cy, 1.0, 0.35, 1.75, BOMB_TOWER_WALL);
    // Slit windows on the two faces we see.
    for (const [ox, oy] of [[0.0, 0.98], [0.98, 0.0]]) {
      const [wx, wy] = iso(cx + ox * 0.98, cy + oy * 0.98, 1.2);
      c.fillStyle = "#2a2420"; c.fillRect(wx - U * 0.05, wy - U * 0.22, U * 0.1, U * 0.3);
    }
    cylinder(cx, cy, 1.12, 2.1, 0.22, P.stone);
    // Crenellations, the far ones first.
    const crenel = (a) => box(cx + Math.cos(a) * 0.92 - 0.13, cy + Math.sin(a) * 0.92 - 0.13, 0.26, 0.26, 2.32, 0.26, P.stone);
    const angles = [0, 1, 2, 3, 4, 5].map((i) => (i * Math.PI) / 3 + 0.3);
    for (const a of angles) if (Math.cos(a) + Math.sin(a) < 0) crenel(a);
    bombBall(cx, cy, 2.75, 0.5, !!(ctx && ctx.zap));
    for (const a of angles) if (Math.cos(a) + Math.sin(a) >= 0) crenel(a);
  },
  // ctx.aim / ctx.facing: where it points. b.mode: "ground" (orange pennant) or
  // "ground_and_air" (sky blue pennant, and a blue ring round the turntable).
  x_bow(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const [dx, dy] = pointing(ctx), mode = b.mode || (ctx && ctx.mode) || "ground", col = xbowModeColor(mode);
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.5, P.stone);
    c.lineWidth = Math.max(1.5, U * 0.1);
    groundEllipse(cx, cy, 1.05, null, col, 0.5);
    cylinder(cx, cy, 0.68, 0.5, 0.4, P.iron);
    const px = -dy, py = dx, z = 1.3;
    const P0 = (a, b2, zz = z) => iso(cx + dx * a + px * b2, cy + dy * a + py * b2, zz);
    const back = P0(-0.85, 0), front = P0(1.1, 0, z + 0.1), mid = P0(0.5, 0, z + 0.05);
    const armL = P0(0.15, 1.3, z + 0.15), armR = P0(0.15, -1.3, z + 0.15), tipL = P0(0.65, 0.7, z + 0.1), tipR = P0(0.65, -0.7, z + 0.1);
    c.lineCap = "round";
    const string = () => { c.strokeStyle = "#e9dfc8"; c.lineWidth = Math.max(1, U * 0.035);
      c.beginPath(); c.moveTo(armL[0], armL[1]); c.lineTo(back[0] * 0.5 + mid[0] * 0.5, back[1] * 0.5 + mid[1] * 0.5); c.lineTo(armR[0], armR[1]); c.stroke(); };
    const away = dx + dy < 0;
    if (away) string();
    c.strokeStyle = "#5a3a1e"; c.lineWidth = U * 0.22;                              // the stock
    c.beginPath(); c.moveTo(back[0], back[1]); c.lineTo(front[0], front[1]); c.stroke();
    c.strokeStyle = "#3b3f48"; c.lineWidth = U * 0.13;                              // the bow
    c.beginPath(); c.moveTo(armL[0], armL[1]); c.quadraticCurveTo(tipL[0], tipL[1], mid[0], mid[1]);
    c.quadraticCurveTo(tipR[0], tipR[1], armR[0], armR[1]); c.stroke();
    c.strokeStyle = "#d8dce4"; c.lineWidth = U * 0.06;                              // a bolt laid on
    c.beginPath(); c.moveTo(mid[0] * 0.6 + back[0] * 0.4, mid[1] * 0.6 + back[1] * 0.4 - U * 0.08); c.lineTo(front[0], front[1] - U * 0.08); c.stroke();
    c.lineCap = "butt";
    if (!away) string();
    if (ctx && ctx.zap) circle(front[0], front[1], U * 0.22, "rgba(255, 240, 200, .7)");
    flag(x + 0.55, y + 0.55, 0.5, 2.3, col, 0.42);
  },
  helper_hut(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2;
    plate(b);
    box(x + 0.5, y + 0.5, s - 1, s - 1, 0, 0.95, P.cream);
    poly([iso(cx - 0.3, y + s - 0.5, 0), iso(cx + 0.3, y + s - 0.5, 0), iso(cx + 0.3, y + s - 0.5, 0.65),
          iso(cx - 0.3, y + s - 0.5, 0.65)], "#6a4322");                                // the door
    poly([iso(x + s - 0.5, y + 1.15, 0.4), iso(x + s - 0.5, y + 1.65, 0.4), iso(x + s - 0.5, y + 1.65, 0.75),
          iso(x + s - 0.5, y + 1.15, 0.75)], "#ffe9a0");                                // a lit window
    box(x + s - 1.05, y + 0.65, 0.3, 0.3, 0.95, 1.2, P.stone);                          // the chimney
    pyramid(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 0.95, 1.0, HELPER_ROOF);
    const [sx, sy] = iso(x + s - 0.9, y + 0.8, 2.4);
    circle(sx, sy - U * 0.1, U * 0.16, "rgba(235, 235, 235, .55)");
    circle(sx + U * 0.15, sy - U * 0.35, U * 0.12, "rgba(235, 235, 235, .4)");
  },
  dark_spell_factory(b) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    plate(b);
    cylinder(cx, cy, 1.15, 0, 0.5, P.darkStone);
    cylinder(cx, cy, 0.95, 0.5, 0.75, P.iron);
    groundEllipse(cx, cy, 0.8, "#3a1f55", null, 1.25);
    groundEllipse(cx, cy, 0.5, "#5b2c86", null, 1.26);
    sphere(cx - 0.25, cy + 0.1, 1.5, 0.16, "#c9a6ff", "#2b1440");
    sphere(cx + 0.3, cy - 0.2, 1.75, 0.11, "#c9a6ff", "#2b1440");
    for (const d of [-1, 1]) box(cx + d * 0.9 - 0.08, cy - 0.08, 0.16, 0.16, 0.5, 1.3, P.darkStone);   // two dark posts
  },
  blacksmith(b) {
    const x = b.x, y = b.y, s = b.size;
    plate(b);
    box(x + 0.45, y + 0.45, s - 0.9, s - 1.3, 0, 1.0, P.darkStone);
    poly([iso(x + 1.0, y + s - 0.85, 0.15), iso(x + 1.6, y + s - 0.85, 0.15), iso(x + 1.6, y + s - 0.85, 0.6),
          iso(x + 1.3, y + s - 0.85, 0.75), iso(x + 1.0, y + s - 0.85, 0.6)], "#ff8a2a");   // the forge's mouth
    box(x + s - 1.1, y + 0.55, 0.45, 0.45, 1.0, 1.3, P.stone);                          // chimney
    pyramid(x + 0.35, y + 0.35, s - 0.7, s - 1.1, 1.0, 0.6, P.darkRoof);
    box(x + s - 1.0, y + s - 0.75, 0.55, 0.3, 0, 0.35, P.iron);                          // the anvil
    box(x + s - 1.1, y + s - 0.8, 0.75, 0.4, 0.35, 0.12, P.iron);
  },
  squad_barracks(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    plate(b);
    box(x + 0.4, y + 0.55, s - 0.8, s - 1.1, 0, 0.8, P.plank);
    pyramid(x + 0.3, y + 0.45, s - 0.6, s - 0.9, 0.8, 0.95, P.roof);
    flag(cx - 0.6, cy + 0.2, 1.2, 2.2, "#3a7ad0", 0.4);
    flag(cx + 0.6, cy - 0.2, 1.2, 2.2, "#3a7ad0", 0.4);
  },

  // ---- town hall 10
  // b.mode "single": one tall column with a big bowl and one flame; "multi": a
  // squat drum with three small bowls round a violet ring. ctx.heat (0..3):
  // how hot its beam runs now (a single beam steps up the longer it stays on).
  inferno_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const heat = (ctx && ctx.heat) || 0, multi = b.mode === "multi";
    plate(b);
    box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 0, 0.35, P.darkStone);
    for (const [lx, ly] of [[0.15, 0.15], [s - 0.45, 0.15], [0.15, s - 0.45], [s - 0.45, s - 0.45]])
      box(x + lx, y + ly, 0.3, 0.3, 0.35, 0.25, P.iron);                              // corner studs
    if (multi) {
      cylinder(cx, cy, 0.72, 0.35, 0.75, INFERNO_DRUM);
      c.lineWidth = Math.max(1.5, U * 0.08);
      groundEllipse(cx, cy, 0.66, null, modeColor("multi"), 1.1);
      const bowls = infernoBowls(b);
      // The far bowls first, so the near ones cover them.
      for (const [bx, by] of bowls.slice().sort((p, q) => p[0] + p[1] - q[0] - q[1])) {
        cylinder(bx, by, 0.24, 1.1, 0.42, P.iron);
        groundEllipse(bx, by, 0.2, "#2a1408", null, 1.52);
        const [fx, fy] = iso(bx, by, 1.5);
        flame(fx, fy, U * (0.42 + 0.12 * heat), U * 0.2, b.id * 3 + bx, heat > 0);
      }
    } else {
      cylinder(cx, cy, 0.5, 0.35, 0.5, INFERNO_DRUM);
      cylinder(cx, cy, 0.3, 0.85, 0.75, P.iron);                                   // the column
      cylinder(cx, cy, 0.62, 1.6, 0.4, P.iron);                                    // the bowl
      c.lineWidth = Math.max(1.5, U * 0.08);
      groundEllipse(cx, cy, 0.62, null, heat >= 3 ? "#fff3c0" : modeColor("single"), 2.0);
      groundEllipse(cx, cy, 0.52, heat >= 2 ? "#ffcf60" : "#3a1a0a", null, 2.0);
      const [fx, fy] = iso(cx, cy, 2.0);
      flame(fx, fy, U * (0.85 + 0.25 * heat), U * (0.36 + 0.05 * heat), b.id, heat > 0);
    }
  },
  // B.O.B's hut: a stone cottage with a green gable roof, a round window and a
  // hammer on a board by the door.
  bob_hut(b) {
    const x = b.x, y = b.y, s = b.size, cy = y + s / 2;
    plate(b);
    box(x + 0.3, y + 0.35, s - 0.6, s - 0.7, 0, 0.85, P.stone);
    poly([iso(x + 0.55, y + s - 0.35, 0), iso(x + 0.95, y + s - 0.35, 0), iso(x + 0.95, y + s - 0.35, 0.6),
          iso(x + 0.55, y + s - 0.35, 0.6)], "#5a3a1e");                                 // the door
    const [wx, wy] = iso(x + s - 0.3, cy, 0.5);
    circle(wx, wy, U * 0.13, "#ffe9a0", OUTLINE);                                       // a round window
    box(x + 0.5, y + 0.55, 0.22, 0.22, 0.85, 1.05, P.stone);                            // chimney, at the back
    // The gable roof: its ridge runs along x.
    const z0 = 0.85, z1 = 1.75, x0 = x + 0.2, x1 = x + s - 0.2, y0 = y + 0.22, y1 = y + s - 0.22;
    poly([iso(x0, y0, z0), iso(x1, y0, z0), iso(x1, cy, z1), iso(x0, cy, z1)], BOB_ROOF.top);
    poly([iso(x1, y0, z0), iso(x1, y1, z0), iso(x1, cy, z1)], BOB_ROOF.right);
    poly([iso(x0, y1, z0), iso(x1, y1, z0), iso(x1, cy, z1), iso(x0, cy, z1)], BOB_ROOF.left);
    // A board with a hammer on it, hung on the front wall beside the door.
    const fy = y + s - 0.35;
    poly([iso(x + 1.1, fy, 0.25), iso(x + 1.55, fy, 0.25), iso(x + 1.55, fy, 0.7), iso(x + 1.1, fy, 0.7)], "#c28a4e");
    const [hx0, hy0] = iso(x + 1.2, fy, 0.32), [hx1, hy1] = iso(x + 1.42, fy, 0.6);
    c.strokeStyle = "#5a3a1e"; c.lineWidth = Math.max(1, U * 0.05);
    c.beginPath(); c.moveTo(hx0, hy0); c.lineTo(hx1, hy1); c.stroke();
    poly([iso(x + 1.33, fy, 0.56), iso(x + 1.5, fy, 0.66), iso(x + 1.46, fy, 0.72), iso(x + 1.29, fy, 0.62)], "#43464e");
  },

  // ---- town hall 11
  // A bronze bird of a gun on a round stone fort. ctx.awake: it has woken up
  // (asleep: wings folded, the barrel laid down, eyes shut); ctx.aim / ctx.facing:
  // where it points; ctx.zap: a shell just left.
  eagle_artillery(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const awake = !!(ctx && ctx.awake);
    // Asleep with nothing to aim at, it rests turned a little to the side.
    const [dx, dy] = ctx && (ctx.aim || Number.isFinite(ctx.facing)) ? pointing(ctx) : [0.3, 0.954];
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.55, P.stone);
    for (const [lx, ly] of [[0.2, 0.2], [s - 0.75, 0.2], [0.2, s - 0.75], [s - 0.75, s - 0.75]])
      box(x + lx, y + ly, 0.55, 0.55, 0.55, 0.35, P.stone);                                 // corner merlons
    cylinder(cx, cy, 1.55, 0.55, 0.4, EAGLE_RING);
    c.lineWidth = Math.max(1.5, U * 0.08);
    groundEllipse(cx, cy, 1.3, null, awake ? "#ffcf4a" : "#6a5a3a", 0.95);
    cylinder(cx, cy, 1.05, 0.95, 0.5, P.iron);                                              // the turntable
    const zb = 2.6;                                                                         // body height
    // Wings out to the sides (on screen, whichever way it aims): folded low
    // asleep, spread and raised awake.
    const [ox, oy] = iso(cx, cy, zb), BR = 1.05 * U * 0.7071;
    const wing = (side) => {
      const W = awake ? U * 2.3 : U * 1.35, H = awake ? U * 1.5 : U * 0.15;
      const root0 = [ox + side * BR * 0.45, oy - BR * 0.55], root1 = [ox + side * BR * 0.55, oy + BR * 0.35];
      const tip = [ox + side * W, oy - H - BR * 0.4], mid = [ox + side * W * 0.92, oy - H * 0.35];
      const low = [ox + side * W * 0.62, oy + BR * 0.25 - H * 0.1];
      poly([root0, tip, mid, low, root1], "#9a6e28");
      c.strokeStyle = "#e0b45a"; c.lineWidth = Math.max(1, U * 0.06);
      for (const q of [0.3, 0.55, 0.8]) {                                                    // feathers
        const e = [lerp(low[0], tip[0], q), lerp(low[1], tip[1], q)], o = [lerp(root1[0], root0[0], q), lerp(root1[1], root0[1], q)];
        c.beginPath(); c.moveTo(o[0], o[1]); c.lineTo(lerp(o[0], e[0], 0.9), lerp(o[1], e[1], 0.9)); c.stroke();
      }
    };
    // The barrel: laid along the body asleep, raised toward its aim awake.
    const back = iso(cx - dx * 0.7, cy - dy * 0.7, zb - 0.1);
    const front = awake ? iso(cx + dx * 1.6, cy + dy * 1.6, zb + 1.6) : iso(cx + dx * 1.8, cy + dy * 1.8, zb - 0.4);
    const barrel = () => {
      c.lineCap = "round";
      c.strokeStyle = "#26262c"; c.lineWidth = U * 0.6; c.beginPath(); c.moveTo(back[0], back[1]); c.lineTo(front[0], front[1]); c.stroke();
      c.strokeStyle = "#5c606a"; c.lineWidth = U * 0.18; c.beginPath(); c.moveTo(back[0], back[1] - U * 0.12); c.lineTo(front[0], front[1] - U * 0.12); c.stroke();
      c.lineCap = "butt";
      circle(front[0], front[1], U * 0.3, "#0d0d0f", EAGLE_GOLD.base);
      if (ctx && ctx.zap) { circle(front[0], front[1], U * 0.7, "rgba(255, 220, 140, .75)"); circle(front[0], front[1], U * 0.32, "#fff6d0"); }
    };
    // Back to front: the far wing, the barrel when it points away, the body,
    // the barrel when it points this way, the head on top, the near wing.
    const away = dx + dy < 0;
    wing(-1); wing(1);
    if (away) barrel();
    sphere(cx, cy, zb, 1.05, EAGLE_GOLD.top, EAGLE_GOLD.right);                           // the body
    if (!away) barrel();
    // The head over the gun: white, a hooked beak and eyes (shut asleep, red awake).
    const hz = zb + (awake ? 1.7 : 1.2), [hx, hy] = iso(cx + dx * 0.2, cy + dy * 0.2, hz), R = U * 0.45;
    circle(hx, hy, R, "#f2ecd8", OUTLINE);
    const [bx, by] = iso(cx + dx * 0.8, cy + dy * 0.8, hz - 0.35);
    const mx = lerp(hx, bx, 0.45), my = lerp(hy, by, 0.45);
    poly([[mx - R * 0.4, my - R * 0.15], [bx, by + R * 0.3], [mx + R * 0.4, my - R * 0.15], [mx, my + R * 0.35]], "#f0a020");
    for (const side of [-1, 1]) {
      const ex = hx + side * R * 0.42, ey = hy - R * 0.2;
      if (awake) { circle(ex, ey, R * 0.3, "rgba(255, 70, 40, .45)"); circle(ex, ey, R * 0.15, "#ff3a20"); }
      else { c.strokeStyle = "#3a2a1a"; c.lineWidth = Math.max(1, U * 0.05); c.beginPath(); c.moveTo(ex - R * 0.17, ey); c.lineTo(ex + R * 0.17, ey); c.stroke(); }
    }
  },
  // A workshop yard: a bench with an anvil, a big cog and a little crane.
  crafting_station(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2;
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.2, P.plank);                              // the floor
    // A big cog standing at the back.
    const [gx, gy] = iso(x + 0.9, y + 0.7, 1.35), R = U * 0.62;
    c.beginPath();
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2, rr = i % 2 ? R : R * 0.8;
      c.lineTo(gx + Math.cos(a) * rr, gy + Math.sin(a) * rr);
    }
    c.closePath(); c.fillStyle = "#8a8f9a"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    circle(gx, gy, R * 0.45, "#6a6f7a", OUTLINE); circle(gx, gy, R * 0.15, "#3a3d44");
    // The crane: a post and an arm with a hook.
    box(x + s - 0.7, y + 0.35, 0.22, 0.22, 0.2, 2.0, P.wood);
    const [ax, ay] = iso(x + s - 0.6, y + 0.45, 2.15), [ex, ey] = iso(x + s - 0.6, y + 1.6, 2.1);
    c.strokeStyle = "#6b4a2a"; c.lineWidth = Math.max(1.5, U * 0.1); c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
    c.strokeStyle = "#cfc6b0"; c.lineWidth = Math.max(1, U * 0.03); c.beginPath(); c.moveTo(ex, ey); c.lineTo(ex, ey + U * 0.6); c.stroke();
    circle(ex, ey + U * 0.66, U * 0.07, null, "#3a3d44");
    // The bench, with an anvil and a hammer on it.
    box(x + 0.45, y + 1.35, s - 0.9, 0.9, 0.2, 0.55, P.wood);
    box(x + 0.4, y + 1.3, s - 0.8, 1.0, 0.75, 0.1, P.plank);
    box(cx - 0.35, y + 1.55, 0.5, 0.35, 0.85, 0.18, P.iron);
    box(cx - 0.45, y + 1.5, 0.7, 0.45, 1.03, 0.12, P.iron);
    const [h0x, h0y] = iso(cx + 0.45, y + 1.6, 0.9), [h1x, h1y] = iso(cx + 0.75, y + 2.0, 0.9);
    c.strokeStyle = "#6b4a2a"; c.lineWidth = Math.max(1, U * 0.06); c.beginPath(); c.moveTo(h0x, h0y); c.lineTo(h1x, h1y); c.stroke();
    box(cx + 0.35, y + 1.5, 0.22, 0.2, 0.85, 0.14, P.iron);
    sphere(x + 0.75, y + s - 0.45, 0.45, 0.22, "#ffe6a0", "#c07a20");                       // a crafted bit, glowing
  },
  // ---- town hall 12
  // The workshop: a stone and timber shed with a slanted roof, a ram being
  // built in its open front and a big cart wheel leaning on its side.
  workshop(b) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2;
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.3, P.stone);                              // the floor
    box(x + 0.35, y + 0.35, s - 0.7, 1.2, 0.3, 1.7, P.stone);                              // the back wall
    for (const [px, py] of [[x + 0.35, y + s - 0.65], [x + s - 0.65, y + s - 0.65], [x + s - 0.65, y + 1.4]])
      box(px, py, 0.3, 0.3, 0.3, 1.5, P.wood);                                             // posts
    // The roof slants down to the front: from the back wall's top to the front posts'.
    const zb = 2.15, zf = 1.75, x0 = x + 0.2, x1 = x + s - 0.2, y0 = y + 0.2, y1 = y + s - 0.2;
    poly([iso(x0, y0, zb), iso(x1, y0, zb), iso(x1, y1, zf), iso(x0, y1, zf)], P.plank.top);
    poly([iso(x1, y0, zb), iso(x1, y1, zf), iso(x1, y1, zf - 0.18), iso(x1, y0, zb - 0.18)], P.plank.right);
    poly([iso(x0, y1, zf), iso(x1, y1, zf), iso(x1, y1, zf - 0.18), iso(x0, y1, zf - 0.18)], P.plank.left);
    c.strokeStyle = "rgba(90, 55, 25, .6)"; c.lineWidth = Math.max(0.6, U * 0.03);    // the boards
    for (let k = 1; k < 5; k++) {
      const q = k / 5, [ax, ay] = iso(lerp(x0, x1, q), y0, zb), [bx, by] = iso(lerp(x0, x1, q), y1, zf);
      c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke();
    }
    // A ram on trestles in the open front: a log with an iron head.
    box(x + 0.9, y + 2.2, 0.2, 0.2, 0.3, 0.55, P.wood); box(x + s - 1.1, y + 2.2, 0.2, 0.2, 0.3, 0.55, P.wood);
    const [l0x, l0y] = iso(x + 0.7, y + 2.3, 0.95), [l1x, l1y] = iso(x + s - 0.9, y + 2.3, 0.95);
    c.lineCap = "round";
    c.strokeStyle = "#7a4a22"; c.lineWidth = U * 0.34; c.beginPath(); c.moveTo(l0x, l0y); c.lineTo(l1x, l1y); c.stroke();
    c.lineCap = "butt";
    circle(l1x, l1y, U * 0.24, "#4a4d55", OUTLINE);
    // The big wheel leaning on the right side.
    const [wx, wy] = iso(x + s - 0.1, y + 1.1, 0.75), R = U * 0.55;
    circle(wx, wy, R, "#8a5a2a", OUTLINE); circle(wx, wy, R * 0.72, "#b07a40");
    c.strokeStyle = "#6b4220"; c.lineWidth = Math.max(1, U * 0.06); c.beginPath();
    for (let i = 0; i < 6; i++) { const a = (i / 6) * Math.PI; c.moveTo(wx - Math.cos(a) * R * 0.7, wy - Math.sin(a) * R * 0.7); c.lineTo(wx + Math.cos(a) * R * 0.7, wy + Math.sin(a) * R * 0.7); }
    c.stroke(); circle(wx, wy, R * 0.18, "#43464e");
    // A gear sign over the front.
    const [gx, gy] = iso(cx, y + 0.5, 2.6);
    gearShape(gx, gy, U * 0.38, "#c9a040");
  },
  // ---- town hall 13
  // The scattershot: a stone drum on a square base, a timber frame on a
  // turntable and a throwing arm whose basket holds a clutch of rocks. The arm
  // swings back away from what it aims at; ctx.zap: it just threw (basket up front, empty).
  scattershot(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const [dx, dy] = pointing(ctx), thrown = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.55, P.darkStone);
    for (const [lx, ly] of [[0.25, 0.25], [s - 0.6, 0.25], [0.25, s - 0.6], [s - 0.6, s - 0.6]])
      box(x + lx, y + ly, 0.35, 0.35, 0.55, 0.2, P.stone);                            // corner blocks
    cylinder(cx, cy, 0.95, 0.55, 0.3, P.iron);                                       // the turntable
    // Two uprights across the throw, the axle between them.
    const px = -dy, py = dx, z0 = 0.85;
    for (const k of [-1, 1]) box(cx + px * 0.55 * k - 0.13, cy + py * 0.55 * k - 0.13, 0.26, 0.26, z0, 1.0, P.wood);
    const [a0x, a0y] = iso(cx + px * 0.6, cy + py * 0.6, z0 + 0.9), [a1x, a1y] = iso(cx - px * 0.6, cy - py * 0.6, z0 + 0.9);
    c.strokeStyle = "#3a3d44"; c.lineWidth = Math.max(1.5, U * 0.12);
    c.beginPath(); c.moveTo(a0x, a0y); c.lineTo(a1x, a1y); c.stroke();
    // The arm: from a counterweight low in front up to the basket high at the back (or forward, thrown).
    const back = thrown ? -0.55 : 1.05, [hx, hy] = iso(cx + dx * 0.35, cy + dy * 0.35, z0 + 0.55);
    const bx = cx - dx * back, by = cy - dy * back, bz = thrown ? z0 + 1.9 : z0 + 1.55;
    const [ex, ey] = iso(bx, by, bz);
    c.lineCap = "round";
    c.strokeStyle = "#6b4220"; c.lineWidth = U * 0.2; c.beginPath(); c.moveTo(hx, hy); c.lineTo(ex, ey); c.stroke();
    c.strokeStyle = "#9c6232"; c.lineWidth = U * 0.09; c.beginPath(); c.moveTo(hx, hy - U * 0.03); c.lineTo(ex, ey - U * 0.03); c.stroke();
    c.lineCap = "butt";
    box(cx + dx * 0.35 - 0.25, cy + dy * 0.35 - 0.25, 0.5, 0.5, z0 + 0.2, 0.4, P.iron);   // the counterweight
    // The basket, and the rocks in it (a clutch of them: they scatter).
    circle(ex, ey, U * 0.36, "#5a3a1e", OUTLINE);
    circle(ex, ey - U * 0.04, U * 0.28, "#7a5228");
    if (!thrown) for (const [ox, oy, r] of [[-0.12, -0.1, 0.15], [0.12, -0.12, 0.14], [0, -0.24, 0.13], [0.02, -0.02, 0.12]])
      boulderShape(ex + ox * U, ey + oy * U, r * U);
  },
  // A post with its hero's banner. ctx.hero: who stands there (the cloth takes his color).
  hero_banner(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + 0.6, cy = y + 0.6;
    const hero = ctx && ctx.hero, col = hero ? troopColor(hero) : "#c9b48a";
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.22, P.stone);
    box(cx - 0.13, cy - 0.13, 0.26, 0.26, 0.22, 6.0, P.wood);                             // the pole
    box(cx - 0.75, cy - 0.06, 1.5, 0.12, 5.95, 0.14, P.wood);                             // the cross bar
    sphere(cx, cy, 6.45, 0.2, "#fff1a6", "#c99a10");
    // The cloth hangs from the bar, facing the viewer, with a notched foot.
    const top = 5.9, bot = 3.4, w = 0.68;
    poly([iso(cx - w, cy, top), iso(cx + w, cy, top), iso(cx + w, cy, bot), iso(cx, cy, bot + 0.6), iso(cx - w, cy, bot)], col);
    poly([iso(cx - w, cy, top), iso(cx + w, cy, top), iso(cx + w, cy, top - 0.3), iso(cx - w, cy, top - 0.3)], "#f6c632");
    const [ex, ey] = iso(cx, cy, 4.75);
    circle(ex, ey, U * 0.24, "#f6c632", OUTLINE);
    if (hero && U * 0.26 >= 6) {
      c.font = `800 ${U * 0.26}px ui-sans-serif, system-ui, sans-serif`;
      c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "rgba(60, 30, 0, .85)";
      c.fillText(String(hero)[0].toUpperCase(), ex, ey + U * 0.01);
    }
  },
  // ---- traps. ctx.lit: set off, fuse burning. ctx.sprung: 0..1, how far the spring is out.
  // A round grate with a swirl cut in it. ctx.lit: turning (its tornado is drawn by the viewer).
  // ---- town hall 15
  // The monolith: a dark stone obelisk on a stepped base, green runes glowing
  // up its faces and a gold shard floating over its tip. Level 2 has more runes
  // and a gold band.
  monolith(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const firing = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.3, MONO_STEP);
    box(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 0.3, 0.3, MONO_STEP);
    taperBox(cx, cy, 0.6, 0.34, 0.6, 3.0, MONO_STONE);
    pyramid(cx - 0.34, cy - 0.34, 0.68, 0.68, 3.6, 0.6, MONO_STONE);
    if (lv >= 2) {
      c.strokeStyle = "#d8b048"; c.lineWidth = Math.max(1, U * 0.07);
      for (const z of [1.0, 3.3]) {
        const r = lerp(0.6, 0.34, (z - 0.6) / 3.0);
        c.beginPath(); const [a1, a2] = iso(cx - r, cy + r, z), [b1, b2] = iso(cx + r, cy + r, z), [d1, d2] = iso(cx + r, cy - r, z);
        c.moveTo(a1, a2); c.lineTo(b1, b2); c.lineTo(d1, d2); c.stroke();
      }
    }
    // Runes up the two faces you see.
    const glow = firing ? "#eafff4" : "#7cf2c0", n = lv >= 2 ? 6 : 4;
    c.strokeStyle = glow; c.lineWidth = Math.max(0.8, U * 0.05);
    c.beginPath();
    for (let i = 0; i < n; i++) {
      const z = 1.2 + (i * 2.2) / n, r = lerp(0.6, 0.34, (z - 0.6) / 3.0), k = (i * 7 + b.id) % 3;
      const [lx, ly] = iso(cx - r * 0.2 + (k - 1) * r * 0.2, cy + r, z), [rx, ry] = iso(cx + r, cy + r * 0.2 - (k - 1) * r * 0.2, z);
      c.moveTo(lx - U * 0.08, ly - U * 0.04); c.lineTo(lx + U * 0.08, ly + U * 0.04); c.moveTo(lx, ly - U * 0.1); c.lineTo(lx, ly + U * 0.06);
      c.moveTo(rx - U * 0.08, ry + U * 0.04); c.lineTo(rx + U * 0.08, ry - U * 0.04); c.moveTo(rx, ry - U * 0.1); c.lineTo(rx, ry + U * 0.06);
    }
    c.stroke();
    // The shard over the tip.
    const [sx, sy] = iso(cx, cy, 4.75), R = U * 0.32;
    circle(sx, sy, R * (firing ? 1.6 : 1.1), firing ? "rgba(170, 255, 210, .55)" : "rgba(120, 240, 190, .25)");
    poly([[sx, sy - R * 1.3], [sx + R * 0.55, sy], [sx, sy + R * 0.9], [sx - R * 0.55, sy]], "#f0c850", "rgba(90, 60, 0, .8)");
    poly([[sx, sy - R * 1.3], [sx + R * 0.55, sy], [sx, sy + R * 0.9]], "#c8962a", null);
  },
  // A spell tower: a round stone tower with a ring of stones floating round its
  // top, holding a big spell orb in a cradle. The orb takes the tower's spell:
  // rage purple, poison green, invisibility pale blue. ctx.spent: it has cast
  // and waits for its spell to come back (the orb is small and dim).
  spell_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const [light, dark, glow] = SPELL_TOWER_ORBS[b.mode] || SPELL_TOWER_ORBS.rage, spent = !!(ctx && ctx.spent);
    plate(b);
    cylinder(cx, cy, 0.82, 0, 0.4, P.stone);
    cylinder(cx, cy, 0.55, 0.4, 1.7, SPELL_TOWER_WALL);
    c.fillStyle = "rgba(40, 30, 50, .55)";                                            // a slit window
    const [wx, wy] = iso(cx + 0.1, cy + 0.55, 1.45); c.fillRect(wx - U * 0.05, wy - U * 0.28, U * 0.1, U * 0.3);
    cylinder(cx, cy, 0.7, 2.1, 0.22, lv >= 3 ? EAGLE_GOLD : P.stone);
    for (const d of [-1, 1]) {                                                         // the cradle's arms
      const [ax, ay] = iso(cx + d * 0.42, cy - d * 0.42, 2.3), [bx, by] = iso(cx + d * 0.66, cy - d * 0.66, 3.35);
      c.strokeStyle = lv >= 2 ? "#c89a3a" : "#5a5560"; c.lineWidth = Math.max(1.2, U * 0.12); c.lineCap = "round";
      c.beginPath(); c.moveTo(ax, ay); c.quadraticCurveTo(bx + d * U * 0.3, (ay + by) / 2, bx, by); c.stroke(); c.lineCap = "butt";
    }
    const [ox, oy] = iso(cx, cy, 2.95), R = U * (spent ? 0.3 : 0.44);
    if (!spent) circle(ox, oy, R * 1.5, glow);
    const g = c.createRadialGradient(ox - R * 0.35, oy - R * 0.4, R * 0.1, ox, oy, R);
    g.addColorStop(0, spent ? "#d8d4dc" : light); g.addColorStop(1, spent ? "#5a5660" : dark);
    c.beginPath(); c.arc(ox, oy, R, 0, Math.PI * 2); c.fillStyle = g; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    if (!spent) spellGlyph(`${b.mode || "rage"}_spell`, ox, oy, R * 0.55, "rgba(255, 255, 255, .85)", null);
    // Stones floating round it.
    for (let i = 0; i < 4; i++) {
      const a = i * Math.PI / 2 + 0.4, [px, py] = iso(cx + Math.cos(a) * 0.75, cy + Math.sin(a) * 0.75, 2.55 + (i & 1) * 0.15);
      poly([[px - U * 0.1, py], [px, py - U * 0.1], [px + U * 0.1, py], [px, py + U * 0.08]], "#9a94a4");
    }
  },
  // ---- town hall 16
  // The ricochet cannon: a squat bronze cannon with a bell mouth on a turning
  // ring, a coiled spring round its barrel and steel deflector fins either side
  // (its balls bounce on), spiked balls stacked by it. Level 2 has gold bands.
  ricochet_cannon(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const [dx, dy] = pointing(ctx), fired = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.42, P.darkStone);
    for (const [lx, ly] of [[0.25, 0.25], [s - 0.6, 0.25], [0.25, s - 0.6], [s - 0.6, s - 0.6]])
      box(x + lx, y + ly, 0.35, 0.35, 0.42, 0.16, P.stone);
    cylinder(cx, cy, 1.05, 0.42, 0.2, RICO_RING);
    cylinder(cx, cy, 0.78, 0.62, 0.14, lv >= 2 ? EAGLE_GOLD : P.iron);
    // The fins: two curved steel plates beside the barrel, across the aim.
    const qx = -dy, qy = dx;
    for (const k of [-1, 1]) {
      const fx = cx + qx * 0.72 * k, fy = cy + qy * 0.72 * k;
      poly([iso(fx - dx * 0.45, fy - dy * 0.45, 0.76), iso(fx + dx * 0.35, fy + dy * 0.35, 0.76),
            iso(fx + dx * 0.25 + qx * 0.12 * k, fy + dy * 0.25 + qy * 0.12 * k, 1.55), iso(fx - dx * 0.35, fy - dy * 0.35, 1.35)], "#8c96a8");
    }
    // The barrel: breech at the middle, a bell mouth out front.
    const recoil = fired ? -0.18 : 0;
    const [ax, ay] = iso(cx - dx * 0.35 + dx * recoil, cy - dy * 0.35 + dy * recoil, 1.05), [ex, ey] = iso(cx + dx * (1.25 + recoil), cy + dy * (1.25 + recoil), 1.25);
    c.lineCap = "round";
    c.strokeStyle = "#7a4e1e"; c.lineWidth = U * 0.42; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
    c.strokeStyle = "#c8873a"; c.lineWidth = U * 0.16; c.beginPath(); c.moveTo(ax, ay - U * 0.08); c.lineTo(ex, ey - U * 0.08); c.stroke();
    c.lineCap = "butt";
    // The spring coiled round it.
    c.strokeStyle = "#d8dde6"; c.lineWidth = Math.max(0.8, U * 0.045);
    c.beginPath();
    for (let i = 0; i <= 10; i++) {
      const t = 0.15 + i * 0.05, px = lerp(ax, ex, t), py = lerp(ay, ey, t), w = (i & 1 ? 1 : -1) * U * 0.24;
      if (i) c.lineTo(px + w * 0.2, py + w); else c.moveTo(px + w * 0.2, py + w);
    }
    c.stroke();
    if (lv >= 2) for (const t of [0.12, 0.8]) circle(lerp(ax, ex, t), lerp(ay, ey, t), U * 0.2, null, "#f0c850");
    circle(ex, ey, U * 0.27, "#9a6428", OUTLINE);                                    // the bell mouth
    circle(ex, ey, U * 0.16, "#120c08");
    if (fired) circle(ex, ey, U * 0.4, "rgba(255, 220, 140, .7)");
    // Spiked balls stacked at the right-hand corner.
    for (const [ox, oy, oz] of [[s - 0.55, 0.45, 0.62], [s - 0.5, 0.85, 0.62], [s - 0.6, 0.65, 0.9]]) {
      const [bx, by] = iso(x + ox, y + oy, oz);
      spikeBall(bx, by, U * 0.17);
    }
  },
  // The multi-archer tower: a broad stone keep on timber legs carrying a wide
  // platform with three archers on it, each with its own target, under a tall
  // three-sided roof with a pennant at each eave. ctx.aims: where each archer
  // aims ([dx, dy] or null), ctx.zap: a volley just went. Level 2 has a teal roof.
  multi_archer_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const aims = (ctx && ctx.aims) || [], fired = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.55, P.stone);
    for (const [lx, ly] of [[0.45, 0.45], [s - 0.8, 0.45], [0.45, s - 0.8], [s - 0.8, s - 0.8]])
      box(x + lx, y + ly, 0.35, 0.35, 0.55, 2.0, P.wood);
    box(x + 0.95, y + 0.95, s - 1.9, s - 1.9, 0.55, 2.0, MAT_KEEP);
    poly([iso(cx - 0.15, cy + (s - 1.9) / 2, 1.0), iso(cx + 0.15, cy + (s - 1.9) / 2, 1.0),
          iso(cx + 0.15, cy + (s - 1.9) / 2, 1.9), iso(cx - 0.15, cy + (s - 1.9) / 2, 1.9)], "#3a2a1a");   // a door
    box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 2.55, 0.28, P.plank);
    // The roof on four posts over the middle of the platform, a pennant on top.
    for (const [lx, ly] of [[0.75, 0.75], [s - 0.9, 0.75], [0.75, s - 0.9]]) box(x + lx, y + ly, 0.15, 0.15, 2.83, 0.95, P.wood);
    pyramid(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 3.78, 1.2, lv >= 2 ? MAT_ROOF2 : P.roof);
    box(x + s - 0.9, y + s - 0.9, 0.15, 0.15, 2.83, 0.95, P.wood);
    flag(cx, cy, 4.98, 5.6, "#3ab0b8", 0.45);
    // The archers: three hooded figures round the front of the platform, each
    // turned to its own target (ctx.aims), back to front.
    const spots = [[s - 0.5, 0.7], [0.7, s - 0.5], [s - 0.55, s - 0.55]];
    spots.forEach((p, i) => {
      const ax = x + p[0], ay = y + p[1], [hx, hy] = iso(ax, ay, 2.83), aim = aims[i];
      poly([[hx - U * 0.13, hy], [hx + U * 0.13, hy], [hx + U * 0.09, hy - U * 0.36], [hx - U * 0.09, hy - U * 0.36]], i === 2 ? "#2f7a8a" : "#3a8a6a");
      circle(hx, hy - U * 0.45, U * 0.13, "#f2c28c", OUTLINE);
      c.fillStyle = "#1f5a5a"; c.beginPath(); c.arc(hx, hy - U * 0.48, U * 0.145, Math.PI, 0); c.fill();
      // The bow, held toward the target when it has one.
      const [bdx, bdy] = aim || [0.7071, 0.7071], [tx, ty] = iso(ax + bdx, ay + bdy, 2.83);
      const ang = Math.atan2(ty - hy, tx - hx), bx = hx + Math.cos(ang) * U * 0.26, by = hy - U * 0.26 + Math.sin(ang) * U * 0.16;
      c.strokeStyle = "#6b4220"; c.lineWidth = Math.max(0.8, U * 0.055);
      c.beginPath(); c.arc(bx, by, U * 0.22, ang - 1.2, ang + 1.2); c.stroke();
      c.strokeStyle = "rgba(240, 235, 220, .8)"; c.lineWidth = Math.max(0.5, U * 0.02);
      c.beginPath(); c.moveTo(bx + Math.cos(ang - 1.2) * U * 0.22, by + Math.sin(ang - 1.2) * U * 0.22);
      c.lineTo(bx + Math.cos(ang + 1.2) * U * 0.22, by + Math.sin(ang + 1.2) * U * 0.22); c.stroke();
      if (aim && fired) circle(bx, by, U * 0.18, "rgba(255, 240, 180, .7)");
    });
    // A pennant at each side eave.
    for (const [lx, ly] of [[s - 0.55, 0.55], [0.55, s - 0.55]]) flag(x + lx, y + ly, 3.78, 4.3, "#f2c232", 0.3);
  },
  tornado_trap(b, ctx) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2, lit = !!(ctx && ctx.lit);
    groundEllipse(cx, cy, 0.44 * b.size, "rgba(60, 45, 30, .35)", null);
    cylinder(cx, cy, 0.36 * b.size, 0, 0.14, P.slate);
    const [sx, sy] = iso(cx, cy, 0.15), R = 0.3 * b.size * TW * 0.7071, turn = lit ? animFrame * 0.6 : 0;
    c.strokeStyle = lit ? "#e8f6ff" : "#a8d8f0"; c.lineWidth = Math.max(1, U * 0.05);
    for (let k = 0; k < 3; k++) {
      c.beginPath();
      for (let i = 0; i <= 12; i++) {
        const a = turn + (k * 2 * Math.PI) / 3 + i * 0.32, rr = R * (0.15 + i * 0.07);
        const px = sx + Math.cos(a) * rr, py = sy + Math.sin(a) * rr * 0.5;
        if (i) c.lineTo(px, py); else c.moveTo(px, py);
      }
      c.stroke();
    }
  },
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
  // The multi-gear tower: a round bronze tower with a great cog on each side,
  // and a turret on top that is built for its mode: long range, one long
  // barrel with a sight; fast attack, four short barrels round a drum that
  // spins while it fires. A ring in the mode's color round the turret.
  multi_gear_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const [dx, dy] = pointing(ctx), fired = !!(ctx && ctx.zap), fast = b.mode === "fast_attack";
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.4, P.darkStone);
    cylinder(cx, cy, 1.1, 0.4, 1.1, GEAR_BODY);
    for (const z of [0.55, 1.35]) cylinder(cx, cy, 1.14, z, 0.1, lv >= 2 ? EAGLE_GOLD : P.copper);
    // Cogs on the two faces we see, turning while it fires.
    const spin = fired ? animFrame * 0.5 : 0;
    for (const [ox, oy] of [[0.55, 1.0], [1.0, 0.55]]) {
      const [gx, gy] = iso(cx + ox * 0.95, cy + oy * 0.95, 1.0);
      c.save(); c.translate(gx, gy); c.rotate(spin); gearShape(0, 0, U * 0.36, lv >= 2 ? "#d8b048" : "#b87838"); c.restore();
    }
    cylinder(cx, cy, 0.8, 1.5, 0.35, P.iron);
    c.lineWidth = Math.max(1.5, U * 0.08);
    groundEllipse(cx, cy, 0.78, null, modeColor(b.mode || "long_range"), 1.86);
    const qx = -dy, qy = dx, z = 2.2;
    c.lineCap = "round";
    if (fast) {
      // Four short barrels round a drum.
      cylinder(cx, cy, 0.42, 1.85, 0.4, GEAR_BODY);
      const roll = fired ? animFrame * 0.9 : 0;
      for (let i = 0; i < 4; i++) {
        const a = roll + (i * Math.PI) / 2, ox = qx * Math.cos(a) * 0.16, oy = qy * Math.cos(a) * 0.16, oz = Math.sin(a) * 0.16;
        const [ax, ay] = iso(cx + ox, cy + oy, z + oz), [ex, ey] = iso(cx + ox + dx * 1.05, cy + oy + dy * 1.05, z + oz + 0.05);
        c.strokeStyle = "#2a2c32"; c.lineWidth = U * 0.13; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
        c.strokeStyle = "#7a808c"; c.lineWidth = U * 0.05; c.beginPath(); c.moveTo(ax, ay - U * 0.03); c.lineTo(ex, ey - U * 0.03); c.stroke();
      }
      const [mx, my] = iso(cx + dx * 1.05, cy + dy * 1.05, z + 0.05);
      circle(mx, my, U * 0.17, "#3a3c44", OUTLINE);
      if (fired) circle(mx, my, U * (0.3 + 0.08 * (animFrame & 1)), "rgba(255, 210, 110, .75)");
    } else {
      // One long barrel with a sight on top.
      const recoil = fired ? -0.15 : 0;
      cylinder(cx, cy, 0.38, 1.85, 0.35, GEAR_BODY);
      const [ax, ay] = iso(cx - dx * 0.4, cy - dy * 0.4, z), [ex, ey] = iso(cx + dx * (1.55 + recoil), cy + dy * (1.55 + recoil), z + 0.15);
      c.strokeStyle = "#2a2c32"; c.lineWidth = U * 0.26; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
      c.strokeStyle = "#8a92a0"; c.lineWidth = U * 0.08; c.beginPath(); c.moveTo(ax, ay - U * 0.06); c.lineTo(ex, ey - U * 0.06); c.stroke();
      const [sx0, sy0] = iso(cx - dx * 0.1, cy - dy * 0.1, z + 0.4), [sx1, sy1] = iso(cx + dx * 0.5, cy + dy * 0.5, z + 0.45);
      c.strokeStyle = "#1e2026"; c.lineWidth = U * 0.1; c.beginPath(); c.moveTo(sx0, sy0); c.lineTo(sx1, sy1); c.stroke();
      circle(sx1, sy1, U * 0.06, "#8ab4ff");
      circle(ex, ey, U * 0.12, "#121216");
      if (fired) circle(ex, ey, U * 0.35, "rgba(190, 215, 255, .75)");
    }
    c.lineCap = "butt";
  },
  // The firespitter: a squat stone furnace with a bronze dragon's head on the
  // front that faces one way (ctx.facing) and never turns; two fuel tanks on
  // its back. ctx.zap: it is spitting (fire at the jaws).
  firespitter(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv = b.level || 1;
    const fa = ctx && Number.isFinite(ctx.facing) ? ctx.facing : Number.isFinite(b.facing) ? b.facing : Math.PI / 4;
    const dx = Math.cos(fa), dy = Math.sin(fa), qx = -dy, qy = dx, fired = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.2, y + 0.2, s - 0.4, s - 0.4, 0, 0.45, P.darkStone);
    // The tanks on the back (drawn first when they are at the back of the picture).
    const tanks = [-1, 1].map((k) => [cx - dx * 0.75 + qx * 0.45 * k, cy - dy * 0.75 + qy * 0.45 * k]);
    const back = (dx + dy) > 0;
    const drawTanks = () => { for (const [tx, ty] of tanks) { cylinder(tx, ty, 0.28, 0.45, 0.9, SPIT_TANK); sphere(tx, ty, 1.4, 0.22, "#e8a060", "#7a3010"); } };
    if (back) drawTanks();
    cylinder(cx, cy, 0.85, 0.45, 0.85, SPIT_STONE);
    cylinder(cx, cy, 0.9, 1.3, 0.12, lv >= 2 ? EAGLE_GOLD : P.copper);
    // A glowing grate in the furnace's side facing us.
    const [gx, gy] = iso(cx + 0.62, cy + 0.62, 0.85);
    c.fillStyle = fired ? "#ffd070" : "#d8501a"; c.fillRect(gx - U * 0.22, gy - U * 0.12, U * 0.44, U * 0.2);
    c.strokeStyle = "#2a1a10"; c.lineWidth = Math.max(0.8, U * 0.04);
    c.beginPath(); for (const k of [-0.11, 0, 0.11]) { c.moveTo(gx + k * U, gy - U * 0.12); c.lineTo(gx + k * U, gy + U * 0.08); } c.stroke();
    // The head: a bronze dragon's head on a neck, jaws open round a glowing
    // throat, two eyes and two horns swept back.
    const at = (d, k, z) => iso(cx + dx * d + qx * k, cy + dy * d + qy * k, z);
    const [nx, ny] = at(0, 0, 1.3), [hx, hy] = at(0.5, 0, 1.95);
    c.lineCap = "round";
    c.strokeStyle = "#6a3e18"; c.lineWidth = U * 0.46; c.beginPath(); c.moveTo(nx, ny); c.lineTo(hx, hy); c.stroke();
    c.strokeStyle = "#b8783a"; c.lineWidth = U * 0.3; c.beginPath(); c.moveTo(nx, ny); c.lineTo(hx, hy); c.stroke();
    c.lineCap = "butt";
    const horns = () => { for (const k of [-1, 1]) {
      const [ax, ay] = at(0.35, 0.18 * k, 2.15), [bx, by] = at(-0.2, 0.42 * k, 2.85), [mx, my] = at(0.1, 0.36 * k, 2.6);
      poly([[ax - U * 0.07, ay], [mx, my], [bx, by], [ax + U * 0.07, ay]], "#efe2c4");
    } };
    const away = (dx + dy) < 0;                       // facing away: the horns are in front of the head
    if (!away) horns();
    circle(hx, hy, U * 0.34, "#a8682a", OUTLINE);
    const [tx, ty] = at(1.25, 0, 1.75), [ux, uy] = at(0.7, 0, 2.15), [lx, ly] = at(0.7, 0, 1.55), [bx2, by2] = at(1.15, 0, 1.45);
    poly([[ux - U * 0.18, uy], [tx, ty - U * 0.12], [tx, ty + U * 0.02], [ux + U * 0.18, uy + U * 0.2]], "#c8883a");      // the upper jaw
    poly([[lx - U * 0.16, ly], [bx2, by2 + U * 0.05], [bx2, by2 - U * 0.08], [lx + U * 0.16, ly - U * 0.15]], "#8a5424");  // the lower jaw
    const [gx2, gy2] = at(0.95, 0, 1.68);
    circle(gx2, gy2, U * 0.13, fired ? "#fff3b0" : "#ff6a1a");                                                      // the throat
    for (const k of [-1, 1]) { const [ex, ey] = at(0.6, 0.17 * k, 2.12); circle(ex, ey, U * 0.065, fired ? "#fff3b0" : "#ffb030", "#3a1a08"); }
    if (away) horns();
    if (fired) { circle(tx, ty, U * 0.45, "rgba(255, 150, 40, .5)"); flame(tx, ty + U * 0.15, U * 0.55, U * 0.24, b.id, true); }
    if (!back) drawTanks();
  },
  // The giga bomb: a huge black bomb held in a riveted iron cradle, gold bands
  // round it and a thick fuse; the attacker can see it. ctx.lit: going off.
  giga_bomb(b, ctx) {
    const s = b.size || 2, cx = b.x + s / 2, cy = b.y + s / 2, lit = !!(ctx && ctx.lit), lv = b.level || 1;
    groundEllipse(cx, cy, 0.48 * s, "rgba(50, 35, 25, .4)", null);
    for (const k of [-1, 1]) {
      const [ax, ay] = iso(cx + k * 0.55, cy - k * 0.55, 0), [bx, by] = iso(cx + k * 0.55, cy - k * 0.55, 0.9);
      c.strokeStyle = "#3a3a42"; c.lineWidth = U * 0.16; c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke();
    }
    sphere(cx, cy, 0.95, 0.85, lit && (animFrame & 1) ? "#8a5a50" : "#62626e", "#101014");
    const [sx, sy] = iso(cx, cy, 0.95), R = 0.85 * U * 0.7071;
    c.strokeStyle = lv >= 3 ? "#f2d060" : "#c8a040"; c.lineWidth = Math.max(1, R * 0.16);
    c.beginPath(); c.ellipse(sx, sy, R * 0.98, R * 0.32, 0, 0.05, Math.PI - 0.05); c.stroke();
    c.beginPath(); c.ellipse(sx, sy, R * 0.32, R * 0.98, 0, Math.PI * 0.55, Math.PI * 1.45); c.stroke();
    c.strokeStyle = "#d43b2e"; c.lineWidth = Math.max(1, R * 0.1);
    c.beginPath(); c.ellipse(sx, sy + R * 0.42, R * 0.82, R * 0.22, 0, 0.1, Math.PI - 0.1); c.stroke();
    // A skull-white mark on its face: it is not hidden.
    circle(sx - R * 0.35, sy - R * 0.1, R * 0.17, "#efe6d6");
    c.fillStyle = "#101014"; c.fillRect(sx - R * 0.42, sy - R * 0.13, R * 0.05, R * 0.05); c.fillRect(sx - R * 0.32, sy - R * 0.13, R * 0.05, R * 0.05);
    // The fuse: a short thick cord with a spark.
    const [fx, fy] = [sx + R * 0.45, sy - R * 0.95];
    c.strokeStyle = "#c8a060"; c.lineWidth = Math.max(1, U * 0.08);
    c.beginPath(); c.moveTo(sx + R * 0.25, sy - R * 0.8); c.quadraticCurveTo(sx + R * 0.6, sy - R * 1.05, fx + R * 0.2, fy - R * 0.3); c.stroke();
    if (lit) {
      const big = animFrame & 1;
      circle(fx + R * 0.2, fy - R * 0.3, R * (big ? 0.55 : 0.4), "rgba(255, 190, 60, .5)");
      circle(fx + R * 0.2, fy - R * 0.3, R * 0.2, big ? "#fff3b0" : "#ff7a1e");
    }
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
  seeking_air_mine(b, ctx) {
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
    groundEllipse(cx, cy, 0.4 * b.size, "rgba(60, 45, 30, .35)", null);
    const [sx, sy] = iso(cx, cy, 0.4), [bx, by] = iso(cx, cy, 1.55);
    c.strokeStyle = "#cfc6b0"; c.lineWidth = Math.max(1, U * 0.04);
    c.beginPath(); c.moveTo(sx, sy); c.lineTo(bx, by); c.stroke();
    spikedMine(cx, cy, 0.38, 0.27 * b.size, !!(ctx && ctx.lit));
    sphere(cx, cy, 1.6, 0.34 * b.size, "#8a8a9c", "#26262e");
  },
  // A coffin in the ground. b.mode "air": small blue bat wings on the lid; set off
  // (ctx.lit) it glows, spent (ctx.sprung) the lid lies open beside it.
  skeleton_trap(b, ctx) {
    const x = b.x, y = b.y, cx = x + 0.5, cy = y + 0.5, air = b.mode === "air";
    const open = (ctx && ctx.sprung) > 0, lit = !!(ctx && ctx.lit);
    box(x + 0.22, y + 0.12, 0.56, 0.76, 0, 0.16, COFFIN);
    if (open) {
      poly([iso(x + 0.27, y + 0.17, 0.17), iso(x + 0.73, y + 0.17, 0.17), iso(x + 0.73, y + 0.83, 0.17), iso(x + 0.27, y + 0.83, 0.17)], "#1c1410");
      box(x + 0.62, y + 0.2, 0.5, 0.7, 0, 0.08, COFFIN);
    } else {
      box(x + 0.2, y + 0.1, 0.6, 0.8, 0.16, 0.08, COFFIN);
      const [sx, sy] = iso(cx, cy, 0.25);
      circle(sx, sy, U * 0.11, "#eee8d6", OUTLINE);                                  // a skull on the lid
      circle(sx - U * 0.04, sy, U * 0.025, "#222"); circle(sx + U * 0.04, sy, U * 0.025, "#222");
      if (air) for (const d of [-1, 1])
        poly([[sx + d * U * 0.1, sy - U * 0.02], [sx + d * U * 0.36, sy - U * 0.16], [sx + d * U * 0.28, sy + U * 0.02],
              [sx + d * U * 0.2, sy - U * 0.02]], "#7fd4ff");
    }
    if (lit) { const [gx, gy] = iso(cx, cy, 0.3); circle(gx, gy, U * (0.35 + (animFrame & 1) * 0.08), "rgba(150, 255, 170, .35)"); }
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

const HALL_ROOF2 = pal("#7a4dbd"), HALL_ROOF3 = pal("#b03a3a"), BOMB_TOWER_WALL = pal("#948a7a");
const HELPER_ROOF = pal("#4f9a4a"), COFFIN = pal("#6b5040");
const INFERNO_DRUM = pal("#7a3a2a"), BOB_ROOF = pal("#3f9a84");
const EAGLE_RING = pal("#8a7a62"), EAGLE_GOLD = pal("#c89a3a");

// Town hall 16.
const RICO_RING = pal("#6a6e78"), MAT_KEEP = pal("#a89a86"), MAT_ROOF2 = pal("#2f8a8a");
// A steel ball with spikes round it, radius r on screen (a ricochet cannon's shot).
function spikeBall(sx, sy, r) {
  c.fillStyle = "#3a3c44";
  c.beginPath();
  for (let i = 0; i < 16; i++) {
    const a = (i * Math.PI) / 8 + animFrame * 0.0, d = i & 1 ? r * 0.85 : r * 1.35;
    c.lineTo(sx + Math.cos(a) * d, sy + Math.sin(a) * d);
  }
  c.closePath(); c.fill();
  circle(sx, sy, r, "#55585f", OUTLINE);
  circle(sx - r * 0.35, sy - r * 0.35, r * 0.3, "#b8bcc6");
}

// Town hall 15.
const MONO_STONE = pal("#34303f"), MONO_STEP = pal("#5a5664"), SPELL_TOWER_WALL = pal("#8a8494");
// A spell tower's orb by its spell: [light, dark, glow].
const SPELL_TOWER_ORBS = { rage: ["#f1c8ff", "#8a2ac0", "rgba(200, 90, 255, .3)"],
  poison: ["#e0ff9a", "#4e7a1a", "rgba(160, 220, 60, .3)"], invisibility: ["#ffffff", "#7a8ad8", "rgba(210, 222, 255, .4)"] };
// A box that narrows as it goes up: square footprint of half-width r0 at z0,
// r1 at z0 + h (an obelisk).
function taperBox(cx, cy, r0, r1, z0, h, p) {
  const z1 = z0 + h;
  const Wb = iso(cx - r0, cy + r0, z0), Sb = iso(cx + r0, cy + r0, z0), Eb = iso(cx + r0, cy - r0, z0);
  const Nt = iso(cx - r1, cy - r1, z1), Et = iso(cx + r1, cy - r1, z1), St = iso(cx + r1, cy + r1, z1), Wt = iso(cx - r1, cy + r1, z1);
  poly([Wt, St, Sb, Wb], p.left);
  poly([St, Et, Eb, Sb], p.right);
  poly([Nt, Et, St, Wt], p.top);
}
const GIGA_WALL = pal("#6a7c9c"), GIGA_TRIM = pal("#d8b048"), GIGA_ROOF = pal("#3a4258");
// A cog of radius R (pixels) centered on (x, y).
function gearShape(x, y, R, fill) {
  c.beginPath();
  for (let i = 0; i < 20; i++) { const a = (i / 20) * Math.PI * 2, rr = i % 2 ? R : R * 0.78; c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); }
  c.closePath(); c.fillStyle = fill; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
  circle(x, y, R * 0.35, "#5a4a2a");
}
// Town hall 12: a steel-blue keep with gold trim and four copper pylons, and
// the Giga Tesla on its roof. ctx.awake: false = asleep (shut in its dome),
// true = awake (the coil out, its orb crackling); not given (the editor): the
// coil shown out, calm. ctx.heat > 0: its beams are on (the orb blazes).
function gigaHall(b, ctx) {
  const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
  const awake = ctx && ctx.awake, asleep = awake === false, firing = !!(ctx && ctx.heat);
  plate(b);
  box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 0, 0.6, P.darkStone);
  box(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 0.6, 1.55, GIGA_WALL);
  box(x + 0.5, y + 0.5, s - 1.0, s - 1.0, 2.15, 0.16, GIGA_TRIM);
  // The door on the front face, windows glowing on the right one.
  poly([iso(x + 1.55, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 1.6),
        iso(x + 1.55, y + s - 0.55, 1.6)], "#3a2a1a");
  for (const wy of [1.15, 2.25])
    poly([iso(x + s - 0.55, y + wy, 1.2), iso(x + s - 0.55, y + wy + 0.55, 1.2), iso(x + s - 0.55, y + wy + 0.55, 1.75),
          iso(x + s - 0.55, y + wy, 1.75)], asleep ? "#4a7a9a" : "#9ff0ff");
  // The four pylons at the corners: stone posts with copper coils.
  for (const [px, py] of [[x + 0.2, y + 0.2], [x + s - 0.65, y + 0.2], [x + 0.2, y + s - 0.65], [x + s - 0.65, y + s - 0.65]]) {
    box(px, py, 0.45, 0.45, 0.6, 1.0, P.darkStone);
    cylinder(px + 0.225, py + 0.225, 0.17, 1.6, 0.75, P.copper);
    sphere(px + 0.225, py + 0.225, 2.5, 0.14, asleep ? "#9ab8c8" : "#e8fbff", asleep ? "#4a6070" : "#3aa6e0");
  }
  pyramid(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 2.31, 0.75, GIGA_ROOF);
  if (asleep) {
    // Shut in: a riveted dome on the roof, the coil's tip just showing.
    cylinder(cx, cy, 0.7, 2.9, 0.25, P.iron);
    sphere(cx, cy, 3.35, 0.62, "#8a93a4", "#2c313a");
    sphere(cx, cy, 3.95, 0.13, "#9ab8c8", "#3a5a70");
    return;
  }
  // Out: a column, copper rings stacked up it and the orb on top.
  cylinder(cx, cy, 0.52, 2.9, 0.3, P.iron);
  cylinder(cx, cy, 0.22, 3.2, 1.6, P.iron);
  for (let k = 0; k < 4; k++) cylinder(cx, cy, 0.5 - k * 0.07, 3.35 + k * 0.38, 0.14, P.copper);
  const [ox, oy] = iso(cx, cy, TESLA_ORB_Z);
  if (awake) circle(ox, oy, U * (firing ? 0.95 : 0.7), firing ? "rgba(150, 225, 255, .5)" : "rgba(120, 200, 255, .32)");
  sphere(cx, cy, TESLA_ORB_Z, 0.42, firing ? "#ffffff" : "#e8fbff", "#3aa6e0");
  if (awake) {
    // Sparks crawling over the orb (a new shape every other frame).
    const rand = rng(b.id * 7 + (animFrame >> 1) + 1), join = c.lineJoin;
    c.strokeStyle = firing ? "#ffffff" : "#bfefff"; c.lineWidth = Math.max(1, U * 0.05); c.lineJoin = "round";
    c.beginPath();
    for (let i = 0; i < 3; i++) {
      const a = rand() * Math.PI * 2;
      let px = ox + Math.cos(a) * U * 0.3, py = oy + Math.sin(a) * U * 0.3;
      c.moveTo(px, py);
      for (let k = 1; k <= 3; k++) {
        px = ox + Math.cos(a) * U * (0.3 + k * 0.17) + (rand() - 0.5) * U * 0.25;
        py = oy + Math.sin(a) * U * (0.3 + k * 0.17) + (rand() - 0.5) * U * 0.25;
        c.lineTo(px, py);
      }
    }
    c.stroke(); c.lineJoin = join;
  }
}

// Town hall 13: a dark red keep with gold trim and four fire braziers, and the
// Giga Inferno on its roof: a great iron brazier on a column, three prongs round
// its fire. ctx.awake: false = asleep (shut under a lid, embers glowing through),
// true = awake (the fire up); not given (the editor): awake, calm. ctx.heat > 0:
// its beams are on (the fire burns white).
// From level 16 the hall is in midnight blue with a gold roof and a crown round the brazier.
const INF_WALL16 = pal("#2e3a6a"), INF_ROOF16 = pal("#b88a2a");
const INF_WALL = pal("#6a3038"), INF_TRIM = pal("#d8a040"), INF_ROOF = pal("#33242e"), INF_BOWL = pal("#4a3a3a");
function gigaInfernoHall(b, ctx) {
  const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
  const awake = ctx && ctx.awake, asleep = awake === false, firing = !!(ctx && ctx.heat), v16 = (b.level || 0) >= 16;
  plate(b);
  box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 0, 0.6, P.darkStone);
  box(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 0.6, 1.55, v16 ? INF_WALL16 : INF_WALL);
  box(x + 0.5, y + 0.5, s - 1.0, s - 1.0, 2.15, 0.16, INF_TRIM);
  // An arched door on the front face, windows glowing on the right one.
  poly([iso(x + 1.55, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 1.45),
        iso(x + 2.0, y + s - 0.55, 1.75), iso(x + 1.55, y + s - 0.55, 1.45)], "#2a1810");
  for (const wy of [1.15, 2.25])
    poly([iso(x + s - 0.55, y + wy, 1.2), iso(x + s - 0.55, y + wy + 0.55, 1.2), iso(x + s - 0.55, y + wy + 0.55, 1.75),
          iso(x + s - 0.55, y + wy, 1.75)], asleep ? "#8a3a20" : "#ffb04a");
  // Four corner braziers: stone posts with iron bowls, a small fire in each.
  for (const [px, py] of [[x + 0.2, y + 0.2], [x + s - 0.65, y + 0.2], [x + 0.2, y + s - 0.65], [x + s - 0.65, y + s - 0.65]]) {
    box(px, py, 0.45, 0.45, 0.6, 1.1, P.darkStone);
    cylinder(px + 0.225, py + 0.225, 0.22, 1.7, 0.22, P.iron);
    const [fx, fy] = iso(px + 0.225, py + 0.225, 1.92);
    if (asleep) circle(fx, fy, U * 0.1, "#c0401a");
    else flame(fx, fy, U * 0.42, U * 0.14, px * 3 + py, firing);
  }
  pyramid(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 2.31, 0.6, v16 ? INF_ROOF16 : INF_ROOF);
  cylinder(cx, cy, 0.55, 2.75, 0.3, P.iron);
  if (asleep) {
    // Shut in: a riveted lid on the brazier, embers glowing through slits.
    cylinder(cx, cy, 0.28, 3.05, 0.8, P.iron);
    cylinder(cx, cy, 0.78, 3.85, 0.38, INF_BOWL);
    sphere(cx, cy, 4.3, 0.6, "#7a6a68", "#2a1e1e");
    for (const a of [0.3, 1.9, 3.5, 5.1]) {
      const [sx, sy] = iso(cx + Math.cos(a) * 0.45, cy + Math.sin(a) * 0.45, 4.35);
      c.fillStyle = "#ff6a2a"; c.fillRect(sx - U * 0.08, sy - U * 0.02, U * 0.16, U * 0.05);
    }
    return;
  }
  // Out: a column, gold bands, the brazier and its prongs, the fire on top.
  cylinder(cx, cy, 0.28, 3.05, 0.8, P.iron);
  for (const z of [3.2, 3.55]) cylinder(cx, cy, 0.33, z, 0.1, INF_TRIM);
  cylinder(cx, cy, 0.82, 3.85, 0.42, INF_BOWL);
  groundEllipse(cx, cy, 0.7, firing ? "#ffe8a0" : "#3a140a", null, 4.27);
  const [fx, fy] = iso(cx, cy, 4.25);
  // The prongs, curving up and out round the fire: the back one behind the
  // flame, the left and right ones over its edges.
  const prong = (a) => {
    const [p0x, p0y] = iso(cx + Math.cos(a) * 0.8, cy + Math.sin(a) * 0.8, 4.2), [p1x, p1y] = iso(cx + Math.cos(a) * 0.95, cy + Math.sin(a) * 0.95, 5.3);
    c.strokeStyle = "#2a2a30"; c.lineWidth = Math.max(1.5, U * 0.12); c.lineCap = "round";
    c.beginPath(); c.moveTo(p0x, p0y); c.quadraticCurveTo(p0x + (p0x - fx) * 0.35, (p0y + p1y) / 2, p1x, p1y); c.stroke();
    c.lineCap = "butt";
    circle(p1x, p1y, U * 0.07, "#d8a040");
  };
  prong(Math.PI * 1.25);
  if (v16) for (let i = 0; i < 8; i++) {                                             // the crown's points
    const a = (i * Math.PI) / 4 + 0.39, [qx, qy] = iso(cx + Math.cos(a) * 0.86, cy + Math.sin(a) * 0.86, 4.25);
    if (Math.sin(a) + Math.cos(a) > 0.4) continue;                                    // the front ones go after the fire
    poly([[qx - U * 0.08, qy], [qx, qy - U * 0.32], [qx + U * 0.08, qy]], "#f2c850");
  }
  if (firing) circle(fx, fy - U * 0.6, U * 1.0, "rgba(255, 170, 60, .35)");
  flame(fx, fy, U * (firing ? 1.5 : 1.15), U * 0.55, b.id * 5 + 1, firing);
  prong(Math.PI * 0.75); prong(Math.PI * 1.75);
  if (v16) for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4 + 0.39, [qx, qy] = iso(cx + Math.cos(a) * 0.86, cy + Math.sin(a) * 0.86, 4.25);
    if (Math.sin(a) + Math.cos(a) <= 0.4) continue;
    poly([[qx - U * 0.08, qy], [qx, qy - U * 0.32], [qx + U * 0.08, qy]], "#f2c850");
    circle(qx, qy - U * 0.32, U * 0.05, "#7fe0ff");
  }
}

const GEAR_BODY = pal("#8a6a3a"), SPIT_STONE = pal("#6a5a50"), SPIT_TANK = pal("#b8542a");
const ART_WALL = pal("#3a3036"), ART_TRIM = pal("#e0a83a"), ART_ROOF = pal("#5a1e1a"), ART_TURRET = pal("#4a4248");
// Where the inferno artillery's fireballs leave: the mouth of its barrel.
const ARTILLERY_MOUTH_Z = 4.6;
// Town hall 17: a charcoal keep with lava running in its seams, gold trim and a
// dark red roof, four flame braziers at its corners, and the inferno artillery
// on top: a squat turret on a ring with a wide, short barrel that points
// where it aims (ctx.aim; else toward the viewer). The barrel glows inside and
// flares when a volley goes (ctx.zap). It is awake from the start.
function infernoArtilleryHall(b, ctx) {
  const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, fired = !!(ctx && ctx.zap);
  const [dx, dy] = pointing(ctx);
  plate(b);
  box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 0, 0.6, P.darkStone);
  box(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 0.6, 1.55, ART_WALL);
  // Lava seams down the two faces we see.
  c.strokeStyle = "#ff7a2a"; c.lineWidth = Math.max(1, U * 0.06);
  c.beginPath();
  for (const k of [0.3, 0.7]) {
    const [ax, ay] = iso(x + 0.55 + (s - 1.1) * k, y + s - 0.55, 2.1), [bx, by] = iso(x + 0.55 + (s - 1.1) * k + 0.15, y + s - 0.55, 0.7);
    c.moveTo(ax, ay); c.lineTo((ax + bx) / 2 - U * 0.08, (ay + by) / 2); c.lineTo(bx, by);
    const [ex, ey] = iso(x + s - 0.55, y + 0.55 + (s - 1.1) * k, 2.1), [fx, fy] = iso(x + s - 0.55, y + 0.55 + (s - 1.1) * k - 0.15, 0.7);
    c.moveTo(ex, ey); c.lineTo((ex + fx) / 2 + U * 0.08, (ey + fy) / 2); c.lineTo(fx, fy);
  }
  c.stroke();
  box(x + 0.5, y + 0.5, s - 1.0, s - 1.0, 2.15, 0.16, ART_TRIM);
  poly([iso(x + 1.55, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 0.6), iso(x + 2.45, y + s - 0.55, 1.45),
        iso(x + 2.0, y + s - 0.55, 1.75), iso(x + 1.55, y + s - 0.55, 1.45)], "#1a0e08");
  for (const [px, py] of [[x + 0.2, y + 0.2], [x + s - 0.65, y + 0.2], [x + 0.2, y + s - 0.65], [x + s - 0.65, y + s - 0.65]]) {
    box(px, py, 0.45, 0.45, 0.6, 1.1, P.darkStone);
    cylinder(px + 0.225, py + 0.225, 0.22, 1.7, 0.22, P.iron);
    const [fx, fy] = iso(px + 0.225, py + 0.225, 1.92);
    flame(fx, fy, U * 0.42, U * 0.14, px * 3 + py, fired);
  }
  pyramid(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 2.31, 0.55, ART_ROOF);
  // The turret: a gold ring, a dome, the barrel tilted up toward its aim.
  cylinder(cx, cy, 0.95, 2.75, 0.22, ART_TRIM);
  cylinder(cx, cy, 0.85, 2.97, 0.45, ART_TURRET);
  const recoil = fired ? -0.12 : 0, mz = ARTILLERY_MOUTH_Z;
  const [ax, ay] = iso(cx - dx * 0.35, cy - dy * 0.35, 3.3), [ex, ey] = iso(cx + dx * (1.3 + recoil), cy + dy * (1.3 + recoil), mz);
  const behind = dx + dy < 0;                       // aiming away: the barrel goes behind the dome
  const barrel = () => {
    c.lineCap = "round";
    c.strokeStyle = "#2a2226"; c.lineWidth = U * 0.6; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
    c.strokeStyle = "#6a5a5e"; c.lineWidth = U * 0.18; c.beginPath(); c.moveTo(ax, ay - U * 0.14); c.lineTo(ex, ey - U * 0.14); c.stroke();
    c.lineCap = "butt";
    c.strokeStyle = "#e0a83a"; c.lineWidth = U * 0.62;
    for (const t of [0.42, 0.72]) { c.beginPath(); c.moveTo(lerp(ax, ex, t), lerp(ay, ey, t)); c.lineTo(lerp(ax, ex, t + 0.05), lerp(ay, ey, t + 0.05)); c.stroke(); }
    circle(ex, ey, U * 0.3, "#3a2e30", OUTLINE);
    circle(ex, ey, U * 0.2, fired ? "#fff0b0" : "#ff6a1a");
    if (fired) { circle(ex, ey, U * 0.6, "rgba(255, 170, 60, .5)"); flame(ex, ey - U * 0.05, U * 0.7, U * 0.25, b.id, true); }
  };
  if (behind) barrel();
  sphere(cx, cy, 3.5, 0.62, "#8a7a7e", "#2a2026");
  const [kx, ky] = iso(cx, cy, 3.95);
  circle(kx, ky, U * 0.12, "#ffb040");
  if (!behind) barrel();
}

// Vines over a building an overgrowth spell tangled: creepers climbing its two
// front faces with leaves and a few flowers, a green mat at its foot, so it
// reads as out of the fight.
function tangleVines(b) {
  const x = b.x, y = b.y, s = b.size || 1, h = Math.min(topZ(b) * 0.75, 3.2);
  const rand = rng(b.id * 131 + 17), join = c.lineJoin, cap = c.lineCap;
  c.lineJoin = "round"; c.lineCap = "round";
  poly([iso(x + 0.05, y + 0.05), iso(x + s - 0.05, y + 0.05), iso(x + s - 0.05, y + s - 0.05), iso(x + 0.05, y + s - 0.05)],
    "rgba(60, 120, 30, .35)", null);
  const n = 2 + Math.round(s * 1.2);
  for (let i = 0; i < n; i++) {
    // Up one of the front faces (east or south), wobbling along it.
    const east = i % 2 === 0, q = (i + 0.5 + (rand() - 0.5) * 0.6) / n, top = h * (0.55 + rand() * 0.45);
    const fx = east ? x + s - 0.1 : x + 0.1 + q * (s - 0.2), fy = east ? y + 0.1 + q * (s - 0.2) : y + s - 0.1;
    const pts = [];
    for (let k = 0; k <= 6; k++) {
      const p = k / 6, wob = Math.sin(p * 7 + i * 1.7) * 0.14;
      pts.push(iso(east ? fx : fx + wob, east ? fy + wob : fy, top * p));
    }
    c.strokeStyle = "#2f6a1e"; c.lineWidth = Math.max(1.2, U * 0.1);
    c.beginPath(); pts.forEach(([px, py], k) => (k ? c.lineTo(px, py) : c.moveTo(px, py))); c.stroke();
    c.strokeStyle = "#5aa83a"; c.lineWidth = Math.max(0.7, U * 0.045);
    c.beginPath(); pts.forEach(([px, py], k) => (k ? c.lineTo(px, py) : c.moveTo(px, py))); c.stroke();
    for (let k = 1; k < pts.length; k++) {                                            // leaves
      const [px, py] = pts[k], d = k % 2 ? 1 : -1;
      c.fillStyle = k % 3 ? "#6cc040" : "#4f9a2e";
      c.beginPath(); c.ellipse(px + d * U * 0.11, py, U * 0.12, U * 0.065, d * 0.6, 0, Math.PI * 2); c.fill();
    }
    if (i % 2 === 1) {                                                                 // a flower at the tip
      const [px, py] = pts[pts.length - 1];
      for (let k = 0; k < 5; k++) { const a = (k / 5) * Math.PI * 2; circle(px + Math.cos(a) * U * 0.07, py + Math.sin(a) * U * 0.05, U * 0.055, "#f0a0d0"); }
      circle(px, py, U * 0.045, "#ffe060");
    }
  }
  c.lineJoin = join; c.lineCap = cap;
}

// Where a multi-mode inferno tower's three bowls stand (their beams start there).
function infernoBowls(b) {
  const cx = b.x + b.size / 2, cy = b.y + b.size / 2;
  // One at the back, two in front (as the map is drawn, x - y runs right and x + y down).
  return [0, 1, 2].map((i) => { const a = (i * 2 * Math.PI) / 3 + (5 * Math.PI) / 4; return [cx + Math.cos(a) * 0.42, cy + Math.sin(a) * 0.42]; });
}
// A flame standing on (sx, sy), h tall and 2w wide, flickering with animFrame.
// `hot`: a beam is on, so it burns whiter.
function flame(sx, sy, h, w, seed, hot = false) {
  const k = 1 + 0.1 * Math.sin(animFrame * 1.9 + seed * 2.3), lean = Math.sin(animFrame * 1.3 + seed) * w * 0.25;
  const layers = hot ? [[1, "rgba(255, 90, 30, .9)"], [0.68, "#ffb03a"], [0.4, "#fff6c8"]]
                     : [[1, "rgba(230, 70, 30, .85)"], [0.62, "#ff9a2a"], [0.32, "#ffe080"]];
  for (const [q, col] of layers) {
    const hh = h * q * k, ww = w * (0.45 + 0.55 * q);
    c.beginPath(); c.moveTo(sx - ww, sy);
    c.quadraticCurveTo(sx - ww * 1.1, sy - hh * 0.55, sx + lean, sy - hh);
    c.quadraticCurveTo(sx + ww * 1.1, sy - hh * 0.55, sx + ww, sy);
    c.closePath(); c.fillStyle = col; c.fill();
  }
}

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
  if (!art) genericBuilding(b);
  else art(b, ctx || {});
  if (ctx && ctx.tangled) tangleVines(b);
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

// `color` overrides the usual green-to-red (the base's own units use one color).
function hpBar(sx, sy, w, frac, color = null) {
  const h = Math.max(3, U * 0.13);
  c.fillStyle = "#1a1a1a"; c.fillRect(sx - w / 2 - 1, sy - 1, w + 2, h + 2);
  c.fillStyle = color || (frac > 0.5 ? "#5ee05a" : frac > 0.25 ? "#f3d23a" : "#ff5a3d");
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
// How big each figure is, in units of u: [height, width]. Others are about 0.78 x 0.7.
const TROOP_SIZE = { giant: [1.15, 0.9], balloon: [1.0, 0.6], wizard: [1.0, 0.6], healer: [0.9, 1.0],
  dragon: [1.24, 1.5], minion: [0.8, 0.9], hog_rider: [1.02, 0.95], barbarian_king: [1.36, 1.3],
  pekka: [1.3, 1.25], valkyrie: [0.98, 0.9], golem: [1.32, 1.4], golemite: [0.8, 0.8], archer_queen: [1.32, 1.3],
  baby_dragon: [1.0, 1.15], witch: [1.02, 0.8], skeleton: [0.66, 0.55], spell_skeleton: [0.66, 0.55],
  trap_skeleton: [0.66, 0.55], lava_hound: [1.2, 1.5], lava_pup: [0.6, 0.6], minion_prince: [1.16, 1.3],
  henchman: [1.0, 1.1], miner: [0.95, 0.85], bowler: [1.36, 1.1], bat: [0.5, 0.72],
  grand_warden: [1.36, 1.1], electro_dragon: [1.3, 1.6], ice_golem: [1.3, 1.3], sneaky_goblin: [0.7, 0.66],
  super_wall_breaker: [0.9, 0.86], super_archer: [0.86, 0.8],
  wall_wrecker: [1.0, 1.45], battle_blimp: [1.56, 1.5], stone_slammer: [1.6, 1.6], yeti: [1.36, 1.3], yetimite: [0.52, 0.56],
  headhunter: [0.92, 0.8],
  dragon_rider: [1.36, 1.6], apprentice_warden: [1.0, 0.8], royal_champion: [1.36, 1.2], siege_barracks: [1.3, 1.4],
  log_launcher: [1.1, 1.45], electro_titan: [1.52, 1.0], druid: [1.14, 0.8], bear: [1.12, 1.7], flame_flinger: [1.36, 1.3],
  mighty_yak: [0.82, 1.15], unicorn: [1.06, 0.9], electro_owl: [0.86, 1.1], lassi: [0.58, 0.8],
  root_rider: [1.34, 1.2], furnace: [1.3, 0.9], firemite: [0.5, 0.45], battle_drill: [0.96, 1.36], dragon_duke: [1.22, 1.7],
  frosty: [0.84, 0.62], diggy: [0.48, 0.8], poison_lizard: [0.72, 0.75], phoenix: [0.9, 1.3], phoenix_egg: [0.38, 0.3],
  thrower: [1.04, 0.9], ruin_witch: [1.18, 0.75], ruin_knight: [1.12, 0.85], troop_launcher: [1.46, 1.3], totem: [1.2, 0.7],
  spirit_fox: [0.52, 0.8], angry_jelly: [0.62, 0.55], meteor_golem: [1.4, 1.45], meteormite: [0.6, 0.6], sky_wagon: [1.5, 1.45],
  sneezy: [0.66, 0.7], booger: [0.42, 0.5], longshot: [1.3, 1.25], smasher: [1.5, 1.4], logger: [1.4, 1.25],
  greedy_raven: [0.86, 0.75] };
const LARGE_TROOPS = new Set(["giant", "dragon", "barbarian_king", "pekka", "golem", "archer_queen", "lava_hound",
  "minion_prince", "bowler", "grand_warden", "electro_dragon", "ice_golem", "wall_wrecker", "battle_blimp", "stone_slammer",
  "yeti", "dragon_rider", "royal_champion", "siege_barracks", "log_launcher", "electro_titan", "bear", "flame_flinger",
  "root_rider", "furnace", "dragon_duke", "battle_drill", "troop_launcher", "ruin_witch", "meteor_golem", "sky_wagon",
  "longshot", "smasher", "logger"]);
const MEDIUM_TROOPS = new Set(["balloon", "hog_rider", "healer", "valkyrie", "golemite", "baby_dragon", "witch", "henchman",
  "miner", "super_wall_breaker", "super_archer", "headhunter", "apprentice_warden", "druid", "mighty_yak", "unicorn",
  "electro_owl", "frosty", "poison_lizard", "phoenix", "thrower", "ruin_knight", "totem", "meteormite", "sneezy"]);
const isLargeTroop = (name, info) => LARGE_TROOPS.has(name) || (!TROOP_ART[name] && !!info && (info.housing >= 5 || !!info.hero));
function troopShadow(x, y, name, info, flying) {
  const [gx, gy] = iso(x, y, 0), u = U * 1.8;
  const r = (isLargeTroop(name, info) ? 0.42 : MEDIUM_TROOPS.has(name) ? 0.34 : 0.24) * (flying ? 0.8 : 1);
  c.fillStyle = flying ? "rgba(0,0,0,.2)" : "rgba(0,0,0,.25)";
  c.beginPath(); c.ellipse(gx, gy, r * u, r * u * 0.5, 0, 0, Math.PI * 2); c.fill();
}
// (px, py): screen position of the figure's feet. hp < 1 adds a health bar
// (in `bar` color when given).
function troopFigure(px, py, name, info, hp = 1, bar = null) {
  const u = U * 1.8, art = TROOP_ART[name];
  const headY = art ? art(px, py, u) : genericTroop(px, py, u, name, isLargeTroop(name, info));
  if (hp < 1) hpBar(px, headY - 0.12 * u, (isLargeTroop(name, info) ? 0.7 : 0.5) * u, hp, bar);
  return headY;
}
// t is a replay frame row: [id, type, x, y, hp, ...].
function drawTroop(t, name, ox = 0, oy = 0, info = null, flying = !!(info && info.flying), bar = null) {
  troopShadow(t[2] + ox, t[3] + oy, name, info, flying);
  const [gx, gy] = iso(t[2] + ox, t[3] + oy, flying ? FLY_Z : 0);
  return troopFigure(gx, gy, name, info, t[4], bar);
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
  healer(px, py, u) {
    for (const d of [-1, 1])   // wings, behind the robe
      poly([[px + d * 0.06 * u, py - 0.44 * u], [px + d * 0.44 * u, py - 0.74 * u], [px + d * 0.48 * u, py - 0.46 * u],
            [px + d * 0.3 * u, py - 0.28 * u], [px + d * 0.1 * u, py - 0.24 * u]], "#ffffff");
    poly([[px - 0.18 * u, py - 0.04 * u], [px + 0.18 * u, py - 0.04 * u], [px + 0.09 * u, py - 0.46 * u],
          [px - 0.09 * u, py - 0.46 * u]], "#fff0b8");
    c.fillStyle = "#f2b632"; c.fillRect(px - 0.115 * u, py - 0.31 * u, 0.23 * u, 0.05 * u);
    circle(px, py - 0.55 * u, 0.12 * u, "#f2c28c", OUTLINE);
    c.fillStyle = "#ffd84a"; c.beginPath(); c.arc(px, py - 0.58 * u, 0.13 * u, Math.PI, 0); c.fill();
    c.strokeStyle = "#ffe98a"; c.lineWidth = Math.max(1, 0.045 * u);
    c.beginPath(); c.ellipse(px, py - 0.79 * u, 0.13 * u, 0.045 * u, 0, 0, Math.PI * 2); c.stroke();
    return py - 0.86 * u;
  },
  dragon(px, py, u) {
    for (const d of [-1, 1])   // wings
      poly([[px + d * 0.1 * u, py - 0.6 * u], [px + d * 0.72 * u, py - 0.98 * u], [px + d * 0.6 * u, py - 0.62 * u],
            [px + d * 0.7 * u, py - 0.4 * u], [px + d * 0.4 * u, py - 0.46 * u], [px + d * 0.2 * u, py - 0.3 * u]], "#1f6e4d");
    poly([[px - 0.14 * u, py - 0.3 * u], [px + 0.32 * u, py - 0.02 * u], [px + 0.12 * u, py - 0.34 * u]], "#2f9e6e");
    circle(px, py - 0.48 * u, 0.27 * u, "#34ad78", OUTLINE);
    circle(px, py - 0.4 * u, 0.16 * u, "#f3dc7a");
    for (const d of [-1, 1])   // horns
      poly([[px + d * 0.14 * u, py - 0.98 * u], [px + d * 0.22 * u, py - 1.2 * u], [px + d * 0.04 * u, py - 1.02 * u]], "#efe6cf");
    circle(px, py - 0.86 * u, 0.19 * u, "#34ad78", OUTLINE);
    circle(px, py - 0.79 * u, 0.11 * u, "#2a8d62");
    circle(px - 0.08 * u, py - 0.92 * u, 0.035 * u, "#ffe14d"); circle(px + 0.08 * u, py - 0.92 * u, 0.035 * u, "#ffe14d");
    circle(px, py - 0.75 * u, 0.045 * u, (animFrame & 2) ? "#ffd65a" : "#ff8a1e");
    return py - 1.2 * u;
  },
  minion(px, py, u) {
    for (const d of [-1, 1])   // bat wings
      poly([[px + d * 0.08 * u, py - 0.42 * u], [px + d * 0.42 * u, py - 0.66 * u], [px + d * 0.36 * u, py - 0.45 * u],
            [px + d * 0.43 * u, py - 0.3 * u], [px + d * 0.2 * u, py - 0.3 * u]], "#1d6f74");
    circle(px, py - 0.33 * u, 0.14 * u, "#2fb8b0", OUTLINE);
    for (const d of [-1, 1])
      poly([[px + d * 0.1 * u, py - 0.6 * u], [px + d * 0.18 * u, py - 0.77 * u], [px + d * 0.03 * u, py - 0.64 * u]], "#184d52");
    circle(px, py - 0.54 * u, 0.13 * u, "#3fcac0", OUTLINE);
    circle(px - 0.055 * u, py - 0.56 * u, 0.04 * u, "#fff7a8"); circle(px + 0.055 * u, py - 0.56 * u, 0.04 * u, "#fff7a8");
    circle(px - 0.055 * u, py - 0.56 * u, 0.015 * u, "#111"); circle(px + 0.055 * u, py - 0.56 * u, 0.015 * u, "#111");
    return py - 0.78 * u;
  },
  hog_rider(px, py, u) {
    c.fillStyle = "#3a2618";   // the hog: legs, body, head with a snout and a tusk
    c.fillRect(px - 0.22 * u, py - 0.13 * u, 0.07 * u, 0.13 * u); c.fillRect(px + 0.1 * u, py - 0.13 * u, 0.07 * u, 0.13 * u);
    c.beginPath(); c.ellipse(px - 0.02 * u, py - 0.24 * u, 0.3 * u, 0.16 * u, 0, 0, Math.PI * 2);
    c.fillStyle = "#8a5a3c"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    poly([[px + 0.2 * u, py - 0.36 * u], [px + 0.24 * u, py - 0.48 * u], [px + 0.3 * u, py - 0.36 * u]], "#6e4630");
    circle(px + 0.28 * u, py - 0.26 * u, 0.12 * u, "#9c6a48", OUTLINE);
    circle(px + 0.38 * u, py - 0.23 * u, 0.06 * u, "#e8a6a0", OUTLINE);
    poly([[px + 0.33 * u, py - 0.18 * u], [px + 0.4 * u, py - 0.3 * u], [px + 0.37 * u, py - 0.17 * u]], "#fff8e6");
    circle(px - 0.05 * u, py - 0.5 * u, 0.13 * u, "#7a4a2a", OUTLINE);          // the rider
    c.fillStyle = "#d43b2e"; c.fillRect(px - 0.16 * u, py - 0.46 * u, 0.22 * u, 0.05 * u);
    c.strokeStyle = "#6b4a2a"; c.lineWidth = 0.045 * u;
    c.beginPath(); c.moveTo(px + 0.04 * u, py - 0.48 * u); c.lineTo(px + 0.22 * u, py - 0.86 * u); c.stroke();
    poly([[px + 0.12 * u, py - 0.84 * u], [px + 0.3 * u, py - 0.8 * u], [px + 0.33 * u, py - 0.93 * u], [px + 0.15 * u, py - 0.97 * u]], "#c9ccd2");
    circle(px - 0.05 * u, py - 0.71 * u, 0.11 * u, "#8d5a34", OUTLINE);
    poly([[px - 0.11 * u, py - 0.79 * u], [px - 0.05 * u, py - 0.97 * u], [px + 0.02 * u, py - 0.79 * u]], "#1d1d22");
    return py - 1.0 * u;
  },
  barbarian_king(px, py, u) {
    poly([[px - 0.3 * u, py - 0.68 * u], [px + 0.3 * u, py - 0.68 * u], [px + 0.38 * u, py - 0.06 * u],
          [px - 0.38 * u, py - 0.06 * u]], "#7a3fd0");                             // cape
    c.strokeStyle = "#dfe6ee"; c.lineWidth = 0.1 * u; c.lineCap = "round";          // the sword
    c.beginPath(); c.moveTo(px + 0.38 * u, py - 0.56 * u); c.lineTo(px + 0.6 * u, py - 1.1 * u); c.stroke();
    c.strokeStyle = "#f6c632"; c.lineWidth = 0.06 * u;
    c.beginPath(); c.moveTo(px + 0.28 * u, py - 0.62 * u); c.lineTo(px + 0.5 * u, py - 0.54 * u); c.stroke();
    c.lineCap = "butt";
    circle(px - 0.33 * u, py - 0.5 * u, 0.13 * u, "#f0b884", OUTLINE);
    circle(px + 0.35 * u, py - 0.52 * u, 0.13 * u, "#f0b884", OUTLINE);
    circle(px, py - 0.48 * u, 0.31 * u, "#a96a36", OUTLINE);
    c.fillStyle = "#3a2a1a"; c.fillRect(px - 0.27 * u, py - 0.37 * u, 0.54 * u, 0.07 * u);
    circle(px, py - 0.335 * u, 0.055 * u, "#f6c632");
    circle(px, py - 0.92 * u, 0.2 * u, "#f2c28c", OUTLINE);
    c.fillStyle = "#f7d23a"; c.beginPath(); c.arc(px, py - 0.9 * u, 0.2 * u, 0.08 * Math.PI, 0.92 * Math.PI); c.fill();
    circle(px - 0.07 * u, py - 0.95 * u, 0.025 * u, "#111"); circle(px + 0.07 * u, py - 0.95 * u, 0.025 * u, "#111");
    poly([[px - 0.2 * u, py - 1.04 * u], [px - 0.23 * u, py - 1.27 * u], [px - 0.1 * u, py - 1.15 * u], [px, py - 1.31 * u],
          [px + 0.1 * u, py - 1.15 * u], [px + 0.23 * u, py - 1.27 * u], [px + 0.2 * u, py - 1.04 * u]], "#f6c632");
    circle(px, py - 1.11 * u, 0.035 * u, "#d43b2e");
    return py - 1.34 * u;
  },
  // ---- town hall 8 and 9
  pekka(px, py, u) {
    c.fillStyle = "#232a42";                                                        // legs
    c.fillRect(px - 0.2 * u, py - 0.24 * u, 0.13 * u, 0.24 * u); c.fillRect(px + 0.07 * u, py - 0.24 * u, 0.13 * u, 0.24 * u);
    c.strokeStyle = "#cfd6e6"; c.lineWidth = 0.11 * u; c.lineCap = "round";           // the blade
    c.beginPath(); c.moveTo(px + 0.42 * u, py - 0.48 * u); c.lineTo(px + 0.72 * u, py - 1.18 * u); c.stroke();
    c.strokeStyle = "#6a6f7c"; c.lineWidth = 0.05 * u;
    c.beginPath(); c.moveTo(px + 0.3 * u, py - 0.6 * u); c.lineTo(px + 0.56 * u, py - 0.48 * u); c.stroke();
    c.lineCap = "butt";
    poly([[px - 0.3 * u, py - 0.2 * u], [px + 0.3 * u, py - 0.2 * u], [px + 0.37 * u, py - 0.74 * u], [px - 0.37 * u, py - 0.74 * u]], "#3d4a7c");
    poly([[px - 0.1 * u, py - 0.3 * u], [px + 0.1 * u, py - 0.3 * u], [px + 0.14 * u, py - 0.64 * u], [px - 0.14 * u, py - 0.64 * u]], "#556399");
    circle(px - 0.38 * u, py - 0.7 * u, 0.14 * u, "#5a6aa6", OUTLINE);               // shoulder plates
    circle(px + 0.38 * u, py - 0.7 * u, 0.14 * u, "#5a6aa6", OUTLINE);
    for (const d of [-1, 1])                                                           // horns
      poly([[px + d * 0.14 * u, py - 1.0 * u], [px + d * 0.36 * u, py - 1.22 * u], [px + d * 0.2 * u, py - 0.9 * u]], "#cfc6b0");
    circle(px, py - 0.92 * u, 0.22 * u, "#2f3a66", OUTLINE);                          // helmet
    c.fillStyle = "#11152a"; c.fillRect(px - 0.13 * u, py - 0.95 * u, 0.26 * u, 0.06 * u);
    circle(px + 0.04 * u, py - 0.92 * u, 0.045 * u, (animFrame & 2) ? "#b8fbff" : "#5fe8ff");   // the eye
    return py - 1.25 * u;
  },
  valkyrie(px, py, u) {
    c.strokeStyle = "#6b4a2a"; c.lineWidth = 0.05 * u; c.lineCap = "round";          // the axe handle
    c.beginPath(); c.moveTo(px - 0.32 * u, py - 0.2 * u); c.lineTo(px + 0.34 * u, py - 0.86 * u); c.stroke(); c.lineCap = "butt";
    for (const d of [-1, 1]) {                                                        // its two blades
      const bx = px + 0.3 * u + d * 0.11 * u, by = py - 0.82 * u + d * 0.11 * u;
      c.beginPath(); c.ellipse(bx, by, 0.15 * u, 0.08 * u, Math.PI / 4, 0, Math.PI * 2);
      c.fillStyle = "#c9ccd2"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    }
    poly([[px - 0.2 * u, py - 0.06 * u], [px + 0.2 * u, py - 0.06 * u], [px + 0.13 * u, py - 0.45 * u], [px - 0.13 * u, py - 0.45 * u]], "#b84a2a");
    c.fillStyle = "#e9dfc8"; c.fillRect(px - 0.14 * u, py - 0.38 * u, 0.28 * u, 0.05 * u);   // a belt
    circle(px, py - 0.56 * u, 0.13 * u, "#f2c28c", OUTLINE);
    c.fillStyle = "#ff8a2a"; c.beginPath(); c.arc(px, py - 0.6 * u, 0.15 * u, Math.PI * 0.95, Math.PI * 0.05); c.fill();
    for (const d of [-1, 1]) circle(px + d * 0.17 * u, py - 0.44 * u, 0.06 * u, "#ff8a2a");   // braids
    return py - 0.8 * u;
  },
  golem(px, py, u) { return rockGiant(px, py, u, 1); },
  golemite(px, py, u) { return rockGiant(px, py, u, 0.58); },
  archer_queen(px, py, u) {
    poly([[px - 0.28 * u, py - 0.72 * u], [px + 0.28 * u, py - 0.72 * u], [px + 0.36 * u, py - 0.06 * u],
          [px - 0.36 * u, py - 0.06 * u]], "#1f6e6a");                                // cape
    poly([[px - 0.2 * u, py - 0.06 * u], [px + 0.2 * u, py - 0.06 * u], [px + 0.15 * u, py - 0.62 * u],
          [px - 0.15 * u, py - 0.62 * u]], "#8a5ad0");                                // dress
    c.fillStyle = "#f6c632"; c.fillRect(px - 0.16 * u, py - 0.42 * u, 0.32 * u, 0.05 * u);
    // The crossbow, held across in front.
    c.strokeStyle = "#5a3a1e"; c.lineWidth = 0.07 * u;
    c.beginPath(); c.moveTo(px - 0.1 * u, py - 0.52 * u); c.lineTo(px + 0.52 * u, py - 0.6 * u); c.stroke();
    c.strokeStyle = "#c9ccd2"; c.lineWidth = 0.05 * u;
    c.beginPath(); c.moveTo(px + 0.38 * u, py - 0.86 * u); c.quadraticCurveTo(px + 0.6 * u, py - 0.6 * u, px + 0.38 * u, py - 0.34 * u); c.stroke();
    circle(px + 0.05 * u, py - 0.52 * u, 0.07 * u, "#f2c28c", OUTLINE);               // her hand
    c.fillStyle = "#4b2a6a";                                                          // long hair
    c.beginPath(); c.ellipse(px, py - 0.78 * u, 0.19 * u, 0.26 * u, 0, 0, Math.PI * 2); c.fill();
    circle(px, py - 0.84 * u, 0.15 * u, "#f2c28c", OUTLINE);
    c.fillStyle = "#4b2a6a"; c.beginPath(); c.arc(px, py - 0.88 * u, 0.16 * u, Math.PI * 1.05, -0.05 * Math.PI); c.fill();
    circle(px - 0.05 * u, py - 0.84 * u, 0.022 * u, "#111"); circle(px + 0.05 * u, py - 0.84 * u, 0.022 * u, "#111");
    poly([[px - 0.13 * u, py - 0.98 * u], [px - 0.1 * u, py - 1.14 * u], [px - 0.04 * u, py - 1.04 * u], [px, py - 1.18 * u],
          [px + 0.04 * u, py - 1.04 * u], [px + 0.1 * u, py - 1.14 * u], [px + 0.13 * u, py - 0.98 * u]], "#dfe6ee");   // tiara
    circle(px, py - 1.06 * u, 0.03 * u, "#3ad4ff");
    return py - 1.2 * u;
  },
  baby_dragon(px, py, u) {
    for (const d of [-1, 1])   // small wings
      poly([[px + d * 0.08 * u, py - 0.5 * u], [px + d * 0.5 * u, py - 0.78 * u], [px + d * 0.44 * u, py - 0.5 * u],
            [px + d * 0.3 * u, py - 0.36 * u], [px + d * 0.14 * u, py - 0.3 * u]], "#3f9a4a");
    poly([[px - 0.1 * u, py - 0.22 * u], [px + 0.26 * u, py - 0.04 * u], [px + 0.1 * u, py - 0.26 * u]], "#6fc85a");   // tail
    circle(px, py - 0.36 * u, 0.2 * u, "#7fd36a", OUTLINE);
    circle(px, py - 0.3 * u, 0.12 * u, "#fff0b0");
    circle(px, py - 0.7 * u, 0.2 * u, "#8ee27a", OUTLINE);                            // a big head
    for (const d of [-1, 1]) poly([[px + d * 0.1 * u, py - 0.86 * u], [px + d * 0.14 * u, py - 0.98 * u], [px + d * 0.03 * u, py - 0.88 * u]], "#fff0b0");
    circle(px - 0.07 * u, py - 0.74 * u, 0.045 * u, "#fff"); circle(px + 0.07 * u, py - 0.74 * u, 0.045 * u, "#fff");
    circle(px - 0.065 * u, py - 0.735 * u, 0.022 * u, "#111"); circle(px + 0.075 * u, py - 0.735 * u, 0.022 * u, "#111");
    circle(px, py - 0.62 * u, 0.03 * u, (animFrame & 2) ? "#ffd65a" : "#ff8a1e");
    return py - 0.98 * u;
  },
  witch(px, py, u) {
    c.strokeStyle = "#5a3a1e"; c.lineWidth = 0.05 * u;                                // the staff
    c.beginPath(); c.moveTo(px + 0.26 * u, py - 0.02 * u); c.lineTo(px + 0.3 * u, py - 0.88 * u); c.stroke();
    circle(px + 0.3 * u, py - 0.92 * u, 0.08 * u, "#eee8d6", OUTLINE);               // a skull on top
    circle(px + 0.3 * u, py - 0.92 * u, 0.13 * u, (animFrame & 2) ? "rgba(140, 255, 160, .35)" : "rgba(140, 255, 160, .2)");
    poly([[px - 0.22 * u, py - 0.04 * u], [px + 0.2 * u, py - 0.04 * u], [px + 0.1 * u, py - 0.6 * u],
          [px - 0.12 * u, py - 0.6 * u]], "#5a2f8a");                                 // robe
    poly([[px - 0.17 * u, py - 0.52 * u], [px + 0.15 * u, py - 0.52 * u], [px + 0.02 * u, py - 0.98 * u]], "#3f1f66");   // hood
    circle(px - 0.01 * u, py - 0.62 * u, 0.1 * u, "#d8d2e8", OUTLINE);               // pale face
    circle(px - 0.045 * u, py - 0.63 * u, 0.022 * u, "#7dff9a"); circle(px + 0.03 * u, py - 0.63 * u, 0.022 * u, "#7dff9a");
    return py - 0.98 * u;
  },
  skeleton(px, py, u) { return boneMan(px, py, u, null); },
  spell_skeleton(px, py, u) { return boneMan(px, py, u, "rgba(190, 140, 255, .35)"); },
  trap_skeleton(px, py, u) { return boneMan(px, py, u, null, "#c23b2e"); },
  lava_hound(px, py, u) {
    for (const d of [-1, 1])                                                          // stubby wings
      poly([[px + d * 0.3 * u, py - 0.66 * u], [px + d * 0.74 * u, py - 0.9 * u], [px + d * 0.62 * u, py - 0.56 * u],
            [px + d * 0.36 * u, py - 0.46 * u]], "#5a2a1e");
    poly([[px - 0.2 * u, py - 0.3 * u], [px - 0.1 * u, py - 0.02 * u], [px + 0.02 * u, py - 0.3 * u]], "#ff9a3a");   // a flame tail
    circle(px, py - 0.56 * u, 0.44 * u, "#5a2a1e", OUTLINE);                          // the body
    c.strokeStyle = (animFrame & 2) ? "#ffb04a" : "#ff7a2a"; c.lineWidth = 0.045 * u;  // lava showing through
    c.beginPath();
    c.moveTo(px - 0.3 * u, py - 0.5 * u); c.lineTo(px - 0.12 * u, py - 0.6 * u); c.lineTo(px - 0.04 * u, py - 0.42 * u);
    c.moveTo(px + 0.1 * u, py - 0.78 * u); c.lineTo(px + 0.22 * u, py - 0.6 * u); c.lineTo(px + 0.34 * u, py - 0.66 * u);
    c.moveTo(px - 0.18 * u, py - 0.82 * u); c.lineTo(px - 0.02 * u, py - 0.86 * u); c.stroke();
    for (const d of [-1, 1])                                                          // horns
      poly([[px + d * 0.18 * u, py - 0.9 * u], [px + d * 0.34 * u, py - 1.16 * u], [px + d * 0.3 * u, py - 0.86 * u]], "#2a1a14");
    circle(px - 0.13 * u, py - 0.62 * u, 0.06 * u, "#ffd24a"); circle(px + 0.13 * u, py - 0.62 * u, 0.06 * u, "#ffd24a");
    c.fillStyle = "#2a1210"; c.fillRect(px - 0.14 * u, py - 0.46 * u, 0.28 * u, 0.05 * u);
    return py - 1.14 * u;
  },
  lava_pup(px, py, u) {
    circle(px, py - 0.26 * u, 0.2 * u, "#ff9a3a", OUTLINE);
    circle(px, py - 0.3 * u, 0.12 * u, (animFrame & 2) ? "#ffe07a" : "#ffc04a");
    circle(px - 0.06 * u, py - 0.3 * u, 0.03 * u, "#2a1210"); circle(px + 0.06 * u, py - 0.3 * u, 0.03 * u, "#2a1210");
    for (const d of [-1, 1]) poly([[px + d * 0.08 * u, py - 0.42 * u], [px + d * 0.14 * u, py - 0.56 * u], [px + d * 0.02 * u, py - 0.44 * u]], "#5a2a1e");
    return py - 0.56 * u;
  },
  minion_prince(px, py, u) {
    for (const d of [-1, 1])                                                          // bat wings
      poly([[px + d * 0.1 * u, py - 0.56 * u], [px + d * 0.62 * u, py - 0.94 * u], [px + d * 0.52 * u, py - 0.6 * u],
            [px + d * 0.62 * u, py - 0.4 * u], [px + d * 0.28 * u, py - 0.4 * u]], "#1c3f7a");
    poly([[px - 0.2 * u, py - 0.66 * u], [px + 0.2 * u, py - 0.66 * u], [px + 0.3 * u, py - 0.12 * u], [px - 0.3 * u, py - 0.12 * u]], "#6a2a9a");   // cape
    circle(px, py - 0.42 * u, 0.18 * u, "#3a7ad0", OUTLINE);
    for (const d of [-1, 1])
      poly([[px + d * 0.12 * u, py - 0.8 * u], [px + d * 0.24 * u, py - 1.0 * u], [px + d * 0.04 * u, py - 0.84 * u]], "#14305e");
    circle(px, py - 0.72 * u, 0.17 * u, "#4a8ae0", OUTLINE);
    circle(px - 0.065 * u, py - 0.74 * u, 0.045 * u, "#fff7a8"); circle(px + 0.065 * u, py - 0.74 * u, 0.045 * u, "#fff7a8");
    poly([[px - 0.13 * u, py - 0.86 * u], [px - 0.13 * u, py - 1.02 * u], [px - 0.06 * u, py - 0.93 * u], [px, py - 1.06 * u],
          [px + 0.06 * u, py - 0.93 * u], [px + 0.13 * u, py - 1.02 * u], [px + 0.13 * u, py - 0.86 * u]], "#f6c632");   // crown
    return py - 1.1 * u;
  },
  henchman(px, py, u) {
    for (const d of [-1, 1])
      poly([[px + d * 0.1 * u, py - 0.5 * u], [px + d * 0.5 * u, py - 0.78 * u], [px + d * 0.44 * u, py - 0.5 * u],
            [px + d * 0.5 * u, py - 0.34 * u], [px + d * 0.24 * u, py - 0.34 * u]], "#34506a");
    circle(px, py - 0.38 * u, 0.2 * u, "#6b8aa8", OUTLINE);
    c.beginPath(); c.ellipse(px - 0.2 * u, py - 0.36 * u, 0.1 * u, 0.15 * u, 0, 0, Math.PI * 2);   // a round shield
    c.fillStyle = "#8a8f9a"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    circle(px, py - 0.68 * u, 0.15 * u, "#7d9cba", OUTLINE);
    c.fillStyle = "#4a5260"; c.beginPath(); c.arc(px, py - 0.7 * u, 0.16 * u, Math.PI, 0); c.fill();   // helmet
    circle(px - 0.05 * u, py - 0.68 * u, 0.03 * u, "#fff7a8"); circle(px + 0.05 * u, py - 0.68 * u, 0.03 * u, "#fff7a8");
    return py - 0.88 * u;
  },
  // ---- town hall 10
  miner(px, py, u) {
    c.fillStyle = "#4a3a2a";                                                          // boots
    c.fillRect(px - 0.15 * u, py - 0.1 * u, 0.12 * u, 0.1 * u); c.fillRect(px + 0.03 * u, py - 0.1 * u, 0.12 * u, 0.1 * u);
    poly([[px - 0.2 * u, py - 0.08 * u], [px + 0.2 * u, py - 0.08 * u], [px + 0.15 * u, py - 0.5 * u],
          [px - 0.15 * u, py - 0.5 * u]], "#8a5a30");                                 // a long work coat
    c.fillStyle = "#5a3a1e"; c.fillRect(px - 0.17 * u, py - 0.3 * u, 0.34 * u, 0.05 * u);   // belt
    // The pick over his shoulder: a handle and a curved iron head.
    c.strokeStyle = "#6b4a2a"; c.lineWidth = 0.05 * u; c.lineCap = "round";
    c.beginPath(); c.moveTo(px + 0.12 * u, py - 0.3 * u); c.lineTo(px + 0.3 * u, py - 0.78 * u); c.stroke();
    c.strokeStyle = "#9aa0aa"; c.lineWidth = 0.06 * u;
    c.beginPath(); c.moveTo(px + 0.08 * u, py - 0.84 * u); c.quadraticCurveTo(px + 0.3 * u, py - 0.86 * u, px + 0.46 * u, py - 0.66 * u); c.stroke();
    c.lineCap = "butt";
    circle(px, py - 0.6 * u, 0.13 * u, "#e8b88a", OUTLINE);                         // face
    c.fillStyle = "#6a4a2a"; c.beginPath(); c.arc(px, py - 0.55 * u, 0.1 * u, 0.15 * Math.PI, 0.85 * Math.PI); c.fill();   // beard
    c.fillStyle = "#f2c232"; c.beginPath(); c.arc(px, py - 0.65 * u, 0.15 * u, Math.PI, 0); c.fill();                       // hard hat
    c.fillRect(px - 0.19 * u, py - 0.66 * u, 0.38 * u, 0.04 * u);
    circle(px, py - 0.72 * u, 0.045 * u, (animFrame & 2) ? "#fffbe0" : "#fff2a0", OUTLINE);                                // its lamp
    return py - 0.84 * u;
  },
  bowler(px, py, u) {
    c.fillStyle = "#3a4466";                                                          // legs
    c.fillRect(px - 0.22 * u, py - 0.22 * u, 0.14 * u, 0.22 * u); c.fillRect(px + 0.08 * u, py - 0.22 * u, 0.14 * u, 0.22 * u);
    circle(px, py - 0.5 * u, 0.32 * u, "#6a7fc0", OUTLINE);                          // a broad body
    c.fillStyle = "#8a5a30"; c.fillRect(px - 0.28 * u, py - 0.38 * u, 0.56 * u, 0.12 * u);   // a hide kilt
    for (const d of [-1, 1]) {                                                         // arms up, holding the boulder
      c.strokeStyle = "#5a6da8"; c.lineWidth = 0.12 * u; c.lineCap = "round";
      c.beginPath(); c.moveTo(px + d * 0.26 * u, py - 0.66 * u); c.lineTo(px + d * 0.24 * u, py - 1.0 * u); c.stroke();
      c.lineCap = "butt";
    }
    circle(px, py - 0.86 * u, 0.15 * u, "#7d92d2", OUTLINE);                         // head
    circle(px - 0.05 * u, py - 0.88 * u, 0.03 * u, "#fff"); circle(px + 0.05 * u, py - 0.88 * u, 0.03 * u, "#fff");
    circle(px - 0.05 * u, py - 0.88 * u, 0.015 * u, "#111"); circle(px + 0.05 * u, py - 0.88 * u, 0.015 * u, "#111");
    boulderShape(px, py - 1.12 * u, 0.22 * u);
    return py - 1.36 * u;
  },
  bat(px, py, u) {
    u *= 0.8;                                                                          // a small one
    const flap = (animFrame & 2) ? 0.06 : -0.04;
    for (const d of [-1, 1])
      poly([[px + d * 0.06 * u, py - 0.32 * u], [px + d * 0.42 * u, py - (0.48 + flap) * u], [px + d * 0.36 * u, py - 0.32 * u],
            [px + d * 0.28 * u, py - 0.24 * u], [px + d * 0.18 * u, py - 0.27 * u], [px + d * 0.1 * u, py - 0.2 * u]], "#3a2458");
    circle(px, py - 0.3 * u, 0.11 * u, "#6a4a9a", OUTLINE);
    for (const d of [-1, 1]) poly([[px + d * 0.03 * u, py - 0.38 * u], [px + d * 0.09 * u, py - 0.5 * u], [px + d * 0.1 * u, py - 0.36 * u]], "#4a2f70");
    circle(px - 0.04 * u, py - 0.32 * u, 0.022 * u, "#ff6a5a"); circle(px + 0.04 * u, py - 0.32 * u, 0.022 * u, "#ff6a5a");
    return py - 0.54 * u;
  },
  // ---- town hall 11
  // An old mage in a white and gold robe, a long beard, a staff with a glowing book on it.
  grand_warden(px, py, u) {
    c.strokeStyle = "#8a6a2a"; c.lineWidth = 0.06 * u; c.lineCap = "round";            // the staff
    c.beginPath(); c.moveTo(px + 0.34 * u, py - 0.02 * u); c.lineTo(px + 0.4 * u, py - 1.12 * u); c.stroke(); c.lineCap = "butt";
    poly([[px - 0.3 * u, py - 0.04 * u], [px + 0.28 * u, py - 0.04 * u], [px + 0.17 * u, py - 0.78 * u],
          [px - 0.19 * u, py - 0.78 * u]], "#efe6cc");                                  // the robe
    poly([[px - 0.06 * u, py - 0.04 * u], [px + 0.06 * u, py - 0.04 * u], [px + 0.05 * u, py - 0.7 * u],
          [px - 0.05 * u, py - 0.7 * u]], "#3a6ab0");                                   // a blue stripe down the front
    c.fillStyle = "#d8a830"; c.fillRect(px - 0.2 * u, py - 0.46 * u, 0.4 * u, 0.06 * u); // a gold sash
    for (const d of [-1, 1]) circle(px + d * 0.22 * u, py - 0.68 * u, 0.1 * u, "#e6dcc0", OUTLINE);   // shoulders
    circle(px + 0.36 * u, py - 0.6 * u, 0.07 * u, "#f2c28c", OUTLINE);                 // the hand on the staff
    circle(px, py - 0.9 * u, 0.15 * u, "#f2c28c", OUTLINE);                            // face
    c.fillStyle = "#f4f4f0";                                                            // the long beard
    c.beginPath(); c.moveTo(px - 0.13 * u, py - 0.88 * u); c.quadraticCurveTo(px, py - 0.4 * u, px + 0.13 * u, py - 0.88 * u);
    c.closePath(); c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "#f4f4f0"; c.beginPath(); c.arc(px, py - 0.95 * u, 0.15 * u, Math.PI * 1.05, -0.05 * Math.PI); c.fill();   // white hair
    circle(px - 0.05 * u, py - 0.92 * u, 0.022 * u, "#223"); circle(px + 0.05 * u, py - 0.92 * u, 0.022 * u, "#223");
    // The book on the staff: open pages and a golden glow.
    const bx = px + 0.4 * u, by = py - 1.2 * u;
    circle(bx, by, 0.2 * u, (animFrame & 2) ? "rgba(255, 230, 120, .45)" : "rgba(255, 220, 100, .32)");
    poly([[bx - 0.17 * u, by - 0.06 * u], [bx, by + 0.02 * u], [bx, by + 0.12 * u], [bx - 0.17 * u, by + 0.04 * u]], "#fff8e0");
    poly([[bx + 0.17 * u, by - 0.06 * u], [bx, by + 0.02 * u], [bx, by + 0.12 * u], [bx + 0.17 * u, by + 0.04 * u]], "#f4ead0");
    c.strokeStyle = "#8a5a20"; c.lineWidth = Math.max(1, 0.03 * u);
    c.beginPath(); c.moveTo(bx - 0.17 * u, by + 0.05 * u); c.lineTo(bx, by + 0.13 * u); c.lineTo(bx + 0.17 * u, by + 0.05 * u); c.stroke();
    return py - 1.36 * u;
  },
  // A blue dragon crackling with lightning.
  electro_dragon(px, py, u) {
    for (const d of [-1, 1])   // wings
      poly([[px + d * 0.12 * u, py - 0.62 * u], [px + d * 0.78 * u, py - 1.04 * u], [px + d * 0.64 * u, py - 0.64 * u],
            [px + d * 0.76 * u, py - 0.4 * u], [px + d * 0.42 * u, py - 0.46 * u], [px + d * 0.2 * u, py - 0.3 * u]], "#1d3f8a");
    poly([[px - 0.14 * u, py - 0.3 * u], [px + 0.34 * u, py - 0.02 * u], [px + 0.12 * u, py - 0.34 * u]], "#2f5ec0");   // tail
    circle(px, py - 0.5 * u, 0.28 * u, "#3f7fe0", OUTLINE);
    circle(px, py - 0.42 * u, 0.16 * u, "#cfe6ff");
    for (const d of [-1, 1])   // horns
      poly([[px + d * 0.13 * u, py - 1.0 * u], [px + d * 0.26 * u, py - 1.24 * u], [px + d * 0.04 * u, py - 1.04 * u]], "#f0f4ff");
    circle(px, py - 0.88 * u, 0.2 * u, "#4a8af0", OUTLINE);
    circle(px, py - 0.8 * u, 0.11 * u, "#2a60c0");
    circle(px - 0.08 * u, py - 0.94 * u, 0.036 * u, "#fffbd0"); circle(px + 0.08 * u, py - 0.94 * u, 0.036 * u, "#fffbd0");
    // Sparks running over it.
    const on = animFrame & 2;
    const join = c.lineJoin;
    c.strokeStyle = on ? "#fff7a0" : "#bfe8ff"; c.lineWidth = Math.max(1, 0.035 * u); c.lineJoin = "round";
    c.beginPath();
    c.moveTo(px - 0.22 * u, py - 0.66 * u); c.lineTo(px - 0.08 * u, py - 0.56 * u); c.lineTo(px - 0.16 * u, py - 0.48 * u); c.lineTo(px - 0.02 * u, py - 0.38 * u);
    c.moveTo(px + 0.5 * u, py - 0.86 * u); c.lineTo(px + 0.42 * u, py - 0.72 * u); c.lineTo(px + 0.52 * u, py - 0.66 * u);
    c.moveTo(px - 0.5 * u, py - 0.86 * u); c.lineTo(px - 0.42 * u, py - 0.72 * u); c.lineTo(px - 0.52 * u, py - 0.66 * u);
    c.stroke(); c.lineJoin = join;
    return py - 1.24 * u;
  },
  // A block of ice with legs and arms of ice, crystals on its back.
  ice_golem(px, py, u) {
    const ice = ["#dff6ff", "#8fd0ec", "#5aa8d0"];
    for (const d of [-1, 1]) {
      poly([[px + d * 0.14 * u, py], [px + d * 0.34 * u, py], [px + d * 0.3 * u, py - 0.24 * u], [px + d * 0.12 * u, py - 0.24 * u]], ice[2]);   // legs
      poly([[px + d * 0.36 * u, py - 0.74 * u], [px + d * 0.62 * u, py - 0.6 * u], [px + d * 0.56 * u, py - 0.26 * u],
            [px + d * 0.38 * u, py - 0.3 * u]], ice[1]);                                                                // arms
    }
    poly([[px - 0.42 * u, py - 0.2 * u], [px + 0.42 * u, py - 0.2 * u], [px + 0.48 * u, py - 0.86 * u], [px - 0.48 * u, py - 0.86 * u]], ice[1]);
    poly([[px - 0.42 * u, py - 0.2 * u], [px - 0.06 * u, py - 0.2 * u], [px - 0.12 * u, py - 0.86 * u], [px - 0.48 * u, py - 0.86 * u]], ice[0]);
    for (const [dx, h] of [[-0.3, 0.3], [-0.05, 0.42], [0.22, 0.32]])                    // crystals on its back
      poly([[px + (dx - 0.1) * u, py - 0.84 * u], [px + dx * u, py - (0.84 + h) * u], [px + (dx + 0.1) * u, py - 0.84 * u]], ice[0]);
    circle(px - 0.14 * u, py - 0.6 * u, 0.06 * u, "#1d4a7a"); circle(px + 0.14 * u, py - 0.6 * u, 0.06 * u, "#1d4a7a");   // eyes
    c.fillStyle = "#1d4a7a"; c.fillRect(px - 0.12 * u, py - 0.44 * u, 0.24 * u, 0.04 * u);
    return py - 1.26 * u;
  },
  // A goblin in a dark hood with a mask and a little dagger.
  sneaky_goblin(px, py, u) {
    circle(px - 0.14 * u, py - 0.3 * u, 0.12 * u, "#6a5a3a", OUTLINE);                // loot sack
    circle(px, py - 0.25 * u, 0.13 * u, "#2a2a32", OUTLINE);                           // dark clothes
    c.strokeStyle = "#cfd3da"; c.lineWidth = Math.max(1, 0.04 * u);
    c.beginPath(); c.moveTo(px + 0.12 * u, py - 0.22 * u); c.lineTo(px + 0.3 * u, py - 0.38 * u); c.stroke();
    poly([[px - 0.12 * u, py - 0.5 * u], [px - 0.32 * u, py - 0.6 * u], [px - 0.1 * u, py - 0.42 * u]], "#4fa83a");   // ears
    poly([[px + 0.12 * u, py - 0.5 * u], [px + 0.32 * u, py - 0.6 * u], [px + 0.1 * u, py - 0.42 * u]], "#4fa83a");
    circle(px, py - 0.46 * u, 0.13 * u, "#5fbe48", OUTLINE);
    c.fillStyle = "#1d1d24"; c.beginPath(); c.arc(px, py - 0.5 * u, 0.15 * u, Math.PI * 1.02, -0.02 * Math.PI); c.fill();   // hood
    c.fillRect(px - 0.13 * u, py - 0.5 * u, 0.26 * u, 0.06 * u);                       // the mask band
    circle(px - 0.05 * u, py - 0.47 * u, 0.025 * u, "#ffe86a"); circle(px + 0.05 * u, py - 0.47 * u, 0.025 * u, "#ffe86a");
    return py - 0.66 * u;
  },
  // A bigger, armored wall breaker rolling a huge barrel bomb.
  super_wall_breaker(px, py, u) {
    circle(px - 0.08 * u, py - 0.26 * u, 0.12 * u, "#cfcfd6", OUTLINE);
    c.fillStyle = "#5a6070"; c.fillRect(px - 0.2 * u, py - 0.36 * u, 0.24 * u, 0.12 * u);   // armor
    circle(px - 0.08 * u, py - 0.5 * u, 0.15 * u, "#f4f4f4", OUTLINE);
    c.fillStyle = "#5a6070"; c.beginPath(); c.arc(px - 0.08 * u, py - 0.53 * u, 0.16 * u, Math.PI, 0); c.fill();   // helmet
    circle(px - 0.13 * u, py - 0.5 * u, 0.03 * u, "#111"); circle(px - 0.03 * u, py - 0.5 * u, 0.03 * u, "#111");
    // The barrel bomb, banded.
    c.beginPath(); c.ellipse(px + 0.22 * u, py - 0.28 * u, 0.24 * u, 0.26 * u, 0, 0, Math.PI * 2);
    c.fillStyle = "#3a2a1e"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    c.strokeStyle = "#9aa0aa"; c.lineWidth = Math.max(1, 0.04 * u);
    for (const k of [-0.12, 0.12]) { c.beginPath(); c.ellipse(px + 0.22 * u, py - (0.28 + k) * u, 0.23 * u, 0.06 * u, 0, 0, Math.PI); c.stroke(); }
    c.strokeStyle = "#c8a060"; c.lineWidth = 0.03 * u;
    c.beginPath(); c.moveTo(px + 0.26 * u, py - 0.53 * u); c.lineTo(px + 0.34 * u, py - 0.66 * u); c.stroke();
    circle(px + 0.35 * u, py - 0.68 * u, 0.06 * u, (animFrame & 2) ? "#ffe14d" : "#ff8a1e");
    return py - 0.78 * u;
  },
  // An archer with a hood and a long golden bow.
  super_archer(px, py, u) {
    poly([[px - 0.17 * u, py - 0.04 * u], [px + 0.17 * u, py - 0.04 * u], [px + 0.12 * u, py - 0.46 * u],
          [px - 0.12 * u, py - 0.46 * u]], "#2a6a8a");                                  // a long coat
    c.fillStyle = "#c8a040"; c.fillRect(px - 0.13 * u, py - 0.3 * u, 0.26 * u, 0.04 * u);
    c.fillStyle = "#1f4a66"; c.beginPath(); c.arc(px - 0.02 * u, py - 0.58 * u, 0.17 * u, 0, Math.PI * 2); c.fill();   // hood
    circle(px + 0.02 * u, py - 0.56 * u, 0.11 * u, "#f2c28c");
    c.fillStyle = "#3aa0c8"; c.fillRect(px - 0.06 * u, py - 0.6 * u, 0.16 * u, 0.04 * u);   // a mask over the eyes
    c.strokeStyle = "#e0b040"; c.lineWidth = 0.06 * u;
    c.beginPath(); c.arc(px + 0.16 * u, py - 0.4 * u, 0.3 * u, -Math.PI / 2.2, Math.PI / 2.2); c.stroke();
    c.strokeStyle = "#e9dfc8"; c.lineWidth = Math.max(0.6, 0.015 * u);
    c.beginPath(); c.moveTo(px + 0.2 * u, py - 0.69 * u); c.lineTo(px + 0.2 * u, py - 0.11 * u); c.stroke();
    return py - 0.78 * u;
  },
  // ---- town hall 12
  // A wall wrecker: a plank cart on four wheels pushing a spiked iron roller.
  wall_wrecker(px, py, u) {
    const turn = (animFrame * 0.6) % (Math.PI * 2);
    for (const [dx, dy] of [[-0.42, -0.02], [0.16, 0.04]]) {                         // the back wheels
      circle(px + dx * u, py + dy * u - 0.14 * u, 0.15 * u, "#4a3018", OUTLINE);
    }
    poly([[px - 0.6 * u, py - 0.2 * u], [px + 0.3 * u, py - 0.2 * u], [px + 0.36 * u, py - 0.62 * u],
          [px - 0.52 * u, py - 0.62 * u]], "#9c6232");                                // the cart
    c.strokeStyle = "#6b4220"; c.lineWidth = Math.max(0.8, 0.03 * u);
    c.beginPath(); for (const k of [0.32, 0.47]) { c.moveTo(px - 0.56 * u, py - k * u); c.lineTo(px + 0.33 * u, py - k * u); } c.stroke();
    c.fillStyle = "#5a5e68"; c.fillRect(px - 0.58 * u, py - 0.66 * u, 0.94 * u, 0.06 * u);   // an iron band
    // A little pennant and a gear on its side.
    c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, 0.03 * u);
    c.beginPath(); c.moveTo(px - 0.44 * u, py - 0.62 * u); c.lineTo(px - 0.44 * u, py - 0.98 * u); c.stroke();
    poly([[px - 0.44 * u, py - 0.98 * u], [px - 0.2 * u, py - 0.92 * u], [px - 0.44 * u, py - 0.85 * u]], "#d8503a");
    for (const [dx, dy] of [[-0.3, 0.06], [0.26, 0.1]]) {                            // the front wheels
      const wx = px + dx * u, wy = py + dy * u - 0.14 * u;
      circle(wx, wy, 0.16 * u, "#6b4220", OUTLINE);
      c.strokeStyle = "#3a2410"; c.lineWidth = Math.max(0.8, 0.03 * u);
      c.beginPath(); c.moveTo(wx + Math.cos(turn) * 0.13 * u, wy + Math.sin(turn) * 0.13 * u);
      c.lineTo(wx - Math.cos(turn) * 0.13 * u, wy - Math.sin(turn) * 0.13 * u); c.stroke();
    }
    // The roller: an iron drum with spikes, at the front.
    const rx = px + 0.5 * u, ry = py - 0.34 * u;
    c.fillStyle = "#3a3d44";
    for (let i = 0; i < 6; i++) {
      const a = turn + (i / 6) * Math.PI * 2;
      c.beginPath(); c.moveTo(rx + Math.cos(a) * 0.36 * u, ry + Math.sin(a) * 0.36 * u);
      c.lineTo(rx + Math.cos(a + 0.35) * 0.24 * u, ry + Math.sin(a + 0.35) * 0.24 * u);
      c.lineTo(rx + Math.cos(a - 0.35) * 0.24 * u, ry + Math.sin(a - 0.35) * 0.24 * u); c.closePath(); c.fill();
    }
    circle(rx, ry, 0.26 * u, "#6a6e78", OUTLINE);
    circle(rx - 0.06 * u, ry - 0.06 * u, 0.1 * u, "#9aa0aa");
    return py - 1.0 * u;
  },
  // A battle blimp: a striped gas bag with a fin, a plank gondola under it with bombs.
  battle_blimp(px, py, u) {
    const by = py - 1.0 * u;
    c.strokeStyle = "#5a3a1e"; c.lineWidth = Math.max(0.8, 0.025 * u);              // the ropes
    c.beginPath(); for (const d of [-0.28, 0.28]) { c.moveTo(px + d * u, by + 0.2 * u); c.lineTo(px + d * 0.8 * u, py - 0.42 * u); } c.stroke();
    poly([[px - 0.36 * u, py - 0.44 * u], [px + 0.36 * u, py - 0.44 * u], [px + 0.28 * u, py - 0.2 * u],
          [px - 0.28 * u, py - 0.2 * u]], "#9c6232");                                 // the gondola
    for (const d of [-0.16, 0, 0.16]) circle(px + d * u, py - 0.14 * u, 0.07 * u, "#1d1d22");   // bombs
    poly([[px - 0.78 * u, by - 0.06 * u], [px - 1.0 * u, by - 0.32 * u], [px - 0.94 * u, by + 0.06 * u],
          [px - 1.0 * u, by + 0.3 * u], [px - 0.72 * u, by + 0.08 * u]], "#8a2a1e");       // the fin
    c.beginPath(); c.ellipse(px, by, 0.8 * u, 0.34 * u, 0, 0, Math.PI * 2);
    c.fillStyle = "#d8503a"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    c.save(); c.beginPath(); c.ellipse(px, by, 0.8 * u, 0.34 * u, 0, 0, Math.PI * 2); c.clip();
    c.fillStyle = "#f2e4c4";
    for (const d of [-0.48, 0.0, 0.48]) c.fillRect(px + (d - 0.1) * u, by - 0.4 * u, 0.2 * u, 0.8 * u);   // stripes
    c.fillStyle = "rgba(255, 255, 255, .25)"; c.fillRect(px - 0.8 * u, by - 0.3 * u, 1.6 * u, 0.1 * u);
    c.restore();
    // A spinning propeller at the back.
    const ph = (animFrame & 1) ? 0.3 : -0.3;
    c.strokeStyle = "#cfc6b0"; c.lineWidth = Math.max(1, 0.05 * u);
    c.beginPath(); c.moveTo(px + 0.84 * u, by - (0.18 + ph * 0.2) * u); c.lineTo(px + 0.84 * u, by + (0.18 + ph * 0.2) * u); c.stroke();
    return by - 0.36 * u;
  },
  // A stone slammer: two balloons holding up a timber frame with a big boulder slung under it.
  stone_slammer(px, py, u) {
    const top = py - 1.26 * u;
    for (const d of [-1, 1]) {
      c.strokeStyle = "#5a3a1e"; c.lineWidth = Math.max(0.8, 0.025 * u);
      c.beginPath(); c.moveTo(px + d * 0.36 * u, top + 0.3 * u); c.lineTo(px + d * 0.3 * u, py - 0.62 * u); c.stroke();
      sphere2(px + d * 0.36 * u, top, 0.32 * u, d < 0 ? "#9a9aa8" : "#8a8a98", "#4a4a58");
    }
    poly([[px - 0.5 * u, py - 0.7 * u], [px + 0.5 * u, py - 0.7 * u], [px + 0.42 * u, py - 0.56 * u],
          [px - 0.42 * u, py - 0.56 * u]], "#7a4a22");                                // the frame
    c.strokeStyle = "#3a2410"; c.lineWidth = Math.max(1, 0.03 * u);
    c.beginPath(); c.moveTo(px - 0.2 * u, py - 0.56 * u); c.lineTo(px - 0.1 * u, py - 0.42 * u);
    c.moveTo(px + 0.2 * u, py - 0.56 * u); c.lineTo(px + 0.1 * u, py - 0.42 * u); c.stroke();   // chains
    boulderShape(px, py - 0.26 * u, 0.26 * u);
    return top - 0.34 * u;
  },
  // A yeti: a big white furry brute with a blue face, a bundle of yetimites on his back.
  yeti(px, py, u) {
    for (const d of [-1, 1]) circle(px + d * 0.16 * u, py - 0.12 * u, 0.13 * u, "#dfe8f0", OUTLINE);   // feet
    for (const d of [-0.22, 0, 0.22]) circle(px + d * u, py - 0.98 * u, 0.12 * u, "#9fd8f0", OUTLINE);   // the bundle
    circle(px, py - 0.56 * u, 0.4 * u, "#f2f6fa", OUTLINE);                            // body
    for (const d of [-1, 1]) {                                                          // long arms
      c.beginPath(); c.ellipse(px + d * 0.42 * u, py - 0.42 * u, 0.13 * u, 0.28 * u, d * 0.2, 0, Math.PI * 2);
      c.fillStyle = "#e8eff6"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    }
    c.fillStyle = "#cfdbe6"; c.beginPath(); c.ellipse(px, py - 0.5 * u, 0.24 * u, 0.2 * u, 0, 0, Math.PI * 2); c.fill();   // belly fur
    circle(px, py - 0.9 * u, 0.22 * u, "#f2f6fa", OUTLINE);                            // head
    c.fillStyle = "#6a9ac8"; c.beginPath(); c.ellipse(px, py - 0.86 * u, 0.15 * u, 0.12 * u, 0, 0, Math.PI * 2); c.fill();   // the face
    circle(px - 0.06 * u, py - 0.9 * u, 0.03 * u, "#1d2a3a"); circle(px + 0.06 * u, py - 0.9 * u, 0.03 * u, "#1d2a3a");
    c.fillStyle = "#1d2a3a"; c.fillRect(px - 0.06 * u, py - 0.82 * u, 0.12 * u, 0.03 * u);
    return py - 1.12 * u;
  },
  // A yetimite: a small round ball of blue-white fur with big eyes.
  yetimite(px, py, u) {
    const hop = (animFrame & 2) ? 0.03 * u : 0;
    circle(px, py - 0.2 * u - hop, 0.16 * u, "#cdeefc", OUTLINE);
    for (const d of [-1, 1]) poly([[px + d * 0.06 * u, py - 0.32 * u - hop], [px + d * 0.16 * u, py - 0.44 * u - hop], [px + d * 0.14 * u, py - 0.28 * u - hop]], "#9fd8f0");
    circle(px - 0.05 * u, py - 0.23 * u - hop, 0.04 * u, "#fff"); circle(px + 0.05 * u, py - 0.23 * u - hop, 0.04 * u, "#fff");
    circle(px - 0.05 * u, py - 0.23 * u - hop, 0.02 * u, "#1d2a3a"); circle(px + 0.05 * u, py - 0.23 * u - hop, 0.02 * u, "#1d2a3a");
    return py - 0.46 * u;
  },
  // A headhunter: a slim figure in a purple coat and a white mask, a green-tipped knife in each hand.
  headhunter(px, py, u) {
    poly([[px - 0.16 * u, py - 0.02 * u], [px + 0.16 * u, py - 0.02 * u], [px + 0.13 * u, py - 0.5 * u],
          [px - 0.13 * u, py - 0.5 * u]], "#5a2a7a");                                 // the coat
    c.fillStyle = "#2a1a3a"; c.fillRect(px - 0.13 * u, py - 0.3 * u, 0.26 * u, 0.05 * u);   // a belt
    for (const d of [-1, 1]) {                                                          // the knives
      c.strokeStyle = "#d8dce6"; c.lineWidth = Math.max(1, 0.035 * u);
      c.beginPath(); c.moveTo(px + d * 0.2 * u, py - 0.36 * u); c.lineTo(px + d * 0.36 * u, py - 0.58 * u); c.stroke();
      circle(px + d * 0.37 * u, py - 0.6 * u, 0.03 * u, "#7ae04a");
      circle(px + d * 0.19 * u, py - 0.36 * u, 0.05 * u, "#e0b890", OUTLINE);
    }
    c.fillStyle = "#3a1a50"; c.beginPath(); c.arc(px, py - 0.64 * u, 0.17 * u, Math.PI * 0.95, Math.PI * 0.05); c.fill();   // hood
    c.beginPath(); c.moveTo(px - 0.12 * u, py - 0.66 * u); c.quadraticCurveTo(px, py - 0.82 * u, px + 0.12 * u, py - 0.66 * u);
    c.lineTo(px + 0.08 * u, py - 0.5 * u); c.lineTo(px - 0.08 * u, py - 0.5 * u); c.closePath();
    c.fillStyle = "#efe8dc"; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();   // the mask
    circle(px - 0.045 * u, py - 0.62 * u, 0.025 * u, "#9a3ad0"); circle(px + 0.045 * u, py - 0.62 * u, 0.025 * u, "#9a3ad0");
    poly([[px - 0.04 * u, py - 0.78 * u], [px, py - 0.9 * u], [px + 0.04 * u, py - 0.78 * u]], "#9a3ad0");   // a crest
    return py - 0.9 * u;
  },
  // ---- town hall 13
  // A dragon rider: a lean dark-red dragon in bone-white armor plates, wings
  // spread, a small rider in a horned helmet with a lance on its back.
  dragon_rider(px, py, u) {
    const flap = (animFrame & 2) ? 0.06 : 0;
    for (const d of [-1, 1])   // wings, ribbed
      poly([[px + d * 0.14 * u, py - 0.6 * u], [px + d * 0.82 * u, py - (1.02 + flap) * u], [px + d * 0.7 * u, py - 0.7 * u],
            [px + d * 0.8 * u, py - 0.46 * u], [px + d * 0.46 * u, py - 0.5 * u], [px + d * 0.22 * u, py - 0.32 * u]], "#5a1a22");
    c.strokeStyle = "#d8ccb0"; c.lineWidth = Math.max(0.8, 0.03 * u);
    c.beginPath(); for (const d of [-1, 1]) { c.moveTo(px + d * 0.16 * u, py - 0.58 * u); c.lineTo(px + d * 0.8 * u, py - (1.0 + flap) * u);
      c.moveTo(px + d * 0.3 * u, py - 0.56 * u); c.lineTo(px + d * 0.72 * u, py - 0.7 * u); } c.stroke();
    poly([[px - 0.1 * u, py - 0.28 * u], [px + 0.42 * u, py - 0.04 * u], [px + 0.5 * u, py - 0.12 * u], [px + 0.14 * u, py - 0.36 * u]], "#7a2430");   // tail
    circle(px, py - 0.46 * u, 0.29 * u, "#8a2a34", OUTLINE);                          // body
    for (const k of [0.34, 0.5, 0.64]) { c.fillStyle = "#e6dcc4"; c.fillRect(px - 0.17 * u, py - k * u, 0.34 * u, 0.06 * u); }   // belly plates
    // The neck and the head, a bony mask with a jaw.
    circle(px - 0.18 * u, py - 0.78 * u, 0.13 * u, "#8a2a34", OUTLINE);
    poly([[px - 0.42 * u, py - 0.92 * u], [px - 0.16 * u, py - 1.02 * u], [px - 0.06 * u, py - 0.88 * u], [px - 0.2 * u, py - 0.78 * u],
          [px - 0.46 * u, py - 0.8 * u]], "#efe6d2");
    poly([[px - 0.16 * u, py - 1.0 * u], [px - 0.08 * u, py - 1.2 * u], [px - 0.04 * u, py - 0.98 * u]], "#efe6d2");   // a horn
    circle(px - 0.24 * u, py - 0.9 * u, 0.035 * u, "#ff6a2a");                        // its eye
    // The rider: a body in mail, a horned helmet, a lance held forward.
    circle(px + 0.1 * u, py - 0.82 * u, 0.12 * u, "#5a5e68", OUTLINE);
    circle(px + 0.1 * u, py - 1.0 * u, 0.1 * u, "#8a8e98", OUTLINE);
    for (const d of [-1, 1]) poly([[px + (0.1 + d * 0.07) * u, py - 1.06 * u], [px + (0.1 + d * 0.16) * u, py - 1.2 * u], [px + (0.1 + d * 0.03) * u, py - 1.08 * u]], "#efe6d2");
    c.strokeStyle = "#6b4220"; c.lineWidth = Math.max(1, 0.04 * u);
    c.beginPath(); c.moveTo(px + 0.24 * u, py - 0.74 * u); c.lineTo(px - 0.56 * u, py - 1.16 * u); c.stroke();
    poly([[px - 0.56 * u, py - 1.16 * u], [px - 0.66 * u, py - 1.24 * u], [px - 0.5 * u, py - 1.22 * u]], "#d8dce6");
    return py - 1.26 * u;
  },
  // An apprentice warden: a young mage in a teal robe and a hood, a short staff
  // with a glowing green-blue crystal.
  apprentice_warden(px, py, u) {
    c.strokeStyle = "#7a5a2a"; c.lineWidth = 0.05 * u; c.lineCap = "round";
    c.beginPath(); c.moveTo(px + 0.28 * u, py - 0.04 * u); c.lineTo(px + 0.32 * u, py - 0.88 * u); c.stroke(); c.lineCap = "butt";
    poly([[px - 0.22 * u, py - 0.04 * u], [px + 0.22 * u, py - 0.04 * u], [px + 0.13 * u, py - 0.6 * u],
          [px - 0.13 * u, py - 0.6 * u]], "#2f8a7c");                                  // the robe
    c.fillStyle = "#e8d8a8"; c.fillRect(px - 0.14 * u, py - 0.36 * u, 0.28 * u, 0.05 * u);   // a sash
    circle(px + 0.28 * u, py - 0.46 * u, 0.06 * u, "#f2c28c", OUTLINE);               // the hand on the staff
    circle(px, py - 0.72 * u, 0.13 * u, "#f2c28c", OUTLINE);                          // face
    c.fillStyle = "#1f6a5e"; c.beginPath(); c.arc(px, py - 0.76 * u, 0.16 * u, Math.PI * 0.95, Math.PI * 0.05); c.fill();   // the hood
    poly([[px - 0.16 * u, py - 0.76 * u], [px, py - 0.98 * u], [px + 0.16 * u, py - 0.76 * u]], "#1f6a5e");
    circle(px - 0.045 * u, py - 0.71 * u, 0.02 * u, "#223"); circle(px + 0.045 * u, py - 0.71 * u, 0.02 * u, "#223");
    // The crystal on the staff.
    const gx = px + 0.32 * u, gy = py - 0.96 * u;
    circle(gx, gy, 0.14 * u, (animFrame & 2) ? "rgba(110, 240, 210, .45)" : "rgba(90, 220, 200, .32)");
    poly([[gx, gy - 0.12 * u], [gx + 0.07 * u, gy], [gx, gy + 0.08 * u], [gx - 0.07 * u, gy]], "#9ff8e4", "rgba(20, 90, 80, .8)");
    return py - 1.08 * u;
  },
  // The royal champion: a warrior in blue and gold armor with a crested helmet,
  // a spear in one hand and her round seeking shield on the other arm.
  royal_champion(px, py, u) {
    c.strokeStyle = "#6b4a2a"; c.lineWidth = 0.05 * u; c.lineCap = "round";           // the spear
    c.beginPath(); c.moveTo(px + 0.34 * u, py + 0.02 * u); c.lineTo(px + 0.4 * u, py - 1.22 * u); c.stroke(); c.lineCap = "butt";
    poly([[px + 0.4 * u, py - 1.22 * u], [px + 0.34 * u, py - 1.08 * u], [px + 0.4 * u, py - 1.38 * u], [px + 0.46 * u, py - 1.08 * u]], "#dfe4ec");
    for (const d of [-1, 1]) poly([[px + d * 0.05 * u, py], [px + d * 0.17 * u, py], [px + d * 0.15 * u, py - 0.3 * u], [px + d * 0.05 * u, py - 0.3 * u]], "#2a3a6a");   // legs
    poly([[px - 0.24 * u, py - 0.26 * u], [px + 0.24 * u, py - 0.26 * u], [px + 0.2 * u, py - 0.74 * u], [px - 0.2 * u, py - 0.74 * u]], "#3a62c8");   // the armor
    poly([[px - 0.26 * u, py - 0.26 * u], [px + 0.26 * u, py - 0.26 * u], [px + 0.2 * u, py - 0.4 * u], [px - 0.2 * u, py - 0.4 * u]], "#d8b048");   // a gold skirt band
    for (const d of [-1, 1]) circle(px + d * 0.23 * u, py - 0.7 * u, 0.1 * u, "#d8b048", OUTLINE);   // pauldrons
    circle(px + 0.36 * u, py - 0.6 * u, 0.065 * u, "#e8b88c", OUTLINE);               // the hand on the spear
    circle(px, py - 0.88 * u, 0.15 * u, "#e8b88c", OUTLINE);                          // face
    // The helmet with a red crest, and her hair behind.
    c.fillStyle = "#e8c860"; c.beginPath(); c.ellipse(px - 0.04 * u, py - 0.76 * u, 0.1 * u, 0.2 * u, 0.2, 0, Math.PI * 2); c.fill();
    c.fillStyle = "#c9ccd6"; c.beginPath(); c.arc(px, py - 0.92 * u, 0.16 * u, Math.PI, 0); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    poly([[px - 0.04 * u, py - 1.06 * u], [px + 0.04 * u, py - 1.06 * u], [px + 0.02 * u, py - 1.24 * u], [px - 0.2 * u, py - 1.1 * u]], "#d83a3a");
    circle(px - 0.05 * u, py - 0.87 * u, 0.022 * u, "#111"); circle(px + 0.05 * u, py - 0.87 * u, 0.022 * u, "#111");
    shieldDisc(px - 0.28 * u, py - 0.5 * u, 0.24 * u, 0);                            // the shield on her arm
    return py - 1.38 * u;
  },
  // A siege barracks: a timber blockhouse on runners with a red roof, a barred
  // door and a war banner on top; troops come out of it.
  siege_barracks(px, py, u) {
    poly([[px - 0.66 * u, py - 0.02 * u], [px + 0.66 * u, py - 0.02 * u], [px + 0.6 * u, py - 0.12 * u], [px - 0.6 * u, py - 0.12 * u]], "#4a3018");   // the runners
    poly([[px - 0.56 * u, py - 0.1 * u], [px + 0.56 * u, py - 0.1 * u], [px + 0.52 * u, py - 0.66 * u], [px - 0.52 * u, py - 0.66 * u]], "#a8743a");   // walls
    c.strokeStyle = "#6b4220"; c.lineWidth = Math.max(0.8, 0.03 * u);
    c.beginPath(); for (const k of [0.24, 0.38, 0.52]) { c.moveTo(px - 0.54 * u, py - k * u); c.lineTo(px + 0.54 * u, py - k * u); } c.stroke();
    poly([[px - 0.14 * u, py - 0.1 * u], [px + 0.14 * u, py - 0.1 * u], [px + 0.14 * u, py - 0.46 * u], [px - 0.14 * u, py - 0.46 * u]], "#3a2410");   // the door
    c.strokeStyle = "#8a8e98"; c.beginPath(); c.moveTo(px - 0.14 * u, py - 0.3 * u); c.lineTo(px + 0.14 * u, py - 0.3 * u); c.stroke();
    poly([[px - 0.66 * u, py - 0.62 * u], [px + 0.66 * u, py - 0.62 * u], [px + 0.3 * u, py - 0.98 * u], [px - 0.3 * u, py - 0.98 * u]], "#c0402e");   // roof
    c.fillStyle = "#f2d08a"; c.fillRect(px - 0.3 * u, py - 0.99 * u, 0.6 * u, 0.04 * u);
    c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, 0.03 * u);                  // the banner
    c.beginPath(); c.moveTo(px + 0.18 * u, py - 0.98 * u); c.lineTo(px + 0.18 * u, py - 1.34 * u); c.stroke();
    poly([[px + 0.18 * u, py - 1.34 * u], [px + 0.46 * u, py - 1.28 * u], [px + 0.4 * u, py - 1.2 * u], [px + 0.18 * u, py - 1.16 * u]], "#d8443a");
    return py - 1.34 * u;
  },
  // A log launcher: a wheeled timber cart with a slanted chute and logs stacked in it.
  log_launcher(px, py, u) {
    const turn = (animFrame * 0.3) % (Math.PI * 2);
    for (const [dx, dy] of [[-0.42, -0.02], [0.3, 0.04]]) circle(px + dx * u, py + dy * u - 0.14 * u, 0.15 * u, "#4a3018", OUTLINE);   // back wheels
    poly([[px - 0.62 * u, py - 0.2 * u], [px + 0.52 * u, py - 0.2 * u], [px + 0.5 * u, py - 0.46 * u], [px - 0.6 * u, py - 0.46 * u]], "#8a5a2a");   // the bed
    // The chute: two rails rising to the back, with logs lying in it.
    poly([[px - 0.6 * u, py - 0.46 * u], [px + 0.3 * u, py - 0.46 * u], [px - 0.2 * u, py - 1.0 * u], [px - 0.62 * u, py - 1.0 * u]], "#6b4220");
    for (const [ox, oy] of [[-0.42, -0.62], [-0.22, -0.62], [-0.48, -0.84], [-0.3, -0.84]]) logEnd(px + ox * u, py + oy * u, 0.1 * u, 0);
    logEnd(px + 0.22 * u, py - 0.6 * u, 0.13 * u, turn);                             // the next one, at the front
    for (const [dx, dy] of [[-0.3, 0.06], [0.42, 0.1]]) {                             // front wheels
      const wx = px + dx * u, wy = py + dy * u - 0.14 * u;
      circle(wx, wy, 0.16 * u, "#6b4220", OUTLINE);
      c.strokeStyle = "#3a2410"; c.lineWidth = Math.max(0.8, 0.03 * u);
      c.beginPath(); c.moveTo(wx + Math.cos(turn) * 0.13 * u, wy + Math.sin(turn) * 0.13 * u);
      c.lineTo(wx - Math.cos(turn) * 0.13 * u, wy - Math.sin(turn) * 0.13 * u); c.stroke();
    }
    return py - 1.04 * u;
  },
  // ---- town hall 14
  // The electro titan: a towering woman in teal armor with a glowing core, a
  // crown of crackling prongs and a whip of lightning in one hand.
  electro_titan(px, py, u) {
    const on = animFrame & 2;
    for (const d of [-1, 1]) poly([[px + d * 0.06 * u, py], [px + d * 0.2 * u, py], [px + d * 0.18 * u, py - 0.42 * u], [px + d * 0.06 * u, py - 0.42 * u]], "#3c5a66");   // legs
    for (const d of [-1, 1]) poly([[px + d * 0.04 * u, py], [px + d * 0.24 * u, py], [px + d * 0.22 * u, py - 0.08 * u], [px + d * 0.05 * u, py - 0.08 * u]], "#c8d8de");   // boots
    poly([[px - 0.3 * u, py - 0.38 * u], [px + 0.3 * u, py - 0.38 * u], [px + 0.24 * u, py - 1.0 * u], [px - 0.24 * u, py - 1.0 * u]], "#2f8a9a");   // the armor
    poly([[px - 0.34 * u, py - 0.36 * u], [px + 0.34 * u, py - 0.36 * u], [px + 0.26 * u, py - 0.52 * u], [px - 0.26 * u, py - 0.52 * u]], "#c8d8de");   // a silver belt
    for (const d of [-1, 1]) {
      circle(px + d * 0.3 * u, py - 0.96 * u, 0.13 * u, "#c8d8de", OUTLINE);           // pauldrons
      poly([[px + d * 0.3 * u, py - 0.92 * u], [px + d * 0.4 * u, py - 0.92 * u], [px + d * 0.42 * u, py - 0.56 * u], [px + d * 0.32 * u, py - 0.56 * u]], "#3c5a66");   // arms
    }
    circle(px, py - 0.74 * u, 0.12 * u, on ? "#f4ffff" : "#9ff0ff", OUTLINE);           // the core
    circle(px, py - 0.74 * u, 0.2 * u, on ? "rgba(160, 240, 255, .45)" : "rgba(120, 220, 255, .3)");
    for (const d of [-1, 1]) poly([[px + d * 0.1 * u, py - 1.2 * u], [px + d * 0.19 * u, py - 1.12 * u], [px + d * 0.2 * u, py - 0.9 * u], [px + d * 0.12 * u, py - 0.94 * u]], "#1e3a4a");   // long dark hair at the sides
    circle(px, py - 1.13 * u, 0.14 * u, "#d8a880", OUTLINE);                            // face
    c.fillStyle = "#1e3a4a"; c.beginPath(); c.arc(px, py - 1.15 * u, 0.15 * u, Math.PI * 1.05, -0.05 * Math.PI); c.fill();   // and on top
    circle(px - 0.05 * u, py - 1.13 * u, 0.022 * u, "#0a3a4a"); circle(px + 0.05 * u, py - 1.13 * u, 0.022 * u, "#0a3a4a");
    // The crown: three prongs with sparks between them.
    for (const [dx, h] of [[-0.12, 0.2], [0, 0.28], [0.12, 0.2]])
      poly([[px + (dx - 0.04) * u, py - 1.24 * u], [px + (dx + 0.04) * u, py - 1.24 * u], [px + dx * u, py - (1.24 + h) * u]], "#c8d8de");
    c.strokeStyle = on ? "#ffffff" : "#9ff0ff"; c.lineWidth = Math.max(1, 0.03 * u);
    c.beginPath(); c.moveTo(px - 0.12 * u, py - 1.42 * u); c.lineTo(px - 0.05 * u, py - 1.36 * u); c.lineTo(px, py - 1.5 * u);
    c.lineTo(px + 0.06 * u, py - 1.38 * u); c.lineTo(px + 0.12 * u, py - 1.42 * u); c.stroke();
    // The whip: a loop of lightning hanging from her right hand.
    const hx = px + 0.38 * u, hy = py - 0.56 * u;
    circle(hx, hy, 0.07 * u, "#d8a880", OUTLINE);
    c.strokeStyle = "rgba(120, 230, 255, .5)"; c.lineWidth = Math.max(2, 0.09 * u);
    c.beginPath(); c.moveTo(hx, hy); c.bezierCurveTo(hx + 0.4 * u, hy + 0.1 * u, hx + 0.25 * u, hy + 0.5 * u, hx + 0.05 * u, hy + 0.48 * u); c.stroke();
    c.strokeStyle = on ? "#ffffff" : "#c8f6ff"; c.lineWidth = Math.max(1, 0.035 * u);
    c.beginPath(); c.moveTo(hx, hy); c.bezierCurveTo(hx + 0.4 * u, hy + 0.1 * u, hx + 0.25 * u, hy + 0.5 * u, hx + 0.05 * u, hy + 0.48 * u); c.stroke();
    return py - 1.52 * u;
  },
  // A druid: a hooded healer in green and brown with a staff that ends in
  // antlers and a glowing leaf.
  druid(px, py, u) {
    c.strokeStyle = "#6a4a28"; c.lineWidth = 0.05 * u; c.lineCap = "round";            // the staff
    c.beginPath(); c.moveTo(px - 0.32 * u, py - 0.02 * u); c.lineTo(px - 0.36 * u, py - 1.02 * u);
    c.moveTo(px - 0.36 * u, py - 0.94 * u); c.lineTo(px - 0.48 * u, py - 1.12 * u);
    c.moveTo(px - 0.36 * u, py - 0.94 * u); c.lineTo(px - 0.24 * u, py - 1.14 * u);
    c.moveTo(px - 0.43 * u, py - 1.04 * u); c.lineTo(px - 0.52 * u, py - 1.04 * u); c.stroke(); c.lineCap = "butt";
    const gx = px - 0.36 * u, gy = py - 1.08 * u;
    circle(gx, gy, 0.12 * u, (animFrame & 2) ? "rgba(150, 240, 110, .5)" : "rgba(130, 220, 90, .35)");
    c.fillStyle = "#9fe66a"; c.beginPath(); c.ellipse(gx, gy, 0.05 * u, 0.09 * u, 0.4, 0, Math.PI * 2); c.fill();
    poly([[px - 0.26 * u, py - 0.02 * u], [px + 0.26 * u, py - 0.02 * u], [px + 0.15 * u, py - 0.7 * u], [px - 0.15 * u, py - 0.7 * u]], "#4f7a34");   // the robe
    poly([[px - 0.06 * u, py - 0.02 * u], [px + 0.06 * u, py - 0.02 * u], [px + 0.04 * u, py - 0.6 * u], [px - 0.04 * u, py - 0.6 * u]], "#7a5430");   // a brown panel
    c.fillStyle = "#d8b86a"; c.fillRect(px - 0.17 * u, py - 0.42 * u, 0.34 * u, 0.05 * u);   // the belt
    circle(px - 0.33 * u, py - 0.52 * u, 0.065 * u, "#c89a70", OUTLINE);               // the hand on the staff
    circle(px, py - 0.8 * u, 0.14 * u, "#c89a70", OUTLINE);                            // face
    c.fillStyle = "#3e6228"; c.beginPath(); c.arc(px, py - 0.83 * u, 0.17 * u, Math.PI * 0.95, Math.PI * 0.05); c.fill();   // the hood
    poly([[px - 0.17 * u, py - 0.83 * u], [px - 0.02 * u, py - 1.06 * u], [px + 0.17 * u, py - 0.83 * u]], "#3e6228");
    for (const d of [-1, 1]) poly([[px + d * 0.1 * u, py - 0.98 * u], [px + d * 0.2 * u, py - 1.12 * u], [px + d * 0.14 * u, py - 0.96 * u]], "#efe2c4");   // small antlers on the hood
    circle(px - 0.045 * u, py - 0.79 * u, 0.02 * u, "#223"); circle(px + 0.045 * u, py - 0.79 * u, 0.02 * u, "#223");
    return py - 1.14 * u;
  },
  // The bear a druid turns into: a big brown bear on all fours with a green
  // leaf mark on its shoulder.
  bear(px, py, u) {
    u *= 1.3;
    for (const [dx, dy] of [[-0.36, -0.02], [-0.16, 0.02], [0.18, -0.02], [0.38, 0.02]])
      poly([[px + (dx - 0.07) * u, py + dy * u], [px + (dx + 0.07) * u, py + dy * u], [px + (dx + 0.07) * u, py + (dy - 0.3) * u], [px + (dx - 0.07) * u, py + (dy - 0.3) * u]], "#4a2e18");   // legs
    c.fillStyle = "#6e4426"; c.beginPath(); c.ellipse(px - 0.02 * u, py - 0.46 * u, 0.5 * u, 0.28 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "#7e5230"; c.beginPath(); c.ellipse(px - 0.16 * u, py - 0.6 * u, 0.26 * u, 0.16 * u, -0.2, 0, Math.PI * 2); c.fill();   // the hump
    c.fillStyle = "#7ac24a"; c.beginPath(); c.ellipse(px - 0.08 * u, py - 0.56 * u, 0.06 * u, 0.11 * u, 0.6, 0, Math.PI * 2); c.fill();   // the leaf mark
    circle(px + 0.44 * u, py - 0.56 * u, 0.2 * u, "#6e4426", OUTLINE);                 // head
    for (const d of [-1, 1]) circle(px + (0.44 + d * 0.12) * u, py - 0.74 * u, 0.06 * u, "#5a361c", OUTLINE);   // ears
    c.fillStyle = "#c89a6a"; c.beginPath(); c.ellipse(px + 0.56 * u, py - 0.5 * u, 0.1 * u, 0.07 * u, 0, 0, Math.PI * 2); c.fill();   // snout
    circle(px + 0.64 * u, py - 0.52 * u, 0.03 * u, "#1a1008");
    circle(px + 0.42 * u, py - 0.6 * u, 0.025 * u, "#111"); circle(px + 0.5 * u, py - 0.61 * u, 0.025 * u, "#111");
    return py - 0.86 * u;
  },
  // A flame flinger: a wheeled catapult whose basket holds a burning pot.
  flame_flinger(px, py, u) {
    const turn = (animFrame * 0.2) % (Math.PI * 2);
    for (const [dx, dy] of [[-0.42, -0.02], [0.34, 0.04]]) circle(px + dx * u, py + dy * u - 0.14 * u, 0.15 * u, "#4a3018", OUTLINE);   // back wheels
    poly([[px - 0.6 * u, py - 0.2 * u], [px + 0.5 * u, py - 0.2 * u], [px + 0.48 * u, py - 0.42 * u], [px - 0.58 * u, py - 0.42 * u]], "#7a4a24");   // the bed
    c.fillStyle = "#3a3d44"; c.fillRect(px - 0.6 * u, py - 0.34 * u, 1.1 * u, 0.04 * u);   // iron band
    for (const d of [-1, 1]) poly([[px + (d * 0.12 - 0.05) * u, py - 0.42 * u], [px + (d * 0.12 + 0.05) * u, py - 0.42 * u], [px + (d * 0.12 + 0.03) * u, py - 0.82 * u], [px + (d * 0.12 - 0.03) * u, py - 0.82 * u]], "#5a3a1e");   // uprights
    c.lineCap = "round";
    c.strokeStyle = "#5a3a1e"; c.lineWidth = 0.1 * u;                                     // the arm, cocked back
    c.beginPath(); c.moveTo(px + 0.3 * u, py - 0.5 * u); c.lineTo(px - 0.38 * u, py - 0.98 * u); c.stroke(); c.lineCap = "butt";
    circle(px - 0.42 * u, py - 1.0 * u, 0.15 * u, "#3a2a1a", OUTLINE);                  // the basket
    circle(px - 0.42 * u, py - 1.06 * u, 0.1 * u, "#5a4a3a", OUTLINE);                  // the pot in it
    flame(px - 0.42 * u, py - 1.1 * u, 0.32 * u, 0.16 * u, 7, !!(animFrame & 2));
    for (const [dx, dy] of [[-0.3, 0.06], [0.44, 0.1]]) {                               // front wheels
      const wx = px + dx * u, wy = py + dy * u - 0.14 * u;
      circle(wx, wy, 0.16 * u, "#6b4220", OUTLINE);
      c.strokeStyle = "#3a2410"; c.lineWidth = Math.max(0.8, 0.03 * u);
      c.beginPath(); c.moveTo(wx + Math.cos(turn) * 0.13 * u, wy + Math.sin(turn) * 0.13 * u);
      c.lineTo(wx - Math.cos(turn) * 0.13 * u, wy - Math.sin(turn) * 0.13 * u); c.stroke();
    }
    return py - 1.36 * u;
  },
  // ---- pets
  // The mighty yak: a big shaggy brown yak with pale curved horns.
  mighty_yak(px, py, u) {
    for (const [dx, dy] of [[-0.32, -0.02], [-0.14, 0.02], [0.16, -0.02], [0.32, 0.02]])
      poly([[px + (dx - 0.05) * u, py + dy * u], [px + (dx + 0.05) * u, py + dy * u], [px + (dx + 0.05) * u, py + (dy - 0.26) * u], [px + (dx - 0.05) * u, py + (dy - 0.26) * u]], "#2e1e12");
    c.fillStyle = "#5a3c24"; c.beginPath(); c.ellipse(px - 0.04 * u, py - 0.44 * u, 0.44 * u, 0.26 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    // The long fringe of hair hanging under it.
    c.fillStyle = "#4a3020";
    c.beginPath(); c.moveTo(px - 0.46 * u, py - 0.42 * u);
    for (let i = 0; i <= 8; i++) c.lineTo(px + (-0.46 + i * 0.11) * u, py - (i & 1 ? 0.14 : 0.2) * u);
    c.lineTo(px + 0.42 * u, py - 0.42 * u); c.closePath(); c.fill();
    c.fillStyle = "#6a4a2e"; c.beginPath(); c.ellipse(px - 0.12 * u, py - 0.62 * u, 0.24 * u, 0.12 * u, -0.15, 0, Math.PI * 2); c.fill();   // the hump
    circle(px + 0.4 * u, py - 0.46 * u, 0.17 * u, "#4a3020", OUTLINE);                  // head
    c.strokeStyle = "#efe4c8"; c.lineWidth = Math.max(1, 0.06 * u); c.lineCap = "round";  // horns
    c.beginPath(); c.moveTo(px + 0.3 * u, py - 0.56 * u); c.quadraticCurveTo(px + 0.16 * u, py - 0.74 * u, px + 0.3 * u, py - 0.8 * u);
    c.moveTo(px + 0.5 * u, py - 0.56 * u); c.quadraticCurveTo(px + 0.64 * u, py - 0.74 * u, px + 0.5 * u, py - 0.8 * u); c.stroke(); c.lineCap = "butt";
    c.fillStyle = "#8a6a4e"; c.beginPath(); c.ellipse(px + 0.44 * u, py - 0.38 * u, 0.09 * u, 0.06 * u, 0, 0, Math.PI * 2); c.fill();   // muzzle
    circle(px + 0.35 * u, py - 0.5 * u, 0.022 * u, "#111"); circle(px + 0.47 * u, py - 0.5 * u, 0.022 * u, "#111");
    return py - 0.82 * u;
  },
  // The unicorn: a small white horse with a gold horn and a pink and violet mane.
  unicorn(px, py, u) {
    for (const [dx, dy] of [[-0.24, -0.02], [-0.1, 0.02], [0.12, -0.02], [0.24, 0.02]])
      poly([[px + (dx - 0.035) * u, py + dy * u], [px + (dx + 0.035) * u, py + dy * u], [px + (dx + 0.035) * u, py + (dy - 0.28) * u], [px + (dx - 0.035) * u, py + (dy - 0.28) * u]], "#e8e4f0");
    c.fillStyle = "#f6f4fb"; c.beginPath(); c.ellipse(px, py - 0.4 * u, 0.3 * u, 0.15 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    poly([[px - 0.28 * u, py - 0.44 * u], [px - 0.42 * u, py - 0.3 * u], [px - 0.36 * u, py - 0.5 * u]], "#d06ad8");   // tail
    poly([[px + 0.16 * u, py - 0.46 * u], [px + 0.24 * u, py - 0.74 * u], [px + 0.34 * u, py - 0.68 * u], [px + 0.26 * u, py - 0.4 * u]], "#f6f4fb", OUTLINE);   // neck
    c.fillStyle = "#f6f4fb"; c.beginPath(); c.ellipse(px + 0.34 * u, py - 0.74 * u, 0.12 * u, 0.07 * u, 0.4, 0, Math.PI * 2); c.fill(); c.stroke();   // head
    poly([[px + 0.18 * u, py - 0.46 * u], [px + 0.2 * u, py - 0.78 * u], [px + 0.28 * u, py - 0.82 * u], [px + 0.14 * u, py - 0.6 * u]], "#ff8ad0");   // mane
    poly([[px + 0.12 * u, py - 0.5 * u], [px + 0.16 * u, py - 0.7 * u], [px + 0.2 * u, py - 0.66 * u]], "#9a6ae0");
    poly([[px + 0.3 * u, py - 0.8 * u], [px + 0.36 * u, py - 0.8 * u], [px + 0.38 * u, py - 1.04 * u]], "#f6d040", OUTLINE);   // the horn
    circle(px + 0.36 * u, py - 0.76 * u, 0.02 * u, "#223");
    if (animFrame & 2) twinkle(px + 0.4 * u, py - 1.06 * u, 0.06 * u, "rgba(255, 250, 200, .95)");
    return py - 1.06 * u;
  },
  // The electro owl: a slate-blue owl with its wings out, big yellow eyes and
  // sparks on its wing tips.
  electro_owl(px, py, u) {
    const flap = (animFrame & 4) ? 0.08 : 0;
    for (const d of [-1, 1])
      poly([[px + d * 0.1 * u, py - 0.42 * u], [px + d * 0.52 * u, py - (0.62 + flap) * u], [px + d * 0.46 * u, py - 0.42 * u], [px + d * 0.34 * u, py - 0.3 * u]], "#3a5a8a");
    c.fillStyle = "#5a7aaa"; c.beginPath(); c.ellipse(px, py - 0.4 * u, 0.17 * u, 0.22 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "#c8d8ee"; c.beginPath(); c.ellipse(px, py - 0.34 * u, 0.1 * u, 0.13 * u, 0, 0, Math.PI * 2); c.fill();   // belly
    circle(px, py - 0.66 * u, 0.15 * u, "#4a6a9a", OUTLINE);                          // head
    for (const d of [-1, 1]) poly([[px + d * 0.08 * u, py - 0.76 * u], [px + d * 0.15 * u, py - 0.86 * u], [px + d * 0.13 * u, py - 0.72 * u]], "#3a5a8a");   // ear tufts
    for (const d of [-1, 1]) { circle(px + d * 0.06 * u, py - 0.67 * u, 0.05 * u, "#ffe14d"); circle(px + d * 0.06 * u, py - 0.67 * u, 0.022 * u, "#111"); }
    poly([[px - 0.025 * u, py - 0.62 * u], [px + 0.025 * u, py - 0.62 * u], [px, py - 0.57 * u]], "#e8a030");   // beak
    if (animFrame & 2) for (const d of [-1, 1]) twinkle(px + d * 0.52 * u, py - (0.64 + flap) * u, 0.07 * u, "rgba(200, 240, 255, .95)");
    return py - 0.86 * u;
  },
  // L.A.S.S.I: a quick tan dog with floppy brown ears and a red scarf.
  lassi(px, py, u) {
    for (const [dx, dy] of [[-0.2, -0.02], [-0.08, 0.02], [0.1, -0.02], [0.2, 0.02]])
      poly([[px + (dx - 0.03) * u, py + dy * u], [px + (dx + 0.03) * u, py + dy * u], [px + (dx + 0.03) * u, py + (dy - 0.2) * u], [px + (dx - 0.03) * u, py + (dy - 0.2) * u]], "#a87a48");
    c.fillStyle = "#d8a868"; c.beginPath(); c.ellipse(px, py - 0.28 * u, 0.25 * u, 0.12 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.strokeStyle = "#c89858"; c.lineWidth = Math.max(1, 0.05 * u); c.lineCap = "round";   // a wagging tail
    const wag = (animFrame & 2) ? 0.06 : -0.02;
    c.beginPath(); c.moveTo(px - 0.24 * u, py - 0.32 * u); c.lineTo(px - 0.36 * u, py - (0.46 + wag) * u); c.stroke(); c.lineCap = "butt";
    circle(px + 0.24 * u, py - 0.44 * u, 0.12 * u, "#d8a868", OUTLINE);                 // head
    c.fillStyle = "#e8c08a"; c.beginPath(); c.ellipse(px + 0.34 * u, py - 0.41 * u, 0.07 * u, 0.05 * u, 0, 0, Math.PI * 2); c.fill();   // muzzle
    circle(px + 0.4 * u, py - 0.42 * u, 0.025 * u, "#1a1008");
    poly([[px + 0.16 * u, py - 0.52 * u], [px + 0.12 * u, py - 0.34 * u], [px + 0.2 * u, py - 0.4 * u]], "#7a4a24");   // an ear
    circle(px + 0.26 * u, py - 0.47 * u, 0.02 * u, "#111");
    poly([[px + 0.12 * u, py - 0.36 * u], [px + 0.3 * u, py - 0.32 * u], [px + 0.24 * u, py - 0.26 * u], [px + 0.18 * u, py - 0.2 * u], [px + 0.14 * u, py - 0.28 * u]], "#d8443a");   // the scarf
    return py - 0.58 * u;
  },
  // ---- town hall 15
  // A root rider: a hulking walking stump on root legs, leaves sprouting from
  // its back, its rider in a green hood swinging a club of wood.
  root_rider(px, py, u) {
    const step = (animFrame & 2) ? 0.04 : -0.04;
    c.strokeStyle = "#5a3a1c"; c.lineCap = "round";
    for (const [dx, k] of [[-0.36, 1], [-0.12, -1], [0.14, 1], [0.38, -1]]) {             // root legs
      c.lineWidth = 0.09 * u;
      c.beginPath(); c.moveTo(px + dx * u, py - 0.34 * u); c.quadraticCurveTo(px + (dx + 0.08 * k) * u, py - 0.14 * u, px + (dx + step * k) * u, py); c.stroke();
    }
    c.lineCap = "butt";
    c.fillStyle = "#7a5230"; c.beginPath(); c.ellipse(px, py - 0.5 * u, 0.5 * u, 0.26 * u, 0, 0, Math.PI * 2); c.fill();   // the trunk
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.strokeStyle = "#5a3a1c"; c.lineWidth = Math.max(0.8, 0.025 * u);                    // bark lines
    c.beginPath(); for (const k of [-0.3, -0.05, 0.2]) { c.moveTo(px + k * u, py - 0.68 * u); c.lineTo(px + (k + 0.06) * u, py - 0.32 * u); } c.stroke();
    for (const [dx, dy, a] of [[-0.42, -0.72, -0.6], [-0.3, -0.8, -0.2], [0.36, -0.7, 0.5]]) {   // leaves
      c.fillStyle = "#5aa83a"; c.beginPath(); c.ellipse(px + dx * u, py + dy * u, 0.12 * u, 0.06 * u, a, 0, Math.PI * 2); c.fill();
    }
    circle(px + 0.46 * u, py - 0.6 * u, 0.15 * u, "#8a6038", OUTLINE);                  // its head, a knot
    circle(px + 0.5 * u, py - 0.62 * u, 0.03 * u, "#f4e070");
    // The rider.
    poly([[px - 0.12 * u, py - 0.66 * u], [px + 0.14 * u, py - 0.66 * u], [px + 0.1 * u, py - 1.02 * u], [px - 0.08 * u, py - 1.02 * u]], "#3e7a2c");
    circle(px + 0.01 * u, py - 1.1 * u, 0.12 * u, "#e0b088", OUTLINE);
    c.fillStyle = "#2e5a22"; c.beginPath(); c.arc(px + 0.01 * u, py - 1.13 * u, 0.14 * u, Math.PI * 0.95, Math.PI * 0.05); c.fill();
    poly([[px - 0.13 * u, py - 1.13 * u], [px - 0.02 * u, py - 1.34 * u], [px + 0.15 * u, py - 1.13 * u]], "#2e5a22");
    c.strokeStyle = "#6b4220"; c.lineWidth = 0.09 * u; c.lineCap = "round";               // the club
    c.beginPath(); c.moveTo(px + 0.12 * u, py - 0.9 * u); c.lineTo(px + 0.42 * u, py - 1.22 * u); c.stroke(); c.lineCap = "butt";
    circle(px + 0.44 * u, py - 1.24 * u, 0.09 * u, "#7a5230", OUTLINE);
    return py - 1.34 * u;
  },
  // A furnace: an iron stove on short legs, its grate glowing, a chimney
  // puffing sparks (the firemites come out of it).
  furnace(px, py, u) {
    for (const d of [-1, 1]) poly([[px + (d * 0.3 - 0.06) * u, py], [px + (d * 0.3 + 0.06) * u, py], [px + (d * 0.28 + 0.05) * u, py - 0.2 * u], [px + (d * 0.28 - 0.05) * u, py - 0.2 * u]], "#2a2a30");
    poly([[px - 0.44 * u, py - 0.16 * u], [px + 0.44 * u, py - 0.16 * u], [px + 0.4 * u, py - 0.86 * u], [px - 0.4 * u, py - 0.86 * u]], "#4a4c56");
    c.fillStyle = "#6a6c78"; c.fillRect(px - 0.44 * u, py - 0.9 * u, 0.88 * u, 0.08 * u);   // the top rim
    for (const k of [0.3, 0.6]) { c.fillStyle = "#3a3c44"; c.fillRect(px - 0.42 * u, py - k * u, 0.84 * u, 0.035 * u); }   // iron bands
    const hot = (animFrame & 2) ? "#ffd24a" : "#ff8a1e";
    c.fillStyle = "#1a1010"; c.beginPath(); c.arc(px, py - 0.42 * u, 0.2 * u, Math.PI, 0); c.lineTo(px + 0.2 * u, py - 0.26 * u); c.lineTo(px - 0.2 * u, py - 0.26 * u); c.closePath(); c.fill();
    c.fillStyle = hot; c.beginPath(); c.arc(px, py - 0.4 * u, 0.14 * u, Math.PI, 0); c.lineTo(px + 0.14 * u, py - 0.28 * u); c.lineTo(px - 0.14 * u, py - 0.28 * u); c.closePath(); c.fill();
    c.strokeStyle = "#2a2a30"; c.lineWidth = Math.max(0.8, 0.03 * u);                    // the grate
    c.beginPath(); for (const k of [-0.1, 0, 0.1]) { c.moveTo(px + k * u, py - 0.54 * u); c.lineTo(px + k * u, py - 0.28 * u); } c.stroke();
    poly([[px + 0.12 * u, py - 0.88 * u], [px + 0.3 * u, py - 0.88 * u], [px + 0.3 * u, py - 1.22 * u], [px + 0.12 * u, py - 1.22 * u]], "#3a3c44");   // the chimney
    flame(px + 0.21 * u, py - 1.22 * u, 0.26 * u, 0.12 * u, 5, !!(animFrame & 2));
    return py - 1.3 * u;
  },
  // A firemite: a little hopping flame with two eyes.
  firemite(px, py, u) {
    u *= 0.7;
    const hop = (animFrame & 2) ? 0.06 * u : 0;
    flame(px, py - hop, 0.5 * u, 0.22 * u, 3, true);
    circle(px, py - 0.14 * u - hop, 0.13 * u, "#ff7a1e", OUTLINE);
    for (const d of [-1, 1]) circle(px + d * 0.05 * u, py - 0.17 * u - hop, 0.03 * u, "#2a1000");
    return py - 0.5 * u - hop;
  },
  // A battle drill: a steel drill bit on the front of a small engine on tracks,
  // its exhaust smoking.
  battle_drill(px, py, u) {
    poly([[px - 0.5 * u, py - 0.02 * u], [px + 0.36 * u, py - 0.02 * u], [px + 0.4 * u, py - 0.2 * u], [px - 0.54 * u, py - 0.2 * u]], "#3a3530");   // track
    for (let i = 0; i < 5; i++) circle(px + (-0.42 + i * 0.19) * u, py - 0.1 * u, 0.06 * u, "#6a6258");
    poly([[px - 0.46 * u, py - 0.2 * u], [px + 0.2 * u, py - 0.2 * u], [px + 0.16 * u, py - 0.68 * u], [px - 0.4 * u, py - 0.68 * u]], "#c88a2a");   // the engine
    c.fillStyle = "#8a5a1a"; c.fillRect(px - 0.44 * u, py - 0.46 * u, 0.62 * u, 0.05 * u);
    circle(px - 0.16 * u, py - 0.5 * u, 0.08 * u, "#3a3d44", OUTLINE);                  // a gauge
    poly([[px - 0.38 * u, py - 0.68 * u], [px - 0.28 * u, py - 0.68 * u], [px - 0.28 * u, py - 0.92 * u], [px - 0.38 * u, py - 0.92 * u]], "#3a3d44");   // exhaust
    circle(px - 0.33 * u, py - (1.0 + ((animFrame & 3) * 0.04)) * u, 0.08 * u, "rgba(90, 85, 80, .6)");
    // The bit: a cone pointing forward, a spiral round it that turns.
    const tip = [px + 0.78 * u, py - 0.36 * u], base = px + 0.18 * u;
    poly([[base, py - 0.62 * u], tip, [base, py - 0.1 * u]], "#b8bcc8");
    c.strokeStyle = "#6a6e7a"; c.lineWidth = Math.max(0.8, 0.035 * u);
    c.beginPath();
    for (let i = 0; i < 4; i++) {
      const k = ((i + (animFrame & 3) * 0.25) / 4), xx = lerp(base, tip[0], k), hh = lerp(0.26, 0, k) * u;
      c.moveTo(xx, py - 0.36 * u - hh); c.lineTo(xx + 0.08 * u, py - 0.36 * u + hh);
    }
    c.stroke();
    return py - 0.96 * u;
  },
  // The Dragon Duke: a dark red dragon in a gold crown, wings spread, a fire
  // heart glowing in his chest.
  dragon_duke(px, py, u) {
    const flap = (animFrame & 2) ? 0.06 : 0;
    for (const d of [-1, 1])   // wings
      poly([[px + d * 0.12 * u, py - 0.62 * u], [px + d * 0.84 * u, py - (1.06 + flap) * u], [px + d * 0.72 * u, py - 0.7 * u],
            [px + d * 0.82 * u, py - 0.44 * u], [px + d * 0.48 * u, py - 0.5 * u], [px + d * 0.22 * u, py - 0.3 * u]], "#4a1414");
    c.strokeStyle = "#d8a040"; c.lineWidth = Math.max(0.8, 0.025 * u);
    c.beginPath(); for (const d of [-1, 1]) { c.moveTo(px + d * 0.14 * u, py - 0.6 * u); c.lineTo(px + d * 0.82 * u, py - (1.04 + flap) * u); } c.stroke();
    poly([[px - 0.12 * u, py - 0.3 * u], [px + 0.42 * u, py - 0.04 * u], [px + 0.52 * u, py - 0.14 * u], [px + 0.14 * u, py - 0.36 * u]], "#6a1a1a");   // tail
    circle(px, py - 0.48 * u, 0.3 * u, "#7a1e1e", OUTLINE);                            // body
    const beat = (animFrame & 4) ? 1 : 0.8;
    circle(px, py - 0.46 * u, 0.13 * u * beat, "rgba(255, 140, 40, .55)");
    circle(px, py - 0.46 * u, 0.07 * u, "#ffd85a");                                    // the fire heart
    circle(px, py - 0.88 * u, 0.2 * u, "#8a2424", OUTLINE);                            // head
    circle(px, py - 0.8 * u, 0.11 * u, "#6a1a1a");                                     // snout
    for (const d of [-1, 1]) poly([[px + d * 0.13 * u, py - 1.0 * u], [px + d * 0.26 * u, py - 1.16 * u], [px + d * 0.06 * u, py - 1.04 * u]], "#2a1010");   // horns
    poly([[px - 0.13 * u, py - 1.04 * u], [px - 0.13 * u, py - 1.18 * u], [px - 0.065 * u, py - 1.1 * u], [px, py - 1.22 * u],
          [px + 0.065 * u, py - 1.1 * u], [px + 0.13 * u, py - 1.18 * u], [px + 0.13 * u, py - 1.04 * u]], "#f0c040", "rgba(90, 60, 0, .8)");   // crown
    circle(px - 0.08 * u, py - 0.92 * u, 0.035 * u, "#ffe14d"); circle(px + 0.08 * u, py - 0.92 * u, 0.035 * u, "#ffe14d");
    circle(px, py - 0.74 * u, 0.045 * u, (animFrame & 2) ? "#ffd65a" : "#ff6a1e");
    return py - 1.22 * u;
  },
  // Frosty: a small round snow creature with an icy blue tuft and a frosty breath.
  frosty(px, py, u) {
    circle(px, py - 0.24 * u, 0.24 * u, "#eef8ff", OUTLINE);
    circle(px, py - 0.56 * u, 0.17 * u, "#f6fcff", OUTLINE);
    for (const k of [-0.07, 0, 0.07]) poly([[px + (k - 0.03) * u, py - 0.7 * u], [px + k * u, py - 0.84 * u], [px + (k + 0.03) * u, py - 0.7 * u]], "#8fd8f0");   // icy tuft
    circle(px - 0.06 * u, py - 0.58 * u, 0.03 * u, "#1a3a5a"); circle(px + 0.06 * u, py - 0.58 * u, 0.03 * u, "#1a3a5a");
    circle(px, py - 0.5 * u, 0.03 * u, "#5ab0e0");
    for (const d of [-1, 1]) circle(px + d * 0.24 * u, py - 0.3 * u, 0.07 * u, "#d8ecf8", OUTLINE);   // little arms
    if (animFrame & 2) twinkle(px + 0.2 * u, py - 0.7 * u, 0.06 * u, "rgba(220, 245, 255, .95)");
    return py - 0.84 * u;
  },
  // Diggy: a little armadillo in a miner's helmet with a lamp.
  diggy(px, py, u) {
    c.fillStyle = "#8a7a6a"; c.beginPath(); c.ellipse(px, py - 0.22 * u, 0.3 * u, 0.2 * u, 0, Math.PI, 0); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.strokeStyle = "#6a5a4a"; c.lineWidth = Math.max(0.6, 0.025 * u);                  // shell bands
    c.beginPath(); for (const k of [-0.15, 0, 0.15]) { c.moveTo(px + k * u, py - 0.42 * u); c.lineTo(px + k * 1.2 * u, py - 0.04 * u); } c.stroke();
    c.fillStyle = "#6a5a4a"; c.fillRect(px - 0.3 * u, py - 0.06 * u, 0.6 * u, 0.06 * u);
    circle(px + 0.32 * u, py - 0.22 * u, 0.12 * u, "#c8a888", OUTLINE);                 // head
    c.fillStyle = "#f0b030"; c.beginPath(); c.arc(px + 0.32 * u, py - 0.26 * u, 0.13 * u, Math.PI, 0); c.fill();   // helmet
    circle(px + 0.36 * u, py - 0.34 * u, 0.04 * u, (animFrame & 2) ? "#fff8c0" : "#ffe070");   // its lamp
    circle(px + 0.4 * u, py - 0.2 * u, 0.025 * u, "#111");
    for (const d of [-1, 1]) poly([[px + (0.4 + d * 0.02) * u, py - 0.12 * u], [px + (0.48 + d * 0.02) * u, py - 0.04 * u], [px + (0.36 + d * 0.02) * u, py - 0.06 * u]], "#efe4c8");   // claws
    return py - 0.48 * u;
  },
  // The poison lizard: a green lizard up on its back legs, purple spots and a
  // drip of venom from its jaw.
  poison_lizard(px, py, u) {
    c.strokeStyle = "#3e8a2a"; c.lineWidth = 0.08 * u; c.lineCap = "round";            // tail
    c.beginPath(); c.moveTo(px - 0.08 * u, py - 0.12 * u); c.quadraticCurveTo(px - 0.42 * u, py - 0.04 * u, px - 0.48 * u, py - 0.26 * u); c.stroke(); c.lineCap = "butt";
    for (const d of [-1, 1]) poly([[px + (d * 0.1 - 0.04) * u, py], [px + (d * 0.1 + 0.04) * u, py], [px + d * 0.08 * u, py - 0.2 * u]], "#2e6a1e");
    c.fillStyle = "#4fa83a"; c.beginPath(); c.ellipse(px, py - 0.34 * u, 0.17 * u, 0.24 * u, 0.15, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "#c8e88a"; c.beginPath(); c.ellipse(px + 0.04 * u, py - 0.3 * u, 0.08 * u, 0.16 * u, 0.15, 0, Math.PI * 2); c.fill();   // belly
    for (const [dx, dy] of [[-0.1, -0.42], [-0.06, -0.26], [0.1, -0.48]]) circle(px + dx * u, py + dy * u, 0.035 * u, "#8a3ab0");
    c.fillStyle = "#4fa83a"; c.beginPath(); c.ellipse(px + 0.1 * u, py - 0.62 * u, 0.15 * u, 0.1 * u, 0.2, 0, Math.PI * 2); c.fill(); c.stroke();   // head
    circle(px + 0.1 * u, py - 0.66 * u, 0.035 * u, "#ffe14d"); circle(px + 0.1 * u, py - 0.66 * u, 0.015 * u, "#111");
    dropGlyph(px + 0.24 * u, py - (0.5 - ((animFrame & 3) * 0.03)) * u, 0.05 * u, "#b85af0", null);
    return py - 0.72 * u;
  },
  // The phoenix: a bird of fire, gold and orange wings, a long burning tail.
  phoenix(px, py, u) {
    const flap = (animFrame & 2) ? 0.08 : 0;
    flame(px - 0.3 * u, py - 0.28 * u, 0.36 * u, 0.12 * u, 9, true);                 // the tail
    for (const d of [-1, 1]) {
      poly([[px + d * 0.08 * u, py - 0.44 * u], [px + d * 0.62 * u, py - (0.8 + flap) * u], [px + d * 0.5 * u, py - 0.5 * u], [px + d * 0.34 * u, py - 0.34 * u]], "#ff7a1e");
      poly([[px + d * 0.12 * u, py - 0.46 * u], [px + d * 0.5 * u, py - (0.72 + flap) * u], [px + d * 0.36 * u, py - 0.46 * u]], "#ffd24a", null);
    }
    c.fillStyle = "#ff9a2a"; c.beginPath(); c.ellipse(px, py - 0.4 * u, 0.13 * u, 0.2 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    circle(px + 0.04 * u, py - 0.64 * u, 0.11 * u, "#ffb83a", OUTLINE);                 // head
    flame(px + 0.02 * u, py - 0.72 * u, 0.18 * u, 0.07 * u, 4, !!(animFrame & 2));     // its crest
    poly([[px + 0.13 * u, py - 0.66 * u], [px + 0.22 * u, py - 0.62 * u], [px + 0.13 * u, py - 0.6 * u]], "#d8a020");   // beak
    circle(px + 0.07 * u, py - 0.66 * u, 0.025 * u, "#3a0a00");
    return py - 0.9 * u;
  },
  // A phoenix's egg: gold with glowing cracks (it rides with its hero until it hatches).
  phoenix_egg(px, py, u) {
    c.fillStyle = "#f0c860"; c.beginPath(); c.ellipse(px, py - 0.2 * u, 0.13 * u, 0.18 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.strokeStyle = (animFrame & 2) ? "#fff3a0" : "#ff7a1e"; c.lineWidth = Math.max(0.8, 0.025 * u);
    c.beginPath(); c.moveTo(px - 0.1 * u, py - 0.22 * u); c.lineTo(px - 0.03 * u, py - 0.16 * u); c.lineTo(px + 0.03 * u, py - 0.24 * u); c.lineTo(px + 0.1 * u, py - 0.18 * u); c.stroke();
    return py - 0.38 * u;
  },
  // ---- town hall 16
  // The thrower: a lean hunter in a green tunic and a feathered headband with a
  // quiver of javelins on his back and one raised to throw.
  thrower(px, py, u) {
    for (const d of [-1, 1]) poly([[px + d * 0.04 * u, py], [px + d * 0.12 * u, py], [px + d * 0.1 * u, py - 0.26 * u], [px + d * 0.03 * u, py - 0.26 * u]], "#6b4a2a");
    c.strokeStyle = "#7a5228"; c.lineWidth = Math.max(0.8, 0.04 * u);                // the quiver's javelins
    c.beginPath();
    for (const k of [-0.2, -0.12, -0.04]) { c.moveTo(px + k * u, py - 0.36 * u); c.lineTo(px + (k - 0.12) * u, py - 0.92 * u); }
    c.stroke();
    poly([[px - 0.2 * u, py - 0.24 * u], [px + 0.18 * u, py - 0.24 * u], [px + 0.14 * u, py - 0.62 * u], [px - 0.16 * u, py - 0.62 * u]], "#4f8a3a");   // tunic
    c.fillStyle = "#3a2a1a"; c.fillRect(px - 0.19 * u, py - 0.4 * u, 0.36 * u, 0.05 * u);   // belt
    circle(px, py - 0.74 * u, 0.13 * u, "#e0a878", OUTLINE);
    c.fillStyle = "#c8402e"; c.fillRect(px - 0.13 * u, py - 0.82 * u, 0.26 * u, 0.04 * u);   // headband
    poly([[px - 0.12 * u, py - 0.82 * u], [px - 0.26 * u, py - 1.02 * u], [px - 0.1 * u, py - 0.86 * u]], "#f2e8c8");   // a feather
    // The javelin held high, ready to throw.
    c.strokeStyle = "#9c6232"; c.lineWidth = Math.max(1, 0.05 * u); c.lineCap = "round";
    c.beginPath(); c.moveTo(px + 0.04 * u, py - 0.66 * u); c.lineTo(px + 0.24 * u, py - 0.9 * u); c.stroke();
    c.beginPath(); c.moveTo(px - 0.14 * u, py - 1.0 * u); c.lineTo(px + 0.5 * u, py - 0.84 * u); c.stroke(); c.lineCap = "butt";
    poly([[px + 0.5 * u, py - 0.9 * u], [px + 0.64 * u, py - 0.82 * u], [px + 0.48 * u, py - 0.78 * u]], "#d8dce4");
    return py - 1.04 * u;
  },
  // The ruin witch: a hunched old woman in a dusty brown cloak with a crooked
  // staff topped by a whirling lantern that sucks up rubble.
  ruin_witch(px, py, u) {
    c.strokeStyle = "#4a3520"; c.lineWidth = Math.max(1, 0.05 * u);                  // the staff
    c.beginPath(); c.moveTo(px + 0.3 * u, py); c.lineTo(px + 0.34 * u, py - 0.98 * u); c.quadraticCurveTo(px + 0.44 * u, py - 1.1 * u, px + 0.32 * u, py - 1.14 * u); c.stroke();
    poly([[px - 0.26 * u, py - 0.02 * u], [px + 0.24 * u, py - 0.02 * u], [px + 0.12 * u, py - 0.58 * u], [px - 0.16 * u, py - 0.6 * u]], "#7a5a3e");   // cloak
    poly([[px - 0.26 * u, py - 0.02 * u], [px - 0.06 * u, py - 0.02 * u], [px - 0.12 * u, py - 0.4 * u]], "#5a4028");   // its folds
    poly([[px - 0.2 * u, py - 0.5 * u], [px + 0.16 * u, py - 0.52 * u], [px - 0.06 * u, py - 0.94 * u]], "#5a4028");   // hood
    circle(px - 0.02 * u, py - 0.6 * u, 0.1 * u, "#c8b8a0", OUTLINE);               // face, nose
    poly([[px + 0.04 * u, py - 0.62 * u], [px + 0.14 * u, py - 0.56 * u], [px + 0.04 * u, py - 0.56 * u]], "#b8a088");
    circle(px - 0.04 * u, py - 0.63 * u, 0.02 * u, "#f0c040");
    // The lantern: a ring of swirling dust round an amber core.
    const lx = px + 0.34 * u, ly = py - 1.1 * u, a = animFrame * 0.5;
    circle(lx, ly, 0.13 * u, "rgba(220, 170, 90, .35)");
    circle(lx, ly, 0.07 * u, "#f0b040", OUTLINE);
    for (let i = 0; i < 4; i++) { const t = a + (i * Math.PI) / 2; circle(lx + Math.cos(t) * 0.17 * u, ly + Math.sin(t) * 0.08 * u, 0.03 * u, "#a8906a"); }
    return py - 1.18 * u;
  },
  // A ruin knight: a ghostly knight in pale stone-grey armor with a tall shield
  // and a broad sword, a faint blue glow through its visor.
  ruin_knight(px, py, u) {
    circle(px, py - 0.46 * u, 0.36 * u, "rgba(150, 200, 255, .15)");                // a spectral halo
    for (const d of [-1, 1]) poly([[px + d * 0.04 * u, py], [px + d * 0.14 * u, py], [px + d * 0.12 * u, py - 0.26 * u], [px + d * 0.04 * u, py - 0.26 * u]], "#6a7080");
    c.strokeStyle = "#d0d6e0"; c.lineWidth = Math.max(1, 0.07 * u); c.lineCap = "round";   // the sword
    c.beginPath(); c.moveTo(px + 0.28 * u, py - 0.44 * u); c.lineTo(px + 0.42 * u, py - 1.0 * u); c.stroke(); c.lineCap = "butt";
    c.strokeStyle = "#6a5a3a"; c.lineWidth = Math.max(0.8, 0.04 * u);
    c.beginPath(); c.moveTo(px + 0.18 * u, py - 0.5 * u); c.lineTo(px + 0.4 * u, py - 0.44 * u); c.stroke();
    poly([[px - 0.22 * u, py - 0.22 * u], [px + 0.22 * u, py - 0.22 * u], [px + 0.25 * u, py - 0.66 * u], [px - 0.25 * u, py - 0.66 * u]], "#8a92a4");   // breastplate
    circle(px, py - 0.82 * u, 0.17 * u, "#a0a8b8", OUTLINE);                          // helm, visor, plume
    c.fillStyle = "#1a2030"; c.fillRect(px - 0.11 * u, py - 0.85 * u, 0.22 * u, 0.05 * u);
    circle(px + 0.03 * u, py - 0.83 * u, 0.03 * u, (animFrame & 2) ? "#bfe8ff" : "#6ab8ff");
    poly([[px - 0.04 * u, py - 0.98 * u], [px + 0.04 * u, py - 0.98 * u], [px - 0.14 * u, py - 1.12 * u]], "#5a7ab8");
    // The shield, held in front.
    poly([[px - 0.36 * u, py - 0.28 * u], [px - 0.1 * u, py - 0.28 * u], [px - 0.1 * u, py - 0.64 * u], [px - 0.23 * u, py - 0.72 * u],
          [px - 0.36 * u, py - 0.64 * u]], "#5a6478");
    c.strokeStyle = "#c8a85a"; c.lineWidth = Math.max(0.8, 0.03 * u);
    c.beginPath(); c.moveTo(px - 0.23 * u, py - 0.3 * u); c.lineTo(px - 0.23 * u, py - 0.68 * u); c.moveTo(px - 0.34 * u, py - 0.5 * u); c.lineTo(px - 0.12 * u, py - 0.5 * u); c.stroke();
    return py - 1.12 * u;
  },
  // The troop launcher: a squat siege catapult on four wheels, a big spoon
  // arm with a barrel in it, more barrels strapped to its sides.
  troop_launcher(px, py, u) {
    const turn = (animFrame * 0.3) % (Math.PI * 2);
    for (const [dx, dy] of [[-0.46, -0.04], [0.36, 0.02]]) circle(px + dx * u, py + dy * u - 0.14 * u, 0.15 * u, "#4a3018", OUTLINE);
    poly([[px - 0.64 * u, py - 0.18 * u], [px + 0.56 * u, py - 0.18 * u], [px + 0.52 * u, py - 0.46 * u], [px - 0.6 * u, py - 0.46 * u]], "#7a5228");   // the bed
    c.strokeStyle = "#4a3018"; c.lineWidth = Math.max(0.8, 0.03 * u);
    c.beginPath(); c.moveTo(px - 0.6 * u, py - 0.32 * u); c.lineTo(px + 0.54 * u, py - 0.32 * u); c.stroke();
    barrelShape(px + 0.42 * u, py - 0.6 * u, 0.13 * u);                              // spare barrels
    barrelShape(px + 0.2 * u, py - 0.6 * u, 0.13 * u);
    // The arm: a frame at the back, the spoon over the front with its barrel.
    poly([[px - 0.42 * u, py - 0.46 * u], [px - 0.28 * u, py - 0.46 * u], [px - 0.3 * u, py - 0.98 * u], [px - 0.4 * u, py - 0.98 * u]], "#5a3a1e");
    c.strokeStyle = "#8a5a2a"; c.lineWidth = 0.1 * u; c.lineCap = "round";
    c.beginPath(); c.moveTo(px - 0.34 * u, py - 0.92 * u); c.lineTo(px - 0.6 * u, py - 1.2 * u); c.stroke(); c.lineCap = "butt";
    circle(px - 0.62 * u, py - 1.22 * u, 0.15 * u, "#5a3a1e", OUTLINE);
    barrelShape(px - 0.62 * u, py - 1.3 * u, 0.14 * u);
    for (const [dx, dy] of [[-0.32, 0.06], [0.46, 0.1]]) {
      const wx = px + dx * u, wy = py + dy * u - 0.14 * u;
      circle(wx, wy, 0.16 * u, "#6b4220", OUTLINE);
      c.strokeStyle = "#3a2410"; c.lineWidth = Math.max(0.8, 0.03 * u);
      c.beginPath(); c.moveTo(wx + Math.cos(turn) * 0.13 * u, wy + Math.sin(turn) * 0.13 * u);
      c.lineTo(wx - Math.cos(turn) * 0.13 * u, wy - Math.sin(turn) * 0.13 * u); c.stroke();
    }
    return py - 1.46 * u;
  },
  // A totem: a carved wooden pole with a stern face, horns and glowing runes,
  // sunk in a mound of earth.
  totem(px, py, u) {
    c.fillStyle = "#6a4a2a"; c.beginPath(); c.ellipse(px, py - 0.02 * u, 0.32 * u, 0.12 * u, 0, 0, Math.PI * 2); c.fill();
    poly([[px - 0.16 * u, py - 0.04 * u], [px + 0.16 * u, py - 0.04 * u], [px + 0.15 * u, py - 1.04 * u], [px - 0.15 * u, py - 1.04 * u]], "#a8743a");
    poly([[px + 0.04 * u, py - 0.04 * u], [px + 0.16 * u, py - 0.04 * u], [px + 0.15 * u, py - 1.04 * u], [px + 0.04 * u, py - 1.04 * u]], "#8a5a2a", null);
    const glow = (animFrame & 2) ? "#9ff0ff" : "#5ad0f0";
    c.strokeStyle = glow; c.lineWidth = Math.max(0.8, 0.03 * u);                      // runes
    c.beginPath();
    for (const k of [0.22, 0.42]) { c.moveTo(px - 0.08 * u, py - k * u); c.lineTo(px, py - (k + 0.08) * u); c.lineTo(px + 0.08 * u, py - k * u); }
    c.stroke();
    // The face: brows, eyes, a mouth, a carved ring above it.
    c.fillStyle = "#3a2410"; c.fillRect(px - 0.13 * u, py - 0.82 * u, 0.26 * u, 0.04 * u);
    circle(px - 0.06 * u, py - 0.74 * u, 0.035 * u, glow); circle(px + 0.06 * u, py - 0.74 * u, 0.035 * u, glow);
    c.fillRect(px - 0.08 * u, py - 0.6 * u, 0.16 * u, 0.04 * u);
    for (const d of [-1, 1])
      poly([[px + d * 0.14 * u, py - 0.98 * u], [px + d * 0.34 * u, py - 1.2 * u], [px + d * 0.18 * u, py - 0.9 * u]], "#e8dcc0");
    poly([[px - 0.18 * u, py - 1.04 * u], [px + 0.18 * u, py - 1.04 * u], [px, py - 1.18 * u]], "#c8402e");
    return py - 1.2 * u;
  },
  // The spirit fox: a small pale blue fox with ghostly flames for tails.
  spirit_fox(px, py, u) {
    const sway = Math.sin(animFrame * 0.6) * 0.04 * u;
    for (const [k, col] of [[0.14, "rgba(130, 210, 255, .6)"], [0.08, "#e8f8ff"]])     // the tails
      for (const d of [-1, 0, 1]) {
        c.fillStyle = col; c.beginPath();
        c.ellipse(px - 0.3 * u + sway, py - (0.3 + d * 0.06) * u, (k + 0.06) * u, k * u * 0.7, -0.6 + d * 0.4, 0, Math.PI * 2); c.fill();
      }
    for (const d of [-1, 1]) { c.fillStyle = "#9ab8d0"; c.fillRect(px + d * 0.1 * u - 0.02 * u, py - 0.14 * u, 0.04 * u, 0.14 * u); }
    c.fillStyle = "#cfe6f6"; c.beginPath(); c.ellipse(px - 0.04 * u, py - 0.2 * u, 0.2 * u, 0.1 * u, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    circle(px + 0.16 * u, py - 0.32 * u, 0.1 * u, "#e8f6ff", OUTLINE);               // head, snout, ears
    poly([[px + 0.22 * u, py - 0.34 * u], [px + 0.34 * u, py - 0.29 * u], [px + 0.22 * u, py - 0.26 * u]], "#e8f6ff");
    for (const d of [0.08, 0.2]) poly([[px + d * u, py - 0.38 * u], [px + (d + 0.03) * u, py - 0.52 * u], [px + (d + 0.07) * u, py - 0.38 * u]], "#9ac8f0");
    circle(px + 0.19 * u, py - 0.34 * u, 0.02 * u, "#2a5a9a");
    return py - 0.52 * u;
  },
  // The angry jelly: a floating pink jellyfish with a cross frown and wavy
  // tentacles, a spark of temper over its head.
  angry_jelly(px, py, u) {
    const w = animFrame * 0.7;
    c.strokeStyle = "#e07ab0"; c.lineWidth = Math.max(0.8, 0.035 * u);
    for (let i = 0; i < 4; i++) {
      const x0 = px + (-0.15 + i * 0.1) * u;
      c.beginPath(); c.moveTo(x0, py - 0.3 * u);
      c.quadraticCurveTo(x0 + Math.sin(w + i) * 0.08 * u, py - 0.15 * u, x0 + Math.sin(w + i + 1) * 0.05 * u, py);
      c.stroke();
    }
    c.fillStyle = "#ff9ac8"; c.beginPath(); c.arc(px, py - 0.32 * u, 0.24 * u, Math.PI, 0); c.closePath(); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "rgba(255, 255, 255, .5)"; c.beginPath(); c.ellipse(px - 0.08 * u, py - 0.46 * u, 0.06 * u, 0.03 * u, -0.5, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "#5a0a2a"; c.lineWidth = Math.max(0.8, 0.03 * u);                 // a scowl
    c.beginPath(); c.moveTo(px - 0.12 * u, py - 0.42 * u); c.lineTo(px - 0.03 * u, py - 0.38 * u);
    c.moveTo(px + 0.12 * u, py - 0.42 * u); c.lineTo(px + 0.03 * u, py - 0.38 * u); c.stroke();
    circle(px - 0.07 * u, py - 0.36 * u, 0.025 * u, "#5a0a2a"); circle(px + 0.07 * u, py - 0.36 * u, 0.025 * u, "#5a0a2a");
    angerMark(px + 0.2 * u, py - 0.58 * u, 0.07 * u);
    return py - 0.6 * u;
  },
};

// Town hall 17 troops.
Object.assign(TROOP_ART, {
  // The meteor golem: a hulk of dark basalt with lava glowing in its cracks
  // and a smoking meteor held over its head.
  meteor_golem(px, py, u) {
    const head = magmaGiant(px, py, u, 1);
    for (const d of [-1, 1]) {                       // arms up
      c.strokeStyle = "#4a3e3a"; c.lineWidth = 0.14 * u; c.lineCap = "round";
      c.beginPath(); c.moveTo(px + d * 0.5 * u, py - 0.6 * u); c.lineTo(px + d * 0.3 * u, head - 0.08 * u); c.stroke(); c.lineCap = "butt";
    }
    const ph = (animFrame * 0.06) % 1;
    circle(px + 0.1 * u, head - (0.4 + ph * 0.3) * u, (0.08 + ph * 0.08) * u, `rgba(80, 70, 70, ${0.5 * (1 - ph)})`);
    meteorRock(px, head - 0.14 * u, 0.24 * u);
    return head - 0.4 * u;
  },
  // A meteormite: a lump of burning rock with two bright eyes.
  meteormite(px, py, u) {
    const top = py - 0.46 * u;
    flame(px, py - 0.3 * u, 0.32 * u, 0.16 * u, Math.round(px), false);
    meteorRock(px, py - 0.24 * u, 0.22 * u);
    circle(px - 0.07 * u, py - 0.27 * u, 0.035 * u, "#fff3b0"); circle(px + 0.07 * u, py - 0.27 * u, 0.035 * u, "#fff3b0");
    return top;
  },
  // The sky wagon: a covered wagon with gold trim hung under two balloons, a
  // spinning propeller at the back and barrels stowed on its bed.
  sky_wagon(px, py, u) {
    const turn = animFrame * 0.8;
    for (const [dx, col] of [[-0.3, "#e2483d"], [0.3, "#f0b830"]]) {
      c.strokeStyle = "#5a3a1e"; c.lineWidth = Math.max(0.8, 0.025 * u);
      c.beginPath(); c.moveTo(px + dx * 0.6 * u, py - 0.5 * u); c.lineTo(px + dx * u, py - 0.96 * u); c.stroke();
      sphere2(px + dx * u, py - 1.2 * u, 0.28 * u, shade(col, 1.3), shade(col, 0.6));
    }
    poly([[px - 0.55 * u, py - 0.2 * u], [px + 0.55 * u, py - 0.2 * u], [px + 0.6 * u, py - 0.46 * u], [px - 0.6 * u, py - 0.46 * u]], "#8a5a2a");
    c.strokeStyle = "#e0b040"; c.lineWidth = Math.max(0.8, 0.04 * u);
    c.beginPath(); c.moveTo(px - 0.58 * u, py - 0.3 * u); c.lineTo(px + 0.58 * u, py - 0.3 * u); c.stroke();
    // The canvas cover over the front half, barrels at the back.
    c.fillStyle = "#efe4c8"; c.beginPath(); c.moveTo(px - 0.5 * u, py - 0.46 * u);
    c.quadraticCurveTo(px - 0.25 * u, py - 0.95 * u, px + 0.05 * u, py - 0.46 * u); c.closePath(); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    barrelShape(px + 0.24 * u, py - 0.58 * u, 0.12 * u);
    barrelShape(px + 0.44 * u, py - 0.58 * u, 0.12 * u);
    // The propeller.
    const [hx, hy] = [px + 0.66 * u, py - 0.33 * u];
    c.strokeStyle = "#c8c8d0"; c.lineWidth = Math.max(1, 0.06 * u);
    c.beginPath(); c.moveTo(hx, hy - Math.cos(turn) * 0.22 * u); c.lineTo(hx, hy + Math.cos(turn) * 0.22 * u); c.stroke();
    circle(hx, hy, 0.05 * u, "#5a5a62");
    return py - 1.5 * u;
  },
  // Sneezy: a small round green pet with a big red nose and floppy ears, its
  // cheeks puffed up before a sneeze.
  sneezy(px, py, u) {
    const puff = ((animFrame >> 2) & 3) === 3 ? 0.03 : 0;
    for (const d of [-1, 1]) {
      c.fillStyle = "#6aa83a"; c.beginPath(); c.ellipse(px + d * 0.22 * u, py - 0.42 * u, 0.1 * u, 0.05 * u, d * 0.6, 0, Math.PI * 2); c.fill();
    }
    circle(px, py - 0.3 * u, (0.22 + puff) * u, "#8ad04a", OUTLINE);
    c.fillStyle = "rgba(255, 255, 255, .35)"; c.beginPath(); c.ellipse(px - 0.08 * u, py - 0.42 * u, 0.06 * u, 0.03 * u, -0.5, 0, Math.PI * 2); c.fill();
    circle(px - 0.08 * u, py - 0.36 * u, 0.035 * u, "#1a2a10"); circle(px + 0.08 * u, py - 0.36 * u, 0.035 * u, "#1a2a10");
    circle(px, py - 0.3 * u, 0.07 * u, "#e0503a", OUTLINE);
    c.strokeStyle = "#1a2a10"; c.lineWidth = Math.max(0.6, 0.025 * u);
    c.beginPath(); c.arc(px, py - 0.22 * u, 0.06 * u, 0.3, Math.PI - 0.3); c.stroke();
    for (const d of [-1, 1]) circle(px + d * 0.12 * u, py - 0.08 * u, 0.05 * u, "#6aa83a");
    return py - 0.56 * u;
  },
  // A booger: a wobbly green blob with two dots for eyes.
  booger(px, py, u) {
    const w = 1 + 0.08 * Math.sin(animFrame * 0.9);
    c.fillStyle = "#a8e04a"; c.beginPath(); c.ellipse(px, py - 0.12 * u, 0.17 * u * w, 0.13 * u / w, 0, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "rgba(40, 70, 10, .7)"; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    c.fillStyle = "rgba(255, 255, 255, .45)"; c.beginPath(); c.ellipse(px - 0.06 * u, py - 0.18 * u, 0.04 * u, 0.02 * u, -0.4, 0, Math.PI * 2); c.fill();
    circle(px - 0.05 * u, py - 0.12 * u, 0.02 * u, "#1a2a10"); circle(px + 0.05 * u, py - 0.12 * u, 0.02 * u, "#1a2a10");
    return py - 0.28 * u;
  },
});
// A golem of dark basalt with lava in its cracks (k: its size).
function magmaGiant(px, py, u, k) {
  const q = u * k, glow = (animFrame & 2) ? "#ffb040" : "#ff7a2a";
  for (const d of [-1, 1]) circle(px + d * 0.24 * q, py - 0.14 * q, 0.15 * q, "#4a3e3a", OUTLINE);
  for (const d of [-1, 1]) circle(px + d * 0.5 * q, py - 0.5 * q, 0.2 * q, "#55484a", OUTLINE);
  circle(px, py - 0.58 * q, 0.42 * q, "#5e5052", OUTLINE);
  c.strokeStyle = glow; c.lineWidth = Math.max(0.8, 0.04 * q);
  c.beginPath();
  c.moveTo(px - 0.25 * q, py - 0.8 * q); c.lineTo(px - 0.05 * q, py - 0.6 * q); c.lineTo(px - 0.18 * q, py - 0.35 * q);
  c.moveTo(px + 0.2 * q, py - 0.75 * q); c.lineTo(px + 0.1 * q, py - 0.5 * q); c.lineTo(px + 0.28 * q, py - 0.3 * q);
  c.moveTo(px + 0.42 * q, py - 0.6 * q); c.lineTo(px + 0.55 * q, py - 0.45 * q);
  c.stroke();
  circle(px, py - 1.0 * q, 0.17 * q, "#6a5c5e", OUTLINE);
  circle(px - 0.06 * q, py - 1.0 * q, 0.035 * q, "#ffd060"); circle(px + 0.06 * q, py - 1.0 * q, 0.035 * q, "#ffd060");
  return py - 1.2 * q;
}
// A meteor: a dark rock with glowing cracks, at screen (x, y), R across.
function meteorRock(x, y, R) {
  circle(x, y, R * 1.45, "rgba(255, 120, 40, .28)");
  c.beginPath();
  for (let i = 0; i < 12; i++) { const a = (i / 12) * Math.PI * 2, rr = R * (0.9 + 0.1 * Math.sin(i * 2.9)); c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); }
  c.closePath();
  const g = c.createRadialGradient(x - R * 0.3, y - R * 0.35, R * 0.1, x, y, R);
  g.addColorStop(0, "#8a5a44"); g.addColorStop(1, "#2a1e1c");
  c.fillStyle = g; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
  c.strokeStyle = (animFrame & 2) ? "#ffc050" : "#ff7a2a"; c.lineWidth = Math.max(0.7, R * 0.14);
  c.beginPath(); c.moveTo(x - R * 0.5, y - R * 0.2); c.lineTo(x, y + R * 0.05); c.lineTo(x + R * 0.35, y - R * 0.35);
  c.moveTo(x, y + R * 0.05); c.lineTo(x + R * 0.1, y + R * 0.5); c.stroke();
}

// Town hall 18 guardians and the greedy raven.
Object.assign(TROOP_ART, {
  // The longshot: a tall marksman in a blue hooded coat with a long brass-bound
  // rifle across him and a bandolier of shells.
  longshot(px, py, u) {
    c.fillStyle = "#2a3448"; c.fillRect(px - 0.17 * u, py - 0.3 * u, 0.13 * u, 0.3 * u); c.fillRect(px + 0.04 * u, py - 0.3 * u, 0.13 * u, 0.3 * u);
    poly([[px - 0.32 * u, py - 0.25 * u], [px + 0.32 * u, py - 0.25 * u], [px + 0.27 * u, py - 0.95 * u], [px - 0.27 * u, py - 0.95 * u]], "#3e64a8");
    poly([[px - 0.32 * u, py - 0.25 * u], [px - 0.05 * u, py - 0.25 * u], [px - 0.12 * u, py - 0.9 * u], [px - 0.27 * u, py - 0.95 * u]], "#2e4c88", null);
    c.strokeStyle = "#8a5a2a"; c.lineWidth = 0.07 * u;                                        // the bandolier
    c.beginPath(); c.moveTo(px - 0.25 * u, py - 0.9 * u); c.lineTo(px + 0.25 * u, py - 0.35 * u); c.stroke();
    for (let i = 0; i < 4; i++) circle(px - 0.15 * u + i * 0.11 * u, py - 0.78 * u + i * 0.12 * u, 0.03 * u, "#e0b040");
    // The rifle: a long dark barrel with brass bands, held across, pointing up and out.
    c.lineCap = "round";
    c.strokeStyle = "#5a3a1e"; c.lineWidth = 0.11 * u; c.beginPath(); c.moveTo(px - 0.35 * u, py - 0.45 * u); c.lineTo(px + 0.05 * u, py - 0.7 * u); c.stroke();
    c.strokeStyle = "#2a2c34"; c.lineWidth = 0.07 * u; c.beginPath(); c.moveTo(px, py - 0.68 * u); c.lineTo(px + 0.72 * u, py - 1.12 * u); c.stroke();
    c.strokeStyle = "#d8a840"; c.lineWidth = 0.1 * u;
    for (const k of [0.3, 0.55]) { c.beginPath(); c.moveTo(px + k * 0.72 * u, py - (0.68 + k * 0.44) * u); c.lineTo(px + (k + 0.04) * 0.72 * u, py - (0.68 + (k + 0.04) * 0.44) * u); c.stroke(); }
    c.lineCap = "butt";
    circle(px + 0.2 * u, py - 0.78 * u, 0.09 * u, "#e8c8a0", OUTLINE);                          // his hand
    // Head in a hood, a scarf over the mouth, one bright eye behind a lens.
    circle(px, py - 1.08 * u, 0.2 * u, "#e8c8a0", OUTLINE);
    c.fillStyle = "#2e4c88"; c.beginPath(); c.arc(px, py - 1.08 * u, 0.23 * u, Math.PI * 0.95, Math.PI * 2.05); c.lineTo(px + 0.12 * u, py - 0.98 * u); c.lineTo(px - 0.12 * u, py - 0.98 * u); c.fill();
    c.fillStyle = "#4a5a6a"; c.fillRect(px - 0.17 * u, py - 1.02 * u, 0.34 * u, 0.08 * u);
    circle(px + 0.07 * u, py - 1.1 * u, 0.05 * u, "#bfe8ff", "#1a2a3a");
    circle(px - 0.07 * u, py - 1.1 * u, 0.025 * u, "#111");
    return py - 1.34 * u;
  },
  // The smasher: a hulking armoured brute in iron and red with a great stone
  // hammer raised over his shoulder.
  smasher(px, py, u) {
    c.fillStyle = "#3a3a44"; c.fillRect(px - 0.28 * u, py - 0.3 * u, 0.2 * u, 0.3 * u); c.fillRect(px + 0.08 * u, py - 0.3 * u, 0.2 * u, 0.3 * u);
    // The hammer behind him.
    c.strokeStyle = "#6a4422"; c.lineWidth = 0.1 * u; c.lineCap = "round";
    c.beginPath(); c.moveTo(px + 0.3 * u, py - 0.55 * u); c.lineTo(px - 0.2 * u, py - 1.45 * u); c.stroke(); c.lineCap = "butt";
    poly([[px - 0.52 * u, py - 1.42 * u], [px - 0.02 * u, py - 1.7 * u], [px + 0.12 * u, py - 1.42 * u], [px - 0.38 * u, py - 1.14 * u]], "#8a8478");
    poly([[px - 0.52 * u, py - 1.42 * u], [px - 0.38 * u, py - 1.14 * u], [px - 0.32 * u, py - 1.2 * u], [px - 0.45 * u, py - 1.45 * u]], "#5a5650", null);
    c.strokeStyle = "#c8402e"; c.lineWidth = 0.05 * u;
    c.beginPath(); c.moveTo(px - 0.27 * u, py - 1.56 * u); c.lineTo(px - 0.13 * u, py - 1.28 * u); c.stroke();
    // A wide body: red tabard over plate, huge shoulders.
    poly([[px - 0.46 * u, py - 0.25 * u], [px + 0.46 * u, py - 0.25 * u], [px + 0.5 * u, py - 0.95 * u], [px - 0.5 * u, py - 0.95 * u]], "#5a5a66");
    poly([[px - 0.2 * u, py - 0.2 * u], [px + 0.2 * u, py - 0.2 * u], [px + 0.22 * u, py - 0.9 * u], [px - 0.22 * u, py - 0.9 * u]], "#c8402e");
    c.fillStyle = "#3a2a1a"; c.fillRect(px - 0.46 * u, py - 0.5 * u, 0.92 * u, 0.08 * u);
    circle(px, py - 0.46 * u, 0.06 * u, "#e0b040");
    for (const d of [-1, 1]) circle(px + d * 0.5 * u, py - 0.9 * u, 0.2 * u, "#7a7a88", OUTLINE);
    circle(px + 0.42 * u, py - 0.6 * u, 0.12 * u, "#d8a070", OUTLINE);                       // a fist
    // A helmeted head with a visor slit and a crest.
    circle(px, py - 1.12 * u, 0.22 * u, "#6a6a78", OUTLINE);
    poly([[px - 0.04 * u, py - 1.34 * u], [px + 0.04 * u, py - 1.34 * u], [px + 0.02 * u, py - 1.5 * u], [px - 0.02 * u, py - 1.5 * u]], "#c8402e");
    c.fillStyle = "#14141a"; c.fillRect(px - 0.15 * u, py - 1.14 * u, 0.3 * u, 0.06 * u);
    circle(px + 0.06 * u, py - 1.11 * u, 0.03 * u, (animFrame & 2) ? "#ffd080" : "#ff8a40");
    return py - 1.72 * u;
  },
  // The logger: a burly woodsman in a green and brown checked shirt and a fur
  // cap, a log over his shoulder and an axe at his belt.
  logger(px, py, u) {
    c.fillStyle = "#3a3024"; c.fillRect(px - 0.2 * u, py - 0.28 * u, 0.15 * u, 0.28 * u); c.fillRect(px + 0.05 * u, py - 0.28 * u, 0.15 * u, 0.28 * u);
    poly([[px - 0.38 * u, py - 0.25 * u], [px + 0.38 * u, py - 0.25 * u], [px + 0.4 * u, py - 0.9 * u], [px - 0.4 * u, py - 0.9 * u]], "#4a7a32");
    c.strokeStyle = "rgba(110, 70, 30, .85)"; c.lineWidth = 0.05 * u;
    c.beginPath();
    for (const k of [-0.2, 0.05, 0.3]) { c.moveTo(px + k * u, py - 0.25 * u); c.lineTo(px + k * u, py - 0.9 * u); }
    for (const z of [0.42, 0.66]) { c.moveTo(px - 0.39 * u, py - z * u); c.lineTo(px + 0.39 * u, py - z * u); }
    c.stroke();
    c.fillStyle = "#5a3a1e"; c.fillRect(px - 0.38 * u, py - 0.38 * u, 0.76 * u, 0.07 * u);
    // The axe at his belt.
    c.strokeStyle = "#7a5228"; c.lineWidth = 0.05 * u; c.beginPath(); c.moveTo(px - 0.3 * u, py - 0.36 * u); c.lineTo(px - 0.46 * u, py - 0.1 * u); c.stroke();
    poly([[px - 0.46 * u, py - 0.14 * u], [px - 0.58 * u, py - 0.2 * u], [px - 0.56 * u, py - 0.02 * u]], "#c8ccd4");
    // Head: a beard and a fur cap.
    circle(px, py - 1.08 * u, 0.2 * u, "#e8b888", OUTLINE);
    c.fillStyle = "#8a4a20"; c.beginPath(); c.arc(px, py - 1.02 * u, 0.2 * u, 0.1 * Math.PI, 0.9 * Math.PI); c.lineTo(px, py - 0.82 * u); c.closePath(); c.fill();
    c.fillStyle = "#6a4a2a"; c.beginPath(); c.arc(px, py - 1.14 * u, 0.22 * u, Math.PI, 0); c.fill();
    circle(px - 0.07 * u, py - 1.1 * u, 0.025 * u, "#111"); circle(px + 0.07 * u, py - 1.1 * u, 0.025 * u, "#111");
    // The log over his shoulder (in front: he is about to throw it).
    const lx0 = px - 0.6 * u, ly0 = py - 1.0 * u, lx1 = px + 0.55 * u, ly1 = py - 0.82 * u;
    c.strokeStyle = "#5a3a1e"; c.lineWidth = 0.3 * u; c.lineCap = "round"; c.beginPath(); c.moveTo(lx0, ly0); c.lineTo(lx1, ly1); c.stroke();
    c.strokeStyle = "#8a5a2e"; c.lineWidth = 0.2 * u; c.beginPath(); c.moveTo(lx0, ly0 - 0.03 * u); c.lineTo(lx1, ly1 - 0.03 * u); c.stroke();
    c.lineCap = "butt";
    c.fillStyle = "#d8b078"; c.beginPath(); c.ellipse(lx1, ly1, 0.08 * u, 0.15 * u, 0.2, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "#8a5a2e"; c.lineWidth = Math.max(0.6, 0.02 * u); c.beginPath(); c.arc(lx1, ly1, 0.06 * u, 0, Math.PI * 2); c.stroke();
    circle(px + 0.3 * u, py - 0.78 * u, 0.1 * u, "#e8b888", OUTLINE);                        // his hand on it
    return py - 1.36 * u;
  },
  // The greedy raven: a black bird with a gold coin in its beak, its wings beating.
  greedy_raven(px, py, u) {
    const flap = Math.sin(animFrame * 0.7) * 0.14;
    for (const d of [-1, 1]) {
      c.fillStyle = "#24242e"; c.beginPath();
      c.moveTo(px + d * 0.06 * u, py - 0.42 * u);
      c.quadraticCurveTo(px + d * 0.36 * u, py - (0.7 + flap) * u, px + d * 0.5 * u, py - (0.48 - flap) * u);
      c.lineTo(px + d * 0.12 * u, py - 0.34 * u); c.fill();
    }
    c.fillStyle = "#30303c"; c.beginPath(); c.ellipse(px, py - 0.36 * u, 0.16 * u, 0.11 * u, 0, 0, Math.PI * 2); c.fill();
    poly([[px - 0.12 * u, py - 0.3 * u], [px - 0.3 * u, py - 0.24 * u], [px - 0.14 * u, py - 0.38 * u]], "#24242e");   // the tail
    circle(px + 0.13 * u, py - 0.48 * u, 0.09 * u, "#30303c", OUTLINE);
    circle(px + 0.16 * u, py - 0.5 * u, 0.025 * u, "#ffd040");
    poly([[px + 0.2 * u, py - 0.5 * u], [px + 0.33 * u, py - 0.45 * u], [px + 0.2 * u, py - 0.43 * u]], "#5a5048");
    circle(px + 0.34 * u, py - 0.42 * u, 0.05 * u, "#f6c632", "#a87a10");                    // the coin
    return py - 0.62 * u;
  },
});
// ================================================================ town hall 18 and 19
const GUARD_WALL = pal("#b8bcc8"), GUARD_TRIM = pal("#6a8ab8"), GUARD_ROOF = pal("#2e4a7a");
const HALL19_WALL = pal("#7a8478"), HALL19_TRIM = pal("#d8b048"), HALL19_ROOF = pal("#1e5a52");
// A guardian's colors and the mark on his post (the town hall at 18, the guardian shrine at 19).
const GUARDIAN_COLORS = { longshot: ["#5a8ad8", "#dce8ff"], smasher: ["#c8402e", "#ffd8c8"], logger: ["#5a8a3a", "#e8d8a8"] };
const guardianColor = (name) => (GUARDIAN_COLORS[name] || ["#8a8aa0", "#eeeeff"])[0];
// The guardian's mark at (x, y), r across: a target (longshot), a hammer (smasher), a log (logger).
function guardianMark(name, x, y, r) {
  const [col, light] = GUARDIAN_COLORS[name] || GUARDIAN_COLORS.longshot;
  circle(x, y, r, col, OUTLINE);
  c.lineWidth = Math.max(0.8, r * 0.14); c.lineCap = "round";
  if (name === "smasher") {
    c.strokeStyle = "#5a3a1e"; c.beginPath(); c.moveTo(x - r * 0.45, y + r * 0.5); c.lineTo(x + r * 0.25, y - r * 0.25); c.stroke();
    poly([[x - r * 0.05, y - r * 0.6], [x + r * 0.6, y - r * 0.05], [x + r * 0.35, y + r * 0.2], [x - r * 0.3, y - r * 0.35]], light);
  } else if (name === "logger") {
    c.fillStyle = "#9a6a3a"; c.beginPath(); c.ellipse(x, y, r * 0.62, r * 0.28, -0.4, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, r * 0.06); c.stroke();
    c.fillStyle = light; c.beginPath(); c.ellipse(x + r * 0.5, y - r * 0.2, r * 0.13, r * 0.22, -0.4, 0, Math.PI * 2); c.fill();
  } else {
    c.strokeStyle = light; c.beginPath(); c.arc(x, y, r * 0.55, 0, Math.PI * 2); c.stroke();
    circle(x, y, r * 0.2, light);
    c.beginPath(); c.moveTo(x - r * 0.85, y); c.lineTo(x - r * 0.35, y); c.moveTo(x + r * 0.35, y); c.lineTo(x + r * 0.85, y); c.stroke();
  }
  c.lineCap = "butt";
}
// Town hall 18 and 19 (no weapon any more). 18: a pale stone keep with blue
// trim and slate roof, a round tower at each corner and a crest with its
// guardian's mark over the door (b.guardian, or the editor's mode). 19: a
// green-roofed keep with gold trim and a wide gated barracks door (it holds
// its own troops), banners in the colour of the troops it holds.
function guardHall(b, ctx) {
  const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, lv19 = (b.level || 18) >= 19;
  const wall = lv19 ? HALL19_WALL : GUARD_WALL, trim = lv19 ? HALL19_TRIM : GUARD_TRIM, roof = lv19 ? HALL19_ROOF : GUARD_ROOF;
  plate(b);
  box(x + 0.15, y + 0.15, s - 0.3, s - 0.3, 0, 0.55, P.darkStone);
  box(x + 0.6, y + 0.6, s - 1.2, s - 1.2, 0.55, 1.75, wall);
  box(x + 0.55, y + 0.55, s - 1.1, s - 1.1, 2.3, 0.14, trim);
  // The door: a gate with bars at 19, a plain arched door at 18.
  const door = [iso(x + 1.45, y + s - 0.6, 0.55), iso(x + 2.55, y + s - 0.6, 0.55), iso(x + 2.55, y + s - 0.6, 1.6),
    iso(x + 2.0, y + s - 0.6, 1.95), iso(x + 1.45, y + s - 0.6, 1.6)];
  poly(door, lv19 ? "#2a2420" : "#4a3422");
  if (lv19) {
    c.strokeStyle = "#c8a040"; c.lineWidth = Math.max(1, U * 0.05);
    c.beginPath();
    for (const k of [1.65, 1.85, 2.05, 2.25, 2.45]) { const [ax, ay] = iso(x + k, y + s - 0.6, 0.55), [bx, by] = iso(x + k, y + s - 0.6, k < 1.8 || k > 2.3 ? 1.55 : 1.85); c.moveTo(ax, ay); c.lineTo(bx, by); }
    const [hx, hy] = iso(x + 1.45, y + s - 0.6, 1.1), [kx, ky] = iso(x + 2.55, y + s - 0.6, 1.1); c.moveTo(hx, hy); c.lineTo(kx, ky);
    c.stroke();
  }
  // Corner towers.
  for (const [px, py] of [[x + 0.45, y + 0.45], [x + s - 0.45, y + 0.45], [x + 0.45, y + s - 0.45], [x + s - 0.45, y + s - 0.45]]) {
    cylinder(px, py, 0.42, 0.55, 2.2, wall);
    cylinder(px, py, 0.46, 2.75, 0.12, trim);
    pyramid(px - 0.42, py - 0.42, 0.84, 0.84, 2.87, 0.75, roof);
  }
  pyramid(x + 0.5, y + 0.5, s - 1.0, s - 1.0, 2.44, 1.55, roof);
  // A spire, and the crest on the front gable.
  const [sx0, sy0] = iso(cx, cy, 3.9), [sx1, sy1] = iso(cx, cy, 4.9);
  c.strokeStyle = lv19 ? "#d8b048" : "#c8d0e0"; c.lineWidth = Math.max(1, U * 0.08);
  c.beginPath(); c.moveTo(sx0, sy0); c.lineTo(sx1, sy1); c.stroke();
  sphere(cx, cy, 4.95, 0.16, lv19 ? "#fff1a6" : "#ffffff", lv19 ? "#b88a10" : "#6a8ab8");
  const [mx, my] = iso(x + 2.0, y + s - 0.6, 2.05);
  const guard = b.guardian || (!lv19 && b.mode) || "";
  if (!lv19 || !b.hall_troops) {
    if (guard) guardianMark(guard, mx, my, U * 0.32); else circle(mx, my, U * 0.28, "#8a9ac8", OUTLINE);
  }
  if (lv19) {
    // Banners either side of the gate in the colour of the troops it holds.
    const troop = (b.hall_troops && b.hall_troops[0]) || b.mode || "barbarian", col = troopColor(troop);
    for (const k of [0.95, 3.05]) {
      const [ax, ay] = iso(x + k, y + s - 0.55, 2.1), w = U * 0.32, h = U * 0.75;
      poly([[ax - w / 2, ay], [ax + w / 2, ay], [ax + w / 2, ay + h], [ax, ay + h * 0.8], [ax - w / 2, ay + h]], col);
      c.fillStyle = "#c8a040"; c.fillRect(ax - w / 2 - U * 0.03, ay - U * 0.04, w + U * 0.06, U * 0.06);
    }
    const [gx, gy] = iso(x + 2.0, y + s - 0.6, 2.1);
    circle(gx, gy, U * 0.26, "#c8a040", OUTLINE);
    circle(gx, gy, U * 0.15, col);
  }
}
const SHRINE_STONE = pal("#a8a090"), SHRINE_STEP = pal("#7a7468");
const REV_BODY = pal("#3a3036"), REV_TRIM = pal("#8a2a2a"), REV_CAGE = pal("#2a2428");
const SWT_STONE = pal("#6a5a8a"), SWT_TRIM = pal("#c89a3a"), SWT_LIGHT = pal("#8a7aaa");
const SPIKY_BODY = pal("#7a6040"), SPIKY_BAND = pal("#3a3a42");
const FC_WOOD = pal("#8a5a30"), FC_RACK = pal("#5a5a62");
// A revenge tower's glow by stage (0: asleep).
const REVENGE_GLOW = ["#6a5a5e", "#d84a3a", "#ff6a2a", "#ffd040"];
Object.assign(BUILDING_ART, {
  // The guardian shrine: a round stepped dais of pale stone with four small
  // obelisks, a ring of runes in its guardian's colour and his mark on a
  // standing stone at the back. The guardian himself stands on it.
  guardian_shrine(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, guard = b.guardian || b.mode || "longshot";
    plate(b);
    cylinder(cx, cy, 1.35, 0, 0.3, SHRINE_STEP);
    cylinder(cx, cy, 1.1, 0.3, 0.3, SHRINE_STONE);
    c.lineWidth = Math.max(1, U * 0.06); c.setLineDash([U * 0.18, U * 0.1]);
    groundEllipse(cx, cy, 0.85, null, guardianColor(guard), 0.62);
    c.setLineDash([]);
    for (const [ox, oy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      const px = cx + ox * 1.05, py = cy + oy * 1.05;
      box(px - 0.15, py - 0.15, 0.3, 0.3, 0, 0.9, SHRINE_STEP);
      pyramid(px - 0.15, py - 0.15, 0.3, 0.3, 0.9, 0.3, SHRINE_STONE);
    }
    // The standing stone at the back with the mark.
    box(cx - 0.85, cy - 0.85, 0.5, 0.5, 0.6, 1.5, SHRINE_STONE);
    const [mx, my] = iso(cx - 0.35, cy - 0.35, 1.55);
    guardianMark(guard, mx, my, U * 0.26);
  },
  // The revenge tower: a black iron spire on a heavy base, a red crystal held
  // in a cage at the top. Asleep (stage 0) it is dull and three lamps round
  // its base are dark; each stage lights one more lamp and the crystal burns
  // hotter (ctx.stage); ctx.zap: it shot.
  revenge_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2;
    const k = ctx && Number.isFinite(ctx.stage) ? Math.max(0, Math.min(3, ctx.stage)) : 0, fired = !!(ctx && ctx.zap);
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.5, P.darkStone);
    taperBox(cx, cy, 0.95, 0.55, 0.5, 2.3, REV_BODY);
    for (const z of [1.1, 2.0]) cylinder(cx, cy, 0.85 - (z - 1.1) * 0.3, z, 0.1, REV_TRIM);
    // Spikes up the sides.
    for (const [ox, oy] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
      const [ax, ay] = iso(cx + ox * 0.8, cy + oy * 0.8, 1.4), [bx, by] = iso(cx + ox * 1.15, cy + oy * 1.15, 1.7);
      c.strokeStyle = "#1a1418"; c.lineWidth = Math.max(1, U * 0.08); c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke();
    }
    // The three stage lamps at the front of its base.
    for (let i = 0; i < 3; i++) {
      const [lx, ly] = iso(x + 0.8 + i * 0.7, y + s - 0.25, 0.32);
      circle(lx, ly, U * 0.11, i < k ? REVENGE_GLOW[i + 1] : "#2a2226", OUTLINE);
      if (i < k) circle(lx, ly, U * 0.2, "rgba(255, 110, 60, .3)");
    }
    // The cage and the crystal.
    const z0 = 2.8, glow = REVENGE_GLOW[k];
    if (k > 0) circle(...iso(cx, cy, z0 + 0.55), U * (0.45 + 0.12 * k + (fired ? 0.2 : 0)), `rgba(255, ${70 + 40 * k}, 40, ${0.18 + 0.08 * k})`);
    const [tx, ty] = iso(cx, cy, z0 + 1.2), [bx2, by2] = iso(cx, cy, z0 - 0.05), R = U * 0.3;
    poly([[tx, ty], [bx2 + R, (ty + by2) / 2], [bx2, by2], [bx2 - R, (ty + by2) / 2]], fired ? "#fff0c0" : glow);
    poly([[tx, ty], [bx2, (ty + by2) / 2 + R * 0.2], [bx2, by2], [bx2 - R, (ty + by2) / 2]], "rgba(255, 255, 255, .18)", null);
    c.strokeStyle = "#2a2226"; c.lineWidth = Math.max(1, U * 0.06);
    for (const a of [-0.9, 0.9]) {
      const [ax, ay] = iso(cx + Math.cos(a + 0.8) * 0.4, cy + Math.sin(a + 0.8) * 0.4, z0 - 0.1);
      c.beginPath(); c.moveTo(ax, ay); c.quadraticCurveTo(ax + (tx - ax) * 0.2, ty, tx, ty - U * 0.1); c.stroke();
    }
    if (k >= 3) flame(tx, ty - U * 0.05, U * 0.5, U * 0.16, b.id, fired);
  },
  // The super wizard tower: a tall three-tier tower of violet stone with gold
  // bands, a crown of copper prongs at the top and a big storm orb floating
  // in it; sparks run round the prongs while it fires (ctx.zap).
  super_wizard_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, fired = !!(ctx && ctx.zap), lv = b.level || 1;
    plate(b);
    box(x + 0.25, y + 0.25, s - 0.5, s - 0.5, 0, 0.45, P.darkStone);
    cylinder(cx, cy, 1.2, 0.45, 0.9, P.stone);
    cylinder(cx, cy, 0.95, 1.35, 1.2, SWT_STONE);
    cylinder(cx, cy, 1.0, 2.5, 0.14, SWT_TRIM);
    cylinder(cx, cy, 0.75, 2.64, 1.0, SWT_LIGHT);
    cylinder(cx, cy, 0.95, 3.64, 0.2, lv >= 2 ? EAGLE_GOLD : SWT_TRIM);
    // A window on the front.
    const [wx, wy] = iso(cx + 0.68, cy + 0.68, 3.1);
    circle(wx, wy, U * 0.11, fired ? "#f6e8ff" : "#c89aff", OUTLINE);
    // Prongs.
    const prongs = [];
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2 + 0.3, [ax, ay] = iso(cx + Math.cos(a) * 0.75, cy + Math.sin(a) * 0.75, 3.84);
      const [ex, ey] = iso(cx + Math.cos(a) * 0.62, cy + Math.sin(a) * 0.62, 4.75);
      prongs.push([ex, ey, Math.sin(a) + Math.cos(a)]);
    }
    const stroke = ([ex, ey], [ax, ay]) => { c.strokeStyle = "#b8743a"; c.lineWidth = Math.max(1, U * 0.08); c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke(); };
    const base = (i) => { const a = (i / 6) * Math.PI * 2 + 0.3; return iso(cx + Math.cos(a) * 0.75, cy + Math.sin(a) * 0.75, 3.84); };
    prongs.forEach((p, i) => { if (p[2] < 0) stroke(p, base(i)); });
    const [ox, oy] = iso(cx, cy, 4.6);
    circle(ox, oy, U * (fired ? 0.7 : 0.55), fired ? "rgba(220, 190, 255, .45)" : "rgba(190, 140, 255, .28)");
    const g = c.createRadialGradient(ox - U * 0.12, oy - U * 0.12, U * 0.05, ox, oy, U * 0.38);
    g.addColorStop(0, fired ? "#ffffff" : "#f1d6ff"); g.addColorStop(1, "#6a2ab0");
    c.fillStyle = g; c.beginPath(); c.arc(ox, oy, U * 0.38, 0, Math.PI * 2); c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
    prongs.forEach((p, i) => { if (p[2] >= 0) stroke(p, base(i)); });
    if (fired) {
      c.strokeStyle = "rgba(240, 225, 255, .9)"; c.lineWidth = Math.max(1, U * 0.04);
      c.beginPath();
      for (const [ex, ey] of prongs) { c.moveTo(ex, ey); c.lineTo((ex + ox) / 2 + (animFrame & 1 ? U * 0.06 : -U * 0.06), (ey + oy) / 2); c.lineTo(ox, oy); }
      c.stroke();
    }
  },
  // The spiky tower: a squat bronze drum bristling with iron spikes, a banded
  // cap and a lamp on top. Asleep its spikes are drawn in and the lamp is dark;
  // awake (ctx.awake) they stand out and the lamp glows red.
  spiky_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, awake = !!(ctx && ctx.awake), lv = b.level || 1;
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.4, P.darkStone);
    const spikes = (front) => {
      for (let row = 0; row < 3; row++) for (let i = 0; i < 10; i++) {
        const a = (i / 10) * Math.PI * 2 + row * 0.31, inFront = Math.cos(a) + Math.sin(a) > 0;
        if (inFront !== front) continue;
        const z = 0.75 + row * 0.55, r0 = 0.95 - row * 0.08, len = awake ? 0.5 : 0.18;
        const [ax, ay] = iso(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0, z), [ex, ey] = iso(cx + Math.cos(a) * (r0 + len), cy + Math.sin(a) * (r0 + len), z + 0.08);
        c.strokeStyle = "#2a2a30"; c.lineWidth = Math.max(1, U * 0.1); c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
        c.strokeStyle = "#a8acb8"; c.lineWidth = Math.max(0.6, U * 0.035); c.beginPath(); c.moveTo(ax, ay - U * 0.02); c.lineTo(ex, ey - U * 0.02); c.stroke();
      }
    };
    spikes(false);
    cylinder(cx, cy, 1.0, 0.4, 1.7, SPIKY_BODY);
    c.strokeStyle = SPIKY_BAND.left; c.lineWidth = Math.max(1, U * 0.12);       // iron bands round the front of the drum
    for (const z of [0.98, 1.53]) { const [bx, by] = iso(cx, cy, z), rx = 1.01 * TW * 0.7071; c.beginPath(); c.ellipse(bx, by, rx, rx / 2, 0, 0, Math.PI); c.stroke(); }
    spikes(true);
    cylinder(cx, cy, 0.7, 2.1, 0.25, lv >= 2 ? EAGLE_GOLD : SPIKY_BAND);
    sphere(cx, cy, 2.55, 0.25, awake ? "#ffb0a0" : "#8a8a90", awake ? "#c0201a" : "#3a3a42");
    if (awake) circle(...iso(cx, cy, 2.55), U * 0.42, "rgba(255, 70, 50, .22)");
  },
  // The firecracker tower: a wooden tower on stone legs, a turning rack of
  // red and yellow rocket tubes on top that points where it aims (ctx.aim);
  // smoke and a spark from the tubes when it fires (ctx.zap).
  firecracker_tower(b, ctx) {
    const x = b.x, y = b.y, s = b.size, cx = x + s / 2, cy = y + s / 2, fired = !!(ctx && ctx.zap);
    const [dx, dy] = pointing(ctx), qx = -dy, qy = dx;
    plate(b);
    box(x + 0.3, y + 0.3, s - 0.6, s - 0.6, 0, 0.4, P.stone);
    for (const [lx, ly] of [[0.55, 0.55], [s - 0.85, 0.55], [0.55, s - 0.85], [s - 0.85, s - 0.85]]) box(x + lx, y + ly, 0.3, 0.3, 0.4, 1.7, FC_WOOD);
    box(x + 0.35, y + 0.35, s - 0.7, s - 0.7, 2.1, 0.35, P.plank);
    cylinder(cx, cy, 0.85, 2.45, 0.3, FC_RACK);
    // Rocket tubes: two rows of three, tilted up.
    const tubes = [];
    for (const row of [0, 1]) for (const k of [-1, 0, 1]) {
      const ox = qx * k * 0.36, oy = qy * k * 0.36, z = 2.9 + row * 0.36;
      tubes.push([iso(cx + ox - dx * 0.55, cy + oy - dy * 0.55, z - 0.2), iso(cx + ox + dx * 0.75, cy + oy + dy * 0.75, z + 0.45), (row + k) & 1]);
    }
    if (dx + dy < 0) tubes.reverse();
    c.lineCap = "round";
    for (const [[ax, ay], [ex, ey], odd] of tubes) {
      c.strokeStyle = "#2a1a14"; c.lineWidth = U * 0.3; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
      c.strokeStyle = odd ? "#f0c030" : "#d83a2a"; c.lineWidth = U * 0.22; c.beginPath(); c.moveTo(ax, ay); c.lineTo(ex, ey); c.stroke();
      circle(ex, ey, U * 0.1, "#1a1010");
    }
    c.lineCap = "butt";
    if (fired) {
      const [ex, ey] = tubes[tubes.length - 1][1];
      circle(ex, ey, U * 0.35, "rgba(255, 220, 120, .7)");
      circle(ex, ey, U * 0.14, "#fff6c0");
    }
  },
});

// A small wooden barrel standing at screen (x, y), r its half-width.
function barrelShape(x, y, r) {
  c.fillStyle = "#a8743a"; c.beginPath(); c.ellipse(x, y, r, r * 1.2, 0, 0, Math.PI * 2); c.fill();
  c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
  c.strokeStyle = "#4a4c54"; c.lineWidth = Math.max(0.8, r * 0.18);
  c.beginPath(); c.moveTo(x - r * 0.95, y - r * 0.5); c.lineTo(x + r * 0.95, y - r * 0.5);
  c.moveTo(x - r * 0.95, y + r * 0.5); c.lineTo(x + r * 0.95, y + r * 0.5); c.stroke();
}
// A cartoon "angry" mark (four short bent strokes) at (x, y), about 2r across.
function angerMark(x, y, r) {
  c.strokeStyle = "#e0302a"; c.lineWidth = Math.max(0.8, r * 0.35); c.lineCap = "round";
  c.beginPath();
  for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    c.moveTo(x + dx * r * 0.25, y + dy * r); c.quadraticCurveTo(x + dx * r * 0.3, y + dy * r * 0.3, x + dx * r, y + dy * r * 0.25);
  }
  c.stroke(); c.lineCap = "butt";
}
// A four-pointed glint of radius R at screen (x, y).
function twinkle(x, y, R, color) {
  c.beginPath();
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4 - Math.PI / 2, d = i & 1 ? R * 0.3 : R;
    c.lineTo(x + Math.cos(a) * d, y + Math.sin(a) * d);
  }
  c.closePath(); c.fillStyle = color; c.fill();
}
// The builder of an armed builder's hut: a small worker in blue overalls and a
// yellow cap with a hammer. `swing` (0..1) raises the hammer; returns the top.
function builderFigure(px, py, u, swing = 0) {
  for (const d of [-1, 1]) poly([[px + d * 0.03 * u, py], [px + d * 0.09 * u, py], [px + d * 0.08 * u, py - 0.16 * u], [px + d * 0.03 * u, py - 0.16 * u]], "#2a3a6a");
  poly([[px - 0.12 * u, py - 0.14 * u], [px + 0.12 * u, py - 0.14 * u], [px + 0.1 * u, py - 0.42 * u], [px - 0.1 * u, py - 0.42 * u]], "#3a62b0");   // overalls
  c.fillStyle = "#d8b048"; c.fillRect(px - 0.06 * u, py - 0.38 * u, 0.12 * u, 0.08 * u);                  // a tool pouch
  circle(px, py - 0.52 * u, 0.1 * u, "#f2c28c", OUTLINE);                                 // face
  c.fillStyle = "#6a4a2a"; c.beginPath(); c.ellipse(px, py - 0.47 * u, 0.07 * u, 0.04 * u, 0, 0, Math.PI); c.fill();   // beard
  c.fillStyle = "#f6c632"; c.beginPath(); c.arc(px, py - 0.56 * u, 0.11 * u, Math.PI, 0); c.fill();   // the cap
  c.fillRect(px - 0.02 * u, py - 0.58 * u, 0.16 * u, 0.03 * u);
  // The hammer: from the hand, swung up and over.
  const a = -0.4 - swing * 1.6, hx = px + 0.14 * u, hy = py - 0.32 * u;
  const ex = hx + Math.cos(a) * 0.24 * u, ey = hy + Math.sin(a) * 0.24 * u;
  c.strokeStyle = "#7a5228"; c.lineWidth = Math.max(1, 0.035 * u);
  c.beginPath(); c.moveTo(hx, hy); c.lineTo(ex, ey); c.stroke();
  c.save(); c.translate(ex, ey); c.rotate(a + Math.PI / 2);
  c.fillStyle = "#8a8e98"; c.fillRect(-0.07 * u, -0.035 * u, 0.14 * u, 0.07 * u); c.restore();
  circle(hx, hy, 0.04 * u, "#f2c28c");
  return py - 0.68 * u;
}
// A cube of ice in face-on view, about 2r across (the ice block spell).
function iceCubeGlyph(x, y, r, fill, stroke) {
  const top = [[x, y - r], [x + r * 0.86, y - r * 0.5], [x, y], [x - r * 0.86, y - r * 0.5]];
  const left = [[x - r * 0.86, y - r * 0.5], [x, y], [x, y + r], [x - r * 0.86, y + r * 0.5]];
  const right = [[x, y], [x + r * 0.86, y - r * 0.5], [x + r * 0.86, y + r * 0.5], [x, y + r]];
  poly(top, "#ffffff", stroke); poly(left, fill, stroke); poly(right, "rgba(150, 200, 235, .95)", stroke);
  c.strokeStyle = "rgba(255, 255, 255, .9)"; c.lineWidth = Math.max(0.6, r * 0.09);
  c.beginPath(); c.moveTo(x - r * 0.6, y - r * 0.1); c.lineTo(x - r * 0.35, y + r * 0.35); c.stroke();
}
// The royal champion's seeking shield, face on: a blue disc with a gold rim and
// a gold star, radius R pixels, at screen (x, y). `spin` (radians) turns the star.
function shieldDisc(x, y, R, spin) {
  circle(x, y, R, "#d8b048", OUTLINE);
  circle(x, y, R * 0.8, "#2f54b0");
  c.fillStyle = "#f2d070"; c.beginPath();
  for (let i = 0; i < 10; i++) { const a = spin + (i / 10) * Math.PI * 2 - Math.PI / 2, rr = i % 2 ? R * 0.22 : R * 0.55; c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); }
  c.closePath(); c.fill();
  circle(x - R * 0.35, y - R * 0.35, R * 0.15, "rgba(255, 255, 255, .35)");
}
// The end of a log, radius R pixels: bark, the pale wood and its rings (`spin` turns a crack).
function logEnd(x, y, R, spin) {
  circle(x, y, R, "#5a3a1e", OUTLINE);
  circle(x, y, R * 0.78, "#d8b078");
  c.strokeStyle = "#a8804a"; c.lineWidth = Math.max(0.5, R * 0.08);
  c.beginPath(); c.arc(x, y, R * 0.5, 0, Math.PI * 2); c.stroke();
  c.beginPath(); c.moveTo(x, y); c.lineTo(x + Math.cos(spin) * R * 0.7, y + Math.sin(spin) * R * 0.7); c.stroke();
}

// A ball shaded from light (top left) to dark, radius R pixels, at screen (x, y).
function sphere2(x, y, R, light, dark) {
  const g = c.createRadialGradient(x - R * 0.35, y - R * 0.4, R * 0.1, x, y, R);
  g.addColorStop(0, light); g.addColorStop(1, dark);
  c.beginPath(); c.arc(x, y, R, 0, Math.PI * 2); c.fillStyle = g; c.fill();
  c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
}

// A boulder centered on (x, y), radius R pixels: a lumpy gray rock with a crack.
function boulderShape(x, y, R) {
  c.beginPath();
  for (let i = 0; i < 9; i++) {
    const a = (i / 9) * Math.PI * 2, rr = R * (0.88 + 0.12 * Math.sin(i * 2.7));
    c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr * 0.92);
  }
  c.closePath();
  const g = c.createRadialGradient(x - R * 0.35, y - R * 0.4, R * 0.1, x, y, R);
  g.addColorStop(0, "#b8b2a6"); g.addColorStop(1, "#5a554e");
  c.fillStyle = g; c.fill(); c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.025); c.stroke();
  c.strokeStyle = "rgba(40, 36, 30, .6)"; c.lineWidth = Math.max(0.6, R * 0.1);
  c.beginPath(); c.moveTo(x - R * 0.2, y - R * 0.5); c.lineTo(x + R * 0.05, y - R * 0.1); c.lineTo(x - R * 0.1, y + R * 0.3); c.stroke();
}

// A golem (k = 1) or a golemite (smaller): boulders, moss and two glowing eyes.
function rockGiant(px, py, u, k) {
  const q = u * k;
  circle(px - 0.24 * q, py - 0.14 * q, 0.15 * q, "#7d7568", OUTLINE);
  circle(px + 0.24 * q, py - 0.14 * q, 0.15 * q, "#7d7568", OUTLINE);
  circle(px - 0.5 * q, py - 0.5 * q, 0.2 * q, "#857d6f", OUTLINE);
  circle(px + 0.5 * q, py - 0.5 * q, 0.2 * q, "#857d6f", OUTLINE);
  circle(px, py - 0.58 * q, 0.42 * q, "#9a9283", OUTLINE);
  c.fillStyle = "#6a9a3a";
  c.beginPath(); c.ellipse(px - 0.12 * q, py - 0.86 * q, 0.16 * q, 0.07 * q, -0.3, 0, Math.PI * 2); c.fill();
  c.beginPath(); c.ellipse(px + 0.5 * q, py - 0.64 * q, 0.1 * q, 0.05 * q, 0.2, 0, Math.PI * 2); c.fill();
  circle(px, py - 1.0 * q, 0.17 * q, "#a8a091", OUTLINE);
  circle(px - 0.06 * q, py - 1.0 * q, 0.035 * q, "#7fe6ff"); circle(px + 0.06 * q, py - 1.0 * q, 0.035 * q, "#7fe6ff");
  return py - 1.2 * q;
}
// A skeleton: skull, ribs and a little sword. `aura`: a glow behind it;
// `band`: a scarf (the base's own skeletons, out of a trap).
function boneMan(px, py, u, aura, band = null) {
  if (aura) circle(px, py - 0.32 * u, 0.28 * u, aura);
  c.strokeStyle = "#e9e4d4"; c.lineWidth = Math.max(1, 0.045 * u);
  c.beginPath();
  c.moveTo(px - 0.06 * u, py); c.lineTo(px - 0.03 * u, py - 0.18 * u);               // legs
  c.moveTo(px + 0.06 * u, py); c.lineTo(px + 0.03 * u, py - 0.18 * u);
  c.moveTo(px, py - 0.18 * u); c.lineTo(px, py - 0.42 * u);                         // spine
  for (const yy of [0.26, 0.33, 0.4]) { c.moveTo(px - 0.09 * u, py - yy * u); c.lineTo(px + 0.09 * u, py - yy * u); }
  c.stroke();
  c.strokeStyle = "#b8bcc6"; c.lineWidth = Math.max(1, 0.04 * u);                    // the sword
  c.beginPath(); c.moveTo(px + 0.12 * u, py - 0.3 * u); c.lineTo(px + 0.26 * u, py - 0.52 * u); c.stroke();
  if (band) { c.fillStyle = band; c.fillRect(px - 0.1 * u, py - 0.46 * u, 0.2 * u, 0.04 * u); }
  circle(px, py - 0.52 * u, 0.12 * u, "#f2eee2", OUTLINE);
  circle(px - 0.045 * u, py - 0.53 * u, 0.03 * u, "#222"); circle(px + 0.045 * u, py - 0.53 * u, 0.03 * u, "#222");
  return py - 0.64 * u;
}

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
  invisibility_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#eef0ff", "#4a5ab8");
    veilGlyph(px, cy, R * 0.66, "#c8d0ff", "#1d2466");
    return cy - R;
  },
  lightning_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    const g = c.createRadialGradient(px - R * 0.3, cy - R * 0.4, R * 0.1, px, cy, R);
    g.addColorStop(0, "#5f7ae0"); g.addColorStop(1, "#1f2a6b");
    c.beginPath(); c.arc(px, cy, R, 0, Math.PI * 2); c.fillStyle = g; c.fill();
    c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
    boltGlyph(px, cy, R * 0.82, "#fff6a8", "#f6c632");
    return cy - R;
  },
  healing_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#fff6b8", "#dd9a12");
    plusGlyph(px, cy, R * 0.62, "#ffffff", "#c97f08");
    return cy - R;
  },
  rage_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#e2a6ff", "#5f1c9c");
    chevronGlyph(px, cy, R * 0.66, "#ffe3ff", "#3d0f66");
    return cy - R;
  },
  poison_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#e6ffb0", "#4f7a1a");
    dropGlyph(px, cy, R * 0.66, "#6a2a9a", "#2a0f40");
    return cy - R;
  },
  earthquake_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#f2d6a8", "#6b4520");
    crackGlyph(px, cy, R * 0.8, "#2a1a0e");
    return cy - R;
  },
  jump_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#d4ffb8", "#2f8a2a");
    arrowGlyph(px, cy, R * 0.7, "#ffffff", "#1d5a1a");
    return cy - R;
  },
  freeze_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#f2fdff", "#3a8fd0");
    flakeGlyph(px, cy, R * 0.72, "#ffffff");
    return cy - R;
  },
  haste_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#ffd6ef", "#b0307a");
    speedGlyph(px, cy, R * 0.7, "#fff4b0", "#6a1240");
    return cy - R;
  },
  skeleton_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#d8d6e6", "#2e2c40");
    skullGlyph(px, cy, R * 0.62);
    return cy - R;
  },
  clone_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#d8fcff", "#16707c");
    cloneGlyph(px, cy, R * 0.7, "#ffffff", "#0f4a52");
    return cy - R;
  },
  bat_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#e2ccff", "#2c1446");
    batGlyph(px, cy, R * 0.8, "#1a0d2a");
    return cy - R;
  },
  recall_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#fff0c0", "#b06a10");
    recallGlyph(px, cy, R * 0.72, "#ffffff", "#6a3a08");
    return cy - R;
  },
  overgrowth_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#d8f8b0", "#2a6a1a");
    vineGlyph(px, cy, R * 0.75, "#eaffd0", "#1d4a12");
    return cy - R;
  },
  ice_block_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#e8f8ff", "#2a6aa8");
    iceCubeGlyph(px, cy, R * 0.62, "#bfe6ff", "rgba(20, 60, 110, .8)");
    return cy - R;
  },
  revive_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#fff8d8", "#c8901a");
    wingGlyph(px, cy, R * 0.7, "#ffffff", "#9a6a08");
    return cy - R;
  },
  totem_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#ffe8b8", "#8a5a1a");
    totemGlyph(px, cy, R * 0.75, "#fff4dc", "#4a2a08");
    return cy - R;
  },
  angry_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#ffc8a0", "#b8301a");
    angerGlyph(px, cy, R * 0.7, "#fff0e0", "#5a0a00");
    return cy - R;
  },
  heroic_spell(px, py, u) {
    const cy = py - 0.42 * u, R = 0.36 * u;
    spellOrb(px, cy, R, "#fff0b8", "#b87a10");
    heroGlyph(px, cy, R * 0.75, "#fff8e0", "#5a3a00");
    return cy - R;
  },
};
// An arrow curling round and back up (recall), about 2r across.
function recallGlyph(x, y, r, fill, stroke) {
  const cap = c.lineCap;
  c.lineCap = "round";
  for (const [w, col] of [[0.42, stroke], [0.26, fill]]) {
    if (!col) continue;
    c.strokeStyle = col; c.lineWidth = Math.max(1, r * w);
    c.beginPath(); c.arc(x, y + r * 0.1, r * 0.62, Math.PI * 0.15, Math.PI * 1.45); c.stroke();
  }
  c.lineCap = cap;
  // The head, pointing up at the top end of the curl.
  const hx = x + Math.cos(Math.PI * 1.45) * r * 0.62, hy = y + r * 0.1 + Math.sin(Math.PI * 1.45) * r * 0.62;
  poly([[hx + r * 0.42, hy + r * 0.02], [hx - r * 0.08, hy - r * 0.34], [hx - r * 0.1, hy + r * 0.36]], fill, stroke);
}
// A curling sprout with two leaves (overgrowth), about 2r tall.
function vineGlyph(x, y, r, fill, stroke) {
  c.strokeStyle = fill; c.lineWidth = Math.max(1, r * 0.18); c.lineCap = "round";
  c.beginPath(); c.moveTo(x, y + r); c.quadraticCurveTo(x - r * 0.5, y + r * 0.1, x, y - r * 0.3);
  c.quadraticCurveTo(x + r * 0.45, y - r * 0.75, x + r * 0.05, y - r); c.stroke(); c.lineCap = "butt";
  for (const [lx, ly, a] of [[-0.45, 0.2, -0.6], [0.42, -0.25, 0.5]]) {
    c.beginPath(); c.ellipse(x + lx * r, y + ly * r, r * 0.42, r * 0.2, a, 0, Math.PI * 2);
    c.fillStyle = fill; c.fill();
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.08); c.stroke(); }
  }
}
// Two figures, one behind the other (clone), about 2r across.
function cloneGlyph(x, y, r, fill, stroke) {
  const man = (ox, oy, k, col) => {
    c.beginPath(); c.arc(x + ox * r, y + (oy - 0.45) * r, 0.28 * r * k, 0, Math.PI * 2);
    c.moveTo(x + (ox - 0.42 * k) * r, y + (oy + 0.75) * r);
    c.quadraticCurveTo(x + ox * r, y + (oy - 0.35) * r, x + (ox + 0.42 * k) * r, y + (oy + 0.75) * r);
    c.closePath(); c.fillStyle = col; c.fill();
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.08); c.stroke(); }
  };
  man(0.32, -0.12, 0.9, "rgba(255, 255, 255, .55)");
  man(-0.18, 0.08, 1, fill);
}
// A bat with its wings spread, about 2r across.
function batGlyph(x, y, r, fill) {
  c.beginPath();
  for (const [dx, dy] of [[0, -0.15], [0.12, -0.42], [0.2, -0.2], [0.55, -0.45], [1, -0.25], [0.8, 0.05], [0.62, 0.02],
                          [0.5, 0.3], [0.3, 0.12], [0.12, 0.42], [0, 0.25], [-0.12, 0.42], [-0.3, 0.12], [-0.5, 0.3],
                          [-0.62, 0.02], [-0.8, 0.05], [-1, -0.25], [-0.55, -0.45], [-0.2, -0.2], [-0.12, -0.42]])
    c.lineTo(x + dx * r, y + dy * r);
  c.closePath(); c.fillStyle = fill; c.fill();
}
function spellOrb(x, y, R, light, dark) {
  const g = c.createRadialGradient(x - R * 0.3, y - R * 0.4, R * 0.1, x, y, R);
  g.addColorStop(0, light); g.addColorStop(1, dark);
  c.beginPath(); c.arc(x, y, R, 0, Math.PI * 2); c.fillStyle = g; c.fill();
  c.strokeStyle = OUTLINE; c.lineWidth = Math.max(0.6, U * 0.03); c.stroke();
}
// A plus sign centered on (x, y), 2r across: healing.
function plusGlyph(x, y, r, fill, stroke) {
  const a = r * 0.34;
  c.beginPath();
  for (const [dx, dy] of [[-a, -r], [a, -r], [a, -a], [r, -a], [r, a], [a, a], [a, r], [-a, r], [-a, a], [-r, a], [-r, -a], [-a, -a]])
    c.lineTo(x + dx, y + dy);
  c.closePath(); c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.12); c.lineJoin = "round"; c.stroke(); }
}
// Two chevrons pointing up, 2r tall: a boost (rage).
function chevronGlyph(x, y, r, fill, stroke) {
  for (const oy of [-0.45, 0.4]) {
    c.beginPath();
    for (const [dx, dy] of [[-0.9, 0.3], [0, -0.55], [0.9, 0.3], [0.9, 0.75], [0, -0.1], [-0.9, 0.75]])
      c.lineTo(x + dx * r, y + (dy + oy) * r);
    c.closePath(); c.fillStyle = fill; c.fill();
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.1); c.lineJoin = "round"; c.stroke(); }
  }
}
// A drop (poison), 2r tall.
function dropGlyph(x, y, r, fill, stroke) {
  c.beginPath(); c.moveTo(x, y - r);
  c.quadraticCurveTo(x + r * 0.75, y + r * 0.05, x + r * 0.6, y + r * 0.45);
  c.arc(x, y + r * 0.4, r * 0.6, 0.1, Math.PI - 0.1);
  c.quadraticCurveTo(x - r * 0.75, y + r * 0.05, x, y - r);
  c.closePath(); c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.1); c.stroke(); }
}
// A crack in the ground (earthquake), about 2r tall.
function crackGlyph(x, y, r, color) {
  c.strokeStyle = color; c.lineWidth = Math.max(1, r * 0.2); c.lineJoin = "round"; c.lineCap = "round";
  c.beginPath(); c.moveTo(x - r * 0.15, y - r); c.lineTo(x + r * 0.2, y - r * 0.35); c.lineTo(x - r * 0.25, y + r * 0.1);
  c.lineTo(x + r * 0.15, y + r * 0.55); c.lineTo(x - r * 0.05, y + r); c.stroke();
  c.lineWidth = Math.max(1, r * 0.12);
  c.beginPath(); c.moveTo(x + r * 0.2, y - r * 0.35); c.lineTo(x + r * 0.62, y - r * 0.2); c.stroke();
  c.lineCap = "butt";
}
// An arrow up over a bar (jump), 2r tall.
function arrowGlyph(x, y, r, fill, stroke) {
  c.beginPath();
  for (const [dx, dy] of [[0, -1], [0.75, -0.2], [0.3, -0.2], [0.3, 0.45], [-0.3, 0.45], [-0.3, -0.2], [-0.75, -0.2]])
    c.lineTo(x + dx * r, y + dy * r);
  c.closePath(); c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.1); c.lineJoin = "round"; c.stroke(); }
  c.fillRect(x - r * 0.75, y + r * 0.62, r * 1.5, r * 0.25);
}
// A six-armed snowflake (freeze), 2r across.
function flakeGlyph(x, y, r, color) {
  c.strokeStyle = color; c.lineWidth = Math.max(1, r * 0.16); c.lineCap = "round";
  c.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3 + Math.PI / 2, ex = x + Math.cos(a) * r, ey = y + Math.sin(a) * r;
    c.moveTo(x, y); c.lineTo(ex, ey);
    const mx = x + Math.cos(a) * r * 0.55, my = y + Math.sin(a) * r * 0.55;
    for (const s of [-1, 1]) { c.moveTo(mx, my); c.lineTo(mx + Math.cos(a + s * 0.8) * r * 0.32, my + Math.sin(a + s * 0.8) * r * 0.32); }
  }
  c.stroke(); c.lineCap = "butt";
}
// Speed lines and a chevron pointing right (haste), 2r across.
function speedGlyph(x, y, r, fill, stroke) {
  c.beginPath();
  for (const [dx, dy] of [[-0.1, -0.8], [0.85, 0], [-0.1, 0.8], [-0.1, 0.35], [0.3, 0], [-0.1, -0.35]]) c.lineTo(x + dx * r, y + dy * r);
  c.closePath(); c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.1); c.lineJoin = "round"; c.stroke(); }
  c.strokeStyle = fill; c.lineWidth = Math.max(1, r * 0.14); c.lineCap = "round";
  c.beginPath();
  for (const dy of [-0.45, 0, 0.45]) { c.moveTo(x - r * 0.95, y + dy * r); c.lineTo(x - r * 0.45, y + dy * r); }
  c.stroke(); c.lineCap = "butt";
}
// A small skull (skeleton spell), 2r across.
function skullGlyph(x, y, r) {
  circle(x, y - r * 0.15, r * 0.8, "#f2eee2");
  c.fillStyle = "#f2eee2"; c.fillRect(x - r * 0.4, y + r * 0.3, r * 0.8, r * 0.5);
  circle(x - r * 0.32, y - r * 0.15, r * 0.22, "#1d1b28"); circle(x + r * 0.32, y - r * 0.15, r * 0.22, "#1d1b28");
  c.fillStyle = "#1d1b28"; c.fillRect(x - r * 0.05, y + r * 0.35, r * 0.1, r * 0.4);
}
// The mark of a spell, for the ground where it was dropped.
// An eye half behind a veil: the invisibility spell.
function veilGlyph(x, y, r, fill, stroke) {
  c.beginPath();
  c.moveTo(x - r, y); c.quadraticCurveTo(x, y - r * 0.95, x + r, y); c.quadraticCurveTo(x, y + r * 0.95, x - r, y); c.closePath();
  c.fillStyle = fill; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.8, r * 0.12); c.stroke(); }
  circle(x, y, r * 0.32, stroke || "#2a2f6a");
  // The veil: wavy lines over the lower half.
  c.strokeStyle = "rgba(255, 255, 255, .85)"; c.lineWidth = Math.max(0.8, r * 0.12);
  for (const k of [0.15, 0.45]) {
    c.beginPath(); c.moveTo(x - r * 0.9, y + r * k);
    c.quadraticCurveTo(x - r * 0.45, y + r * (k - 0.25), x, y + r * k);
    c.quadraticCurveTo(x + r * 0.45, y + r * (k + 0.25), x + r * 0.9, y + r * k); c.stroke();
  }
}
// Two wings spread from a small heart (revive), about 2r across.
function wingGlyph(x, y, r, fill, stroke) {
  for (const d of [-1, 1]) {
    c.beginPath(); c.moveTo(x + d * r * 0.12, y + r * 0.1);
    c.quadraticCurveTo(x + d * r * 0.5, y - r * 0.9, x + d * r, y - r * 0.55);
    c.quadraticCurveTo(x + d * r * 0.8, y - r * 0.2, x + d * r * 0.9, y - r * 0.05);
    c.quadraticCurveTo(x + d * r * 0.55, y + r * 0.05, x + d * r * 0.7, y + r * 0.3);
    c.quadraticCurveTo(x + d * r * 0.4, y + r * 0.4, x + d * r * 0.12, y + r * 0.1);
    c.closePath(); c.fillStyle = fill; c.fill();
    if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.08); c.stroke(); }
  }
  c.beginPath(); c.moveTo(x, y + r * 0.85);
  c.bezierCurveTo(x - r * 0.5, y + r * 0.45, x - r * 0.3, y + r * 0.05, x, y + r * 0.3);
  c.bezierCurveTo(x + r * 0.3, y + r * 0.05, x + r * 0.5, y + r * 0.45, x, y + r * 0.85);
  c.fillStyle = "#ff7a6a"; c.fill();
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = Math.max(0.5, r * 0.08); c.stroke(); }
}
// A carved pole with horns and two eyes (a totem), about 2r tall.
function totemGlyph(x, y, r, fill, stroke) {
  poly([[x - r * 0.32, y + r], [x + r * 0.32, y + r], [x + r * 0.32, y - r * 0.55], [x - r * 0.32, y - r * 0.55]], fill, stroke);
  for (const d of [-1, 1]) poly([[x + d * r * 0.3, y - r * 0.5], [x + d * r * 0.8, y - r], [x + d * r * 0.36, y - r * 0.28]], fill, stroke);
  const eye = stroke || "#000";
  circle(x - r * 0.14, y - r * 0.2, r * 0.1, eye); circle(x + r * 0.14, y - r * 0.2, r * 0.1, eye);
  c.fillStyle = eye; c.fillRect(x - r * 0.18, y + r * 0.15, r * 0.36, r * 0.1);
}
// A shield with a sword up behind it (heroic), about 2r across.
function heroGlyph(x, y, r, fill, stroke) {
  c.strokeStyle = stroke || fill; c.lineWidth = Math.max(1, r * 0.22); c.lineCap = "round";
  c.beginPath(); c.moveTo(x, y - r); c.lineTo(x, y + r * 0.2); c.moveTo(x - r * 0.4, y - r * 0.55); c.lineTo(x + r * 0.4, y - r * 0.55); c.stroke();
  c.strokeStyle = fill; c.lineWidth = Math.max(0.8, r * 0.1);
  c.beginPath(); c.moveTo(x, y - r); c.lineTo(x, y + r * 0.2); c.stroke(); c.lineCap = "butt";
  poly([[x - r * 0.6, y - r * 0.25], [x + r * 0.6, y - r * 0.25], [x + r * 0.55, y + r * 0.35], [x, y + r], [x - r * 0.55, y + r * 0.35]], fill, stroke);
  star(x, y + r * 0.2, r * 0.25, true);
}
// Two slanted brows over a scowl with puffs of steam (angry), about 2r across.
function angerGlyph(x, y, r, fill, stroke) {
  c.lineCap = "round";
  for (const [w, col] of [[0.34, stroke], [0.2, fill]]) {
    if (!col) continue;
    c.strokeStyle = col; c.lineWidth = Math.max(1, r * w);
    c.beginPath();
    c.moveTo(x - r * 0.75, y - r * 0.45); c.lineTo(x - r * 0.15, y - r * 0.1);
    c.moveTo(x + r * 0.75, y - r * 0.45); c.lineTo(x + r * 0.15, y - r * 0.1);
    c.moveTo(x - r * 0.45, y + r * 0.6); c.quadraticCurveTo(x, y + r * 0.25, x + r * 0.45, y + r * 0.6);
    c.stroke();
  }
  c.lineCap = "butt";
  const eye = stroke || fill;
  circle(x - r * 0.4, y + r * 0.12, r * 0.13, eye); circle(x + r * 0.4, y + r * 0.12, r * 0.13, eye);
}
function spellGlyph(name, x, y, r, fill, stroke) {
  if (name === "healing_spell") plusGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "rage_spell") chevronGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "poison_spell") dropGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "earthquake_spell") crackGlyph(x, y, r * 0.9, fill);
  else if (name === "jump_spell") arrowGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "freeze_spell") flakeGlyph(x, y, r * 0.85, fill);
  else if (name === "haste_spell") speedGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "skeleton_spell") skullGlyph(x, y, r * 0.7);
  else if (name === "clone_spell") cloneGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "bat_spell") batGlyph(x, y, r * 0.9, fill);
  else if (name === "invisibility_spell") veilGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "overgrowth_spell") vineGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "recall_spell") recallGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "ice_block_spell") iceCubeGlyph(x, y, r * 0.8, fill, stroke);
  else if (name === "revive_spell") wingGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "angry_spell") angerGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "totem_spell") totemGlyph(x, y, r * 0.85, fill, stroke);
  else if (name === "heroic_spell") heroGlyph(x, y, r * 0.85, fill, stroke);
  else boltGlyph(x, y, r, fill, stroke);
}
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
  // Size the figure so it fills the icon, whichever of its height and width is the limit.
  const [tall, wide] = spell ? [0.8, 0.75] : TROOP_SIZE[name] || [0.78, 0.7];
  const u = Math.min((cv.height * 0.94) / tall, (cv.width * 0.98) / wide);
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
