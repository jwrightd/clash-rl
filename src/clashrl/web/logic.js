// Pure logic for the base editor: layout parsing and validation, and the
// homography that maps map tiles onto a screenshot. No DOM access, so it also
// runs under node (tests load it with `require`).
//
// A layout item is {name, x, y, level}; x, y is the footprint's top-left tile.
// `catalog` maps a building name to {size, category, max_level}.

// ---------------------------------------------------------------- homography
// Solve A x = b (n x n) by Gaussian elimination with partial pivoting.
function solveLinear(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / M[col][col];
      if (f !== 0) for (let k = col; k <= n; k++) M[r][k] -= f * M[col][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

// 3x3 projective map (row-major, 9 numbers, last = 1) taking each src[i] to
// dst[i]. src and dst are four [x, y] points. Returns null if degenerate.
function homography(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const h = solveLinear(A, b);
  return h && h.every(Number.isFinite) ? [...h, 1] : null;
}
function applyH(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}
function invertH(H) {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d]
    .map((v) => v / det);
}

const CORNER_NAMES = ["top", "right", "bottom", "left"];
// Tile corners the four screenshot corners stand for, in CORNER_NAMES order.
const cornerTiles = (n) => [[0, 0], [n, 0], [n, n], [0, n]];
// Homography tile -> image pixel from {top, right, bottom, left} pixel positions.
function mapHomography(corners, n) {
  const dst = CORNER_NAMES.map((k) => corners[k]);
  if (dst.some((p) => !p)) return null;
  return homography(cornerTiles(n), dst);
}

// ---------------------------------------------------------------- layouts
const sizeOf = (it, catalog) => (catalog[it.name] ? catalog[it.name].size : 1);

// Accepts a layout list, or a screenshot label / any object with a `layout`
// list. Returns {layout, image, corners}; throws an Error on anything else.
function parseLayoutJSON(data) {
  let list = data, image = null, corners = null;
  if (data && !Array.isArray(data) && typeof data === "object") {
    list = data.layout;
    if (typeof data.image === "string") image = data.image;
    const cs = data.corners;
    if (cs && CORNER_NAMES.every((k) => Array.isArray(cs[k]) && cs[k].length === 2 && cs[k].every(Number.isFinite))) {
      corners = {};
      for (const k of CORNER_NAMES) corners[k] = [cs[k][0], cs[k][1]];
    }
  }
  if (!Array.isArray(list)) throw new Error("expected a layout list or an object with a \"layout\" list");
  const layout = list.map((d, i) => {
    if (!d || typeof d.name !== "string" || !Number.isFinite(d.x) || !Number.isFinite(d.y))
      throw new Error(`entry ${i} needs "name", "x" and "y"`);
    const level = Number.isFinite(d.level) ? Math.round(d.level) : 1;
    return { name: d.name, x: Math.round(d.x), y: Math.round(d.y), level };
  });
  return { layout, image, corners };
}

// Exactly the shared layout format: a list of {name, x, y, level}.
function serializeLayout(items) {
  return items.map((it) => ({ name: it.name, x: it.x, y: it.y, level: it.level }));
}

// The shared screenshot-label format. Corners are image pixels, rounded to 0.1.
function makeLabel(image, corners, items) {
  const out = {};
  for (const k of CORNER_NAMES) out[k] = corners[k].map((v) => Math.round(v * 10) / 10);
  return { image, corners: out, layout: serializeLayout(items) };
}

function countByName(items) {
  const n = {};
  for (const it of items) n[it.name] = (n[it.name] || 0) + 1;
  return n;
}

// Check a layout. `caps` is {name: max count} for the chosen town hall level,
// or null when caps are unknown. Returns {issues, bad, counts}: each issue is
// {kind, severity: "error" | "warning", msg, idx: [item indices]}, and `bad`
// maps an item index to the worst severity that touches it.
function validateLayout(items, catalog, caps, n, capLabel = "") {
  const issues = [], bad = new Map();
  const add = (kind, severity, msg, idx) => {
    issues.push({ kind, severity, msg, idx });
    for (const i of idx) if (severity === "error" || !bad.has(i)) bad.set(i, severity);
  };
  const at = (it) => `(${it.x}, ${it.y})`;
  const nice = (s) => String(s).replace(/_/g, " ");

  const occ = new Int32Array(n * n).fill(-1), pairs = new Set();
  items.forEach((it, i) => {
    const info = catalog[it.name], s = sizeOf(it, catalog);
    if (!info) add("unknown", "warning", `${nice(it.name)} at ${at(it)} is not in the simulator's catalog`, [i]);
    else if (it.level < 1 || it.level > info.max_level)
      add("level", "warning", `${nice(it.name)} at ${at(it)} has level ${it.level} (the catalog has 1-${info.max_level})`, [i]);
    if (it.x < 0 || it.y < 0 || it.x + s > n || it.y + s > n)
      add("bounds", "error", `${nice(it.name)} at ${at(it)} is off the map`, [i]);
    for (let x = Math.max(0, it.x); x < Math.min(n, it.x + s); x++)
      for (let y = Math.max(0, it.y); y < Math.min(n, it.y + s); y++) {
        const j = occ[x * n + y];
        if (j === -1) { occ[x * n + y] = i; continue; }
        const key = j * items.length + i;
        if (pairs.has(key)) continue;
        pairs.add(key);
        add("overlap", "error", `${nice(it.name)} at ${at(it)} overlaps ${nice(items[j].name)} at ${at(items[j])}`, [j, i]);
      }
  });

  const counts = countByName(items);
  if (caps) {
    const where = capLabel ? ` at ${capLabel}` : "";
    for (const name of Object.keys(counts)) {
      const cap = caps[name], have = counts[name];
      if (cap !== undefined && have <= cap) continue;
      // The extra ones (in placement order) are the ones flagged.
      const idx = [];
      items.forEach((it, i) => { if (it.name === name) idx.push(i); });
      if (cap === undefined) add("cap", "warning", `${nice(name)} has no cap${where} (not available?)`, idx);
      else add("cap", "warning", `${nice(name)}: ${have} placed, cap is ${cap}${where}`, idx.slice(cap));
    }
  }
  if (items.length && catalog.town_hall && !caps) {
    const th = counts.town_hall || 0;
    if (th > 1) {
      const idx = [];
      items.forEach((it, i) => { if (it.name === "town_hall") idx.push(i); });
      add("cap", "warning", `town hall: ${th} placed, a base has one`, idx.slice(1));
    }
  }
  if (items.length && catalog.town_hall && !counts.town_hall)
    add("missing", "warning", "no town hall placed", []);
  return { issues, bad, counts };
}

// Tiles on the straight line between two tiles (inclusive): drag-painting walls.
function lineTiles(x0, y0, x1, y1) {
  const out = [], dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  let err = dx - dy, x = x0, y = y0;
  for (;;) {
    out.push([x, y]);
    if (x === x1 && y === y1) break;
    const e2 = 2 * err;
    // Step one axis at a time so a painted wall has no diagonal gaps.
    if (e2 > -dy) { err -= dy; x += sx; } else { err += dx; y += sy; }
  }
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { solveLinear, homography, applyH, invertH, mapHomography, cornerTiles, CORNER_NAMES,
    sizeOf, parseLayoutJSON, serializeLayout, makeLabel, countByName, validateLayout, lineTiles };
}
