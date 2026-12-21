// Pure logic for the base editor: layout parsing and validation, and the
// homography that maps map tiles onto a screenshot. No DOM access, so it also
// runs under node (tests load it with `require`).
//
// A layout item is {name, x, y, level}; x, y is the footprint's top-left tile.
// Two optional keys ride along when they are set: `facing` (air sweeper: 0..7
// in steps of 45 degrees, 0 = +x, 2 = +y) and `troops` (clan castle: the
// defending troops inside; hero hall: the heroes that defend it, where an
// empty list means none). `catalog` maps a building name to
// {size, category, max_level}.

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
    const item = { name: d.name, x: Math.round(d.x), y: Math.round(d.y), level };
    if (d.facing != null) {
      if (!Number.isFinite(d.facing)) throw new Error(`entry ${i} (${d.name}): "facing" must be a number 0..7`);
      item.facing = Math.round(d.facing);
    }
    if (d.troops != null) {
      if (!Array.isArray(d.troops)) throw new Error(`entry ${i} (${d.name}): "troops" must be a list`);
      item.troops = JSON.parse(JSON.stringify(d.troops));   // kept as written; checked by optionIssues
    }
    if (d.mode != null) {
      if (typeof d.mode !== "string") throw new Error(`entry ${i} (${d.name}): "mode" must be a string`);
      item.mode = d.mode;   // x-bow, skeleton trap: kept as written; the simulator checks it
    }
    return item;
  });
  return { layout, image, corners };
}

// Does an item's `troops` say something? A non-empty list does; an empty one
// only on a hero hall (no defending heroes, instead of the usual ones).
const troopsSet = (it) => Array.isArray(it.troops) && (it.troops.length > 0 || it.name === "hero_hall");

// Exactly the shared layout format: a list of {name, x, y, level}, plus
// `facing`, `troops` and `mode` on the entries that have them set (the same rule as
// clashrl.layouts.to_json, except that a hero hall keeps an empty list).
function serializeLayout(items) {
  return items.map((it) => {
    const d = { name: it.name, x: it.x, y: it.y, level: it.level };
    if (Number.isFinite(it.facing)) d.facing = it.facing;
    if (troopsSet(it)) d.troops = JSON.parse(JSON.stringify(it.troops));
    if (typeof it.mode === "string") d.mode = it.mode;
    return d;
  });
}

// ---------------------------------------------------------------- facing and troops
// Radians of a facing step (0 = +x, 2 = +y), like the simulator reads it.
const facingAngle = (facing) => ((((Math.round(facing) % 8) + 8) % 8) * Math.PI) / 4;

// Where a sweeper without a `facing` points: away from the middle of the base
// (the mean center of everything that is not a wall, a trap or a hero banner), to the nearest
// of the eight directions (`step` 2: of the four, for a firespitter). The same rule as clashrl.world.World.
function autoFacing(items, catalog, index, step = 1) {
  let n = 0, mx = 0, my = 0;
  for (const it of items) {
    const info = catalog[it.name];
    if (!info || info.category === "wall" || info.category === "trap" || info.category === "banner") continue;
    mx += it.x + info.size / 2; my += it.y + info.size / 2; n++;
  }
  const me = items[index], info = me && catalog[me.name];
  if (!n || !info) return 0;
  const k = Math.round(Math.atan2(me.y + info.size / 2 - my / n, me.x + info.size / 2 - mx / n) / ((step * Math.PI) / 4)) * step;
  return ((k % 8) + 8) % 8;
}

// One entry of a `troops` list as [name, level or null]: a name, a
// [name, level] pair or a {name, level} object. null if it is none of these.
function readTroop(item) {
  const lv = (v) => (v == null ? null : Number(v));
  if (typeof item === "string") return [item, null];
  if (Array.isArray(item)) return item.length === 2 && typeof item[0] === "string" ? [item[0], lv(item[1])] : null;
  if (item && typeof item === "object" && typeof item.name === "string") return [item.name, lv(item.level)];
  return null;
}

// A `troops` list as text: "3x archer:5, wizard" (the level after a colon;
// a run of equal entries is written once with a count). `none` = an empty list.
function formatTroops(troops) {
  if (!Array.isArray(troops)) return "";
  if (!troops.length) return "none";
  const out = [];
  for (const item of troops) {
    const t = readTroop(item);
    const text = t ? t[0] + (t[1] == null ? "" : `:${t[1]}`) : JSON.stringify(item);
    const last = out[out.length - 1];
    if (last && last.text === text) last.n++; else out.push({ text, n: 1 });
  }
  return out.map((g) => (g.n > 1 ? `${g.n}x ${g.text}` : g.text)).join(", ");
}

// The reverse: {troops} (null = nothing written, [] = "none") or {error}.
// Entries are separated by commas; each is `name`, `name:level` or `3x name:level`.
// Names may be written with spaces. An entry without a level is a plain name
// in the list, one with a level a [name, level] pair.
function parseTroops(text) {
  const src = String(text).trim();
  if (!src) return { troops: null };
  if (/^(none|-|\[\s*\])$/i.test(src)) return { troops: [] };
  const troops = [];
  for (const part of src.split(/[,;\n]+/)) {
    const token = part.trim();
    if (!token) continue;
    const m = /^(?:(\d+)\s*[x*×]\s*)?([A-Za-z][A-Za-z_ ]*?)\s*(?:[:@]\s*(\d+))?$/.exec(token);
    if (!m) return { error: `cannot read "${token}": write a name, name:level or 3x name:level` };
    const count = m[1] === undefined ? 1 : Number(m[1]);
    if (count < 1 || count > 200) return { error: `"${token}": the count must be 1..200` };
    const name = m[2].trim().toLowerCase().replace(/\s+/g, "_");
    for (let k = 0; k < count; k++) troops.push(m[3] === undefined ? name : [name, Number(m[3])]);
  }
  return { troops };
}

// The modes a building of this level takes: its entry of the modes table, or
// for a guardian's post (the town hall at 18 and 19, the guardian shrine) the
// one for its level, with "what" ("guardian" or "troops"); null when it takes
// none (no entry, or a town hall below 18).
function modesAt(entry, level) {
  if (!entry) return null;
  if (!entry.levels) return entry;
  const here = entry.levels[String(level)];
  return here ? Object.assign({}, entry, here, { from: undefined }) : null;
}

// Problems with `facing` and `troops`. clashrl.layouts.validate_layout does
// not look at these keys, so they are not part of validateLayout's mirror of
// it; they come as issues of kind "option". An error is something the
// simulator refuses to build a base with (World raises), a warning something
// it ignores or quietly changes. `options` is the table the page was built
// with (see clashrl.web.placement_options); without it nothing is checked.
function optionIssues(items, catalog, options) {
  const issues = [];
  if (!options) return issues;
  const add = (msg, i, severity = "error") => issues.push({ kind: "option", severity, msg, idx: [i] });
  const nice = (s) => String(s).replace(/_/g, " ");
  const sweepers = options.sweepers || {}, holders = options.holders || {}, units = options.units || {};
  items.forEach((it, i) => {
    const info = catalog[it.name], at = `${nice(it.name)} at (${it.x}, ${it.y})`;
    if (Number.isFinite(it.facing)) {
      const k = ((it.facing % 8) + 8) % 8, step = (sweepers[it.name] || {}).step || 1;
      if (!sweepers[it.name]) add(`${at} has a facing, which only an air sweeper or a firespitter uses (ignored)`, i, "warning");
      else if (k % step) add(`${at}: facing ${it.facing} is read as ${k - (k % step)} (a ${nice(it.name)} turns in steps of ${45 * step} degrees)`, i, "warning");
      else if (it.facing < 0 || it.facing > 7) add(`${at}: facing ${it.facing} is read as ${k} (0..7)`, i, "warning");
    }
    const entry = (options.modes || {})[it.name], modes = modesAt(entry, it.level);
    if (typeof it.mode === "string") {
      // The simulator refuses a mode a building does not have, and a mode on one without modes.
      if (!modes && entry) add(`${at}: a level ${it.level} ${nice(it.name)} takes no mode`, i);
      else if (!modes) add(`${at}: a ${nice(it.name)} has no mode`, i);
      else if (modes.what && !modes.modes.includes(it.mode))
        add(`${at}: ${modes.what === "guardian" ? "its guardian is" : `a level ${it.level} ${nice(it.name)} holds`} one of ${modes.modes.join(", ")}, not '${it.mode}'`, i);
      else if (!modes.modes.includes(it.mode))
        add(`${at}: a ${nice(it.name)}'s mode is one of ${modes.modes.join(", ")}, not '${it.mode}'`, i);
      else if (modes.from && Number.isFinite(it.level) && it.level < (modes.from[it.mode] || 1))
        // Some modes come with a level (a spell tower's poison from 2, invisibility from 3): the simulator refuses them below it.
        add(`${at}: a level ${it.level} ${nice(it.name)} cannot hold ${nice(it.mode)} (from level ${modes.from[it.mode]})`, i);
    }
    if (!Array.isArray(it.troops)) return;
    const holds = holders[it.name];
    if (!holds) {
      if (!it.troops.length) return;
      if (info && info.category === "trap") add(`${at} lists troops, which a trap cannot hold (ignored)`, i, "warning");
      else add(`${at}: a ${nice(it.name)} cannot hold defending troops`, i);
      return;
    }
    let housing = 0;
    for (const item of it.troops) {
      const t = readTroop(item);
      if (!t) { add(`${at}: cannot read the troop ${JSON.stringify(item)} (use a name or a [name, level] pair)`, i); continue; }
      const [name, level] = t, unit = units[name];
      if (holds === "heroes") {
        if (!unit || !unit.hero) { add(`${at}: '${name}' is not a hero`, i); continue; }
      } else {
        if (!unit || unit.hero) { add(`${at}: '${name}' is not a troop a clan castle can hold`, i); continue; }
        if (!unit.defends) { add(`${at}: ${nice(name)} is not modeled as a defending troop`, i); continue; }
        housing += unit.housing;
      }
      if (level !== null && !(Number.isInteger(level) && level >= 1 && level <= unit.max_level))
        add(`${at}: ${nice(name)} level ${level} is outside 1..${unit.max_level} (the simulator uses the nearest)`, i, "warning");
    }
    const hallSlots = (options.slots || {})[it.name];
    if (holds === "heroes" && hallSlots && hallSlots.length) {
      const n = hallSlots[Math.max(1, Math.min(it.level, hallSlots.length)) - 1];
      if (it.troops.length > Math.max(n, 1)) add(`${at}: a level ${it.level} hero hall has ${n} hero slot(s), not ${it.troops.length}`, i);
    }
    const caps = (options.capacity || {})[it.name];
    if (holds === "troops" && caps && caps.length) {
      const cap = caps[Math.max(1, Math.min(it.level, caps.length)) - 1];
      if (housing > cap) add(`${at}: clan castle level ${it.level} holds ${cap} housing space, not ${housing}`, i);
    }
  });
  return issues;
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

// Town hall level a layout is checked as: the level of its town hall when it
// has exactly one, else null (the same rule as clashrl.layouts.validate_layout).
function inferTownHall(items) {
  const levels = items.filter((it) => it.name === "town_hall").map((it) => it.level);
  return levels.length === 1 ? levels[0] : null;
}

// Check a layout the way clashrl.layouts.validate_layout does: same checks,
// one issue here for every problem it reports (a test runs both on the same
// layouts). `rules` carries the per-town-hall tables the page was built with:
//   th      town hall level to check as, or null to take it from the layout
//   caps    {th: {name: max count}}      (null = caps unknown: not checked)
//   levels  {th: {name: max level}}      (0 = not available at that level)
//   sizes   {name: size} for real buildings that are not in the catalog
//   noCaps  true = skip the per-town-hall checks (counts and levels)
// Returns {issues, bad, counts, th}: each issue is {kind, severity, msg, idx:
// [item indices]}, `bad` maps an item index to the worst severity touching it,
// `th` is the level the counts were checked against (null = none).
// Kinds: town_hall, th_range, th_mismatch, unknown, bounds, overlap, cap,
// level_low, level_sim, level_th. With `rules.options` the issues of
// optionIssues (kind "option": facing and troops, which validate_layout does
// not check) are added after them.
function validateLayout(items, catalog, n, rules = {}) {
  const issues = [], bad = new Map();
  const add = (kind, msg, idx, severity = "error") => {
    issues.push({ kind, severity, msg, idx });
    for (const i of idx) if (severity === "error" || !bad.has(i)) bad.set(i, severity);
  };
  const at = (it) => `(${it.x}, ${it.y})`;
  const nice = (s) => String(s).replace(/_/g, " ");
  const caps = rules.caps || null, levels = rules.levels || null, sizes = rules.sizes || {};
  const where = (pred) => { const idx = []; items.forEach((it, i) => { if (pred(it)) idx.push(i); }); return idx; };
  const counts = countByName(items);

  // Town hall, and the level everything else is checked against.
  const halls = where((it) => it.name === "town_hall");
  if (!halls.length) add("town_hall", "no town hall", []);
  else if (halls.length > 1) add("town_hall", `${halls.length} town halls (a base has exactly one)`, halls.slice(1));
  let th = null;
  const known = (lv) => !!caps && Object.prototype.hasOwnProperty.call(caps, String(lv));
  if (rules.th == null) {
    th = halls.length === 1 ? items[halls[0]].level : null;
    if (th !== null && caps && !known(th)) {
      const ths = Object.keys(caps).map(Number);
      add("th_range", `town hall level ${th} is outside ${Math.min(...ths)}..${Math.max(...ths)}; caps not checked`, halls);
      th = null;
    }
  } else {
    th = Number(rules.th);
    for (const i of halls) if (items[i].level !== th)
      add("th_mismatch", `town hall is level ${items[i].level} but the layout is being checked as TH${th}`, [i]);
  }
  if (rules.noCaps || !caps || !known(th)) th = null;

  // Names the simulator does not know.
  const anyCaps = caps ? Object.values(caps) : [];
  for (const name of Object.keys(counts).filter((k) => !catalog[k]).sort()) {
    const real = anyCaps.some((row) => Object.prototype.hasOwnProperty.call(row, name));
    add("unknown", real ? `${nice(name)} is a real building the simulator does not model yet` : `unknown building '${name}'`,
      where((it) => it.name === name));
  }

  // Bounds and overlaps. Traps are entries like any other (most take one
  // tile, a giant bomb 2x2): nothing may share a tile with them, but they may
  // sit right next to a building.
  const owner = new Int32Array(n * n).fill(-1);
  items.forEach((it, i) => {
    const s = catalog[it.name] ? catalog[it.name].size : sizes[it.name];
    if (!s) return;   // unknown footprint: already reported by name
    if (it.x < 0 || it.y < 0 || it.x + s > n || it.y + s > n) {
      add("bounds", `${nice(it.name)} at ${at(it)} is off the ${n}x${n} map`, [i]);
      return;
    }
    const hit = new Set();
    for (let x = it.x; x < it.x + s; x++) for (let y = it.y; y < it.y + s; y++) {
      const j = owner[x * n + y];
      if (j >= 0) hit.add(j);
      owner[x * n + y] = i;
    }
    for (const j of [...hit].sort((p, q) => p - q))
      add("overlap", `${nice(it.name)} at ${at(it)} overlaps ${nice(items[j].name)} at ${at(items[j])}`, [j, i]);
  });

  // Counts against the caps of the town hall level.
  if (th !== null) {
    const row = caps[String(th)];
    for (const name of Object.keys(counts).sort()) {
      if (name === "town_hall" || !Object.prototype.hasOwnProperty.call(row, name)) continue;
      const cap = row[name], have = counts[name];
      if (have <= cap) continue;
      // The extra ones (in placement order) are the ones flagged.
      add("cap", `${have} x ${nice(name)}: TH${th} ${cap === 0 ? "has none" : `allows ${cap}`}`, where((it) => it.name === name).slice(cap));
    }
  }

  // Levels: one issue per (building, level).
  const seen = new Set();
  for (const it of items) {
    const key = `${it.name}:${it.level}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const idx = where((q) => q.name === it.name && q.level === it.level);
    if (it.level < 1) { add("level_low", `${nice(it.name)} at ${at(it)} has level ${it.level} (levels start at 1)`, idx); continue; }
    const info = catalog[it.name];
    if (info && it.level > info.max_level)
      add("level_sim", `${nice(it.name)} level ${it.level}: the simulator only has data up to level ${info.max_level}`, idx);
    if (th !== null && it.name !== "town_hall" && levels && levels[String(th)]) {
      const top = levels[String(th)][it.name];
      if (top && it.level > top) add("level_th", `${nice(it.name)} level ${it.level}: TH${th} allows at most level ${top}`, idx);
    }
  }
  for (const q of optionIssues(items, catalog, rules.options)) add(q.kind, q.msg, q.idx, q.severity);
  return { issues, bad, counts, th };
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
    sizeOf, parseLayoutJSON, serializeLayout, makeLabel, countByName, inferTownHall, validateLayout, lineTiles,
    troopsSet, facingAngle, autoFacing, readTroop, formatTroops, parseTroops, optionIssues, modesAt };
}
