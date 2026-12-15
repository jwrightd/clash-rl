// Pure logic for the replay viewer: turns a replay (see clashrl/replay.py for
// the format) into the lookup tables the page draws from. No DOM access, so it
// also runs under node (tests load it with `require`).
//
// Everything a newer recorder adds is optional here: a replay recorded before
// traps, spells, flying flags or projectiles existed prepares the same way,
// with those tables empty.

const TRAP_ARMED = 0, TRAP_TRIGGERED = 1, TRAP_SPENT = 2;
const DEATH_EJECTED = 1, DEATH_EXPLODED = 2;
// A stun shorter than this many frames would be invisible while playing.
const STUN_MIN_FRAMES = 8;

// Troop type name / per-type info for a frame row [id, type, x, y, hp, target, wall, flags].
const typeName = (r, t) => r.static.troop_types[t[1]] || "unknown";
const troopInfo = (r, t) => r._info[typeName(r, t)] || null;
// Per troop when the row carries flags, otherwise whatever its type does.
function isFlying(r, t) {
  if (t.length > 7) return (t[7] & 1) === 1;
  const info = troopInfo(r, t);
  return !!(info && info.flying);
}
const isSpell = (r, name) => !!(r._spellInfo && r._spellInfo[name]);

function prepareReplay(r) {
  if (r._prep) return r;
  const S = r.static;
  r._info = S.troop_info || {};
  S.army = S.army || {};
  r.deploys = r.deploys || [];
  r.frames = r.frames || [];
  const frames = r.frames, nF = frames.length;

  // ---- spells: from the "spells" list, or from deploys marked as spells.
  r._spellInfo = Object.assign({}, S.spell_info || {});
  let spells = Array.isArray(r.spells) ? r.spells : null;
  if (!spells) {
    spells = r.deploys.filter((d) => d.spell).map((d) => ({ frame: d.frame, t: d.t, name: d.troop, level: d.level || 1,
      x: d.x, y: d.y, radius: d.radius || 0, stun: 0, stunned: [] }));
  }
  r._spells = spells.map((s) => Object.assign({ radius: 0, stun: 0, stunned: [], level: 1 }, s));
  for (const s of r._spells) if (!r._spellInfo[s.name]) r._spellInfo[s.name] = { radius: s.radius, housing: 1, stun: s.stun };
  for (const d of r.deploys) if (d.spell && !r._spellInfo[d.troop]) r._spellInfo[d.troop] = { radius: d.radius || 0, housing: 1 };

  // ---- troop id -> type name. Ids are deploy order, but read the frames too
  // so troops that were never "deployed" (spawned mid-battle) still resolve.
  r._kind = {};
  let n = 0;
  for (const d of r.deploys) {
    if (d.spell) continue;
    r._kind[d.id !== undefined ? d.id : n] = d.troop;
    n++;
  }
  for (const f of frames) for (const t of f.tr) if (!(t[0] in r._kind)) r._kind[t[0]] = typeName(r, t);

  // ---- buildings: hit points per frame, and when each one fell.
  const B = S.buildings || [], nB = B.length;
  const hp = new Float32Array(nF * nB), cur = new Float32Array(nB).fill(1);
  const destroyedAt = new Int32Array(nB).fill(-1);
  frames.forEach((f, i) => {
    for (const [id, h] of f.b || []) { if (h <= 0 && cur[id] > 0) destroyedAt[id] = i; cur[id] = h; }
    hp.set(cur, i * nB);
    f.fd = f.fd || []; f.ft = f.ft || []; f.sh = f.sh || []; f.tr = f.tr || [];
  });
  r._hp = hp; r._byId = B; r._destroyedAt = destroyedAt;
  // Buildings (walls included) down by each frame: a cheap "has the base changed" key.
  const down = new Int32Array(nF);
  for (const at of destroyedAt) if (at >= 0) down[at]++;
  for (let i = 1; i < nF; i++) down[i] += down[i - 1];
  r._nDown = down;
  // Does troop `id` fly? From its rows (per-troop flags) or its type.
  r._flies = {};
  for (const f of frames) for (const t of f.tr) if (!(t[0] in r._flies)) r._flies[t[0]] = isFlying(r, t);

  // ---- deploy groups (what the log and the deploy spots show).
  const groups = [];
  for (const d of r.deploys) {
    const g = groups[groups.length - 1], tx = Math.floor(d.x), ty = Math.floor(d.y);
    if (g && !d.spell && !g.spell && g.troop === d.troop && Math.abs(g.tx - tx) <= 1 && Math.abs(g.ty - ty) <= 1 && d.frame - g.lastFrame <= 3) {
      g.n++; g.lastFrame = d.frame;
    } else groups.push({ troop: d.troop, tx, ty, x: d.x, y: d.y, n: 1, frame: d.frame, lastFrame: d.frame, t0: d.t,
      spell: !!d.spell, radius: d.radius || 0 });
  }
  r._groups = groups;

  // ---- traps: state and position per frame, and one event per time a trap went off.
  const T = S.traps || [], nT = T.length;
  r._traps = T;
  const tState = new Uint8Array(nF * nT), tX = new Float32Array(nF * nT), tY = new Float32Array(nF * nT);
  const state = new Uint8Array(nT), px = new Float32Array(nT), py = new Float32Array(nT);
  T.forEach((trap, i) => { px[i] = trap.x + 0.5; py[i] = trap.y + 0.5; });
  const open = new Array(nT).fill(null), events = [];
  frames.forEach((f, i) => {
    for (const row of f.tp || []) {
      const [id, s, x, y, at, target] = row;
      if (id < 0 || id >= nT) continue;
      const was = state[id];
      state[id] = s; px[id] = x; py[id] = y;
      if (s === TRAP_TRIGGERED && was !== TRAP_TRIGGERED) {
        open[id] = { trap: id, trigger: i, spent: -1, rearmed: -1, t: at, target, x, y };
        events.push(open[id]);
      } else if (s === TRAP_SPENT && was !== TRAP_SPENT) {
        // Armed straight to spent: it went off within one tick.
        if (!open[id]) { open[id] = { trap: id, trigger: i, spent: -1, rearmed: -1, t: at, target, x, y }; events.push(open[id]); }
        Object.assign(open[id], { spent: i, x, y, target });
        open[id] = null;
      } else if (s === TRAP_ARMED && open[id]) {
        // Triggered, but nothing was left on it when it fired: armed again.
        open[id].rearmed = i; open[id] = null;
      }
    }
    if (nT) { tState.set(state, i * nT); tX.set(px, i * nT); tY.set(py, i * nT); }
  });
  r._trapState = tState; r._trapX = tX; r._trapY = tY; r._trapEvents = events;
  r._trapBooms = bucket(events.filter((e) => e.spent >= 0), (e) => e.spent, nF);

  // ---- troop deaths, per frame: recorded ("dd"), or worked out by comparing
  // consecutive frames for replays recorded before that existed.
  const deaths = new Array(nF);
  if (frames.some((f) => f.dd)) {
    frames.forEach((f, i) => { if (f.dd) deaths[i] = f.dd.map(([id, x, y, flags]) => ({ id, x, y, flags: flags || 0, kind: r._kind[id] || "unknown" })); });
  } else {
    let prev = new Map();
    frames.forEach((f, i) => {
      const now = new Map();
      for (const t of f.tr) now.set(t[0], t);
      const exploded = new Set(f.ft.filter((h) => h[4]).map((h) => h[0]));
      for (const [id, t] of prev) {
        if (now.has(id)) continue;
        (deaths[i] = deaths[i] || []).push({ id, x: t[2], y: t[3], flags: exploded.has(id) ? DEATH_EXPLODED : 0,
          kind: r._kind[id] || "unknown", flying: isFlying(r, t) });
      }
      prev = now;
    });
  }
  // Was the troop in the air when it died? Its last row says.
  const lastRow = new Map();
  frames.forEach((f, i) => {
    for (const d of deaths[i] || []) if (d.flying === undefined) { const t = lastRow.get(d.id); d.flying = t ? isFlying(r, t) : !!(r._info[d.kind] && r._info[d.kind].flying); }
    for (const t of f.tr) lastRow.set(t[0], t);
  });
  r._deaths = deaths;

  // ---- stunned defenses: [from frame, to frame) spans per building.
  const stun = new Map();
  const addStun = (id, from, to) => {
    const spans = stun.get(id) || [];
    const last = spans[spans.length - 1];
    if (last && from <= last[1]) last[1] = Math.max(last[1], to); else spans.push([from, to]);
    stun.set(id, spans);
  };
  const tick = S.tick || 0.1;
  for (const s of r._spells) for (const id of s.stunned || [])
    addStun(id, s.frame, s.frame + Math.max(STUN_MIN_FRAMES, Math.round((s.stun || 0) / tick)));
  frames.forEach((f, i) => { for (const [id, left] of f.bs || []) addStun(id, i, i + Math.max(1, Math.round(left / tick))); });
  r._stun = stun;

  // ---- shots in flight: where each one started, and where it came down.
  r._hasProj = !!S.projectiles || frames.some((f) => f.pj);
  r._projKinds = new Set(); r._projStart = new Map();
  const impacts = new Array(nF);
  if (r._hasProj) {
    let prev = new Map();
    frames.forEach((f, i) => {
      const now = new Map();
      for (const p of f.pj || []) {
        const [id, x, y, , , kind] = p;
        now.set(id, p); r._projKinds.add(kind);
        if (!r._projStart.has(id)) r._projStart.set(id, p.length >= 9 ? [p[7], p[8]] : shotOrigin(B, hp, i, nB, kind, x, y));
      }
      for (const [id, p] of prev) if (!now.has(id)) (impacts[i] = impacts[i] || []).push({ x: p[3], y: p[4], kind: p[5], splash: p[6] || 0, id });
      prev = now;
    });
  }
  r._impacts = impacts;

  r._prep = true;
  return r;
}

// Sparse per-frame index: out[frame] = [items].
function bucket(items, frameOf, nF) {
  const out = new Array(nF);
  for (const it of items) { const f = frameOf(it); if (f >= 0 && f < nF) (out[f] = out[f] || []).push(it); }
  return out;
}

// A shot first seen at (x, y): it came from the nearest standing building of
// its kind, if one is close; otherwise from where it was first seen.
function shotOrigin(B, hp, frame, nB, kind, x, y) {
  let best = null, bestD = 4 * 4;
  for (const b of B) {
    if (b.name !== kind) continue;
    if (hp[Math.max(0, frame - 1) * nB + b.id] <= 0) continue;
    const cx = b.x + b.size / 2, cy = b.y + b.size / 2, d = (cx - x) * (cx - x) + (cy - y) * (cy - y);
    if (d < bestD) { bestD = d; best = [cx, cy]; }
  }
  return best || [x, y];
}

// How far along its flight a shot is (0 at the start, 1 on the target).
function shotProgress(r, p) {
  const s = r._projStart.get(p[0]) || [p[1], p[2]];
  const done = Math.hypot(p[1] - s[0], p[2] - s[1]), left = Math.hypot(p[3] - p[1], p[4] - p[2]);
  return done + left < 1e-6 ? 1 : done / (done + left);
}

const hpAt = (r, f, id) => r._hp[f * r._byId.length + id];
const trapStateAt = (r, f, id) => r._trapState[f * r._traps.length + id];
const trapPosAt = (r, f, id) => [r._trapX[f * r._traps.length + id], r._trapY[f * r._traps.length + id]];
function stunnedAt(r, f, id) {
  const spans = r._stun.get(id);
  if (!spans) return false;
  for (const [a, b] of spans) if (f >= a && f < b) return true;
  return false;
}
// The event of a trap that is triggered or went off at or before frame f (latest one).
function trapEventAt(r, f, id) {
  let found = null;
  for (const e of r._trapEvents) if (e.trap === id && e.trigger <= f) found = e;
  return found;
}

// Army counts at a frame: per name {alive, deployed, army, spell}.
function armyAt(r, f) {
  const out = {}, army = r.static.army;
  const row = (k) => (out[k] = out[k] || { alive: 0, deployed: 0, army: army[k] || 0, spell: isSpell(r, k) });
  for (const k of Object.keys(army)) row(k);
  for (const d of r.deploys) if (d.frame <= f) row(d.troop).deployed++;
  for (const t of r.frames[f].tr) row(typeName(r, t)).alive++;
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { prepareReplay, typeName, troopInfo, isFlying, isSpell, hpAt, trapStateAt, trapPosAt, stunnedAt,
    trapEventAt, armyAt, shotProgress, shotOrigin, TRAP_ARMED, TRAP_TRIGGERED, TRAP_SPENT, DEATH_EJECTED, DEATH_EXPLODED };
}
