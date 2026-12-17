// Pure logic for the replay viewer: turns a replay (see clashrl/replay.py for
// the format) into the lookup tables the page draws from. No DOM access, so it
// also runs under node (tests load it with `require`).
//
// Everything a newer recorder adds is optional here: a replay recorded before
// traps, spells, flying flags, projectiles, heroes or defenders existed
// prepares the same way, with those tables empty.

const TRAP_ARMED = 0, TRAP_TRIGGERED = 1, TRAP_SPENT = 2;
const DEATH_EJECTED = 1, DEATH_EXPLODED = 2;
const FLAG_FLYING = 1, FLAG_BOOSTED = 2, FLAG_SUMMONED = 4;
const HEAL_MOVING = 0, HEAL_ON = 1, HEAL_PULSE = 2;
const HIT_DEFENDER = 0, HIT_TROOP = 1;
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
const isBoosted = (t) => t.length > 7 && (t[7] & FLAG_BOOSTED) !== 0;
const isSummoned = (t) => t.length > 7 && (t[7] & FLAG_SUMMONED) !== 0;
// The same for a defender row [id, type, x, y, hp, troop id, flags].
const defenderFlies = (r, d) => (d.length > 6 ? (d[6] & FLAG_FLYING) !== 0 : !!(troopInfo(r, d) || {}).flying);

// A page carries its replays packed: every frame holds only what differs from
// the frame before (see pack_replay in clashrl/replay.py). This writes the
// frames out in full again, in place. Rows that did not change are the same
// array in consecutive frames, so nothing may write to a row afterwards.
function unpackReplay(r) {
  if (!r || !r.packed) return r;
  const ROWS = [["tr", "tx", 8, [-1, -1, 0], true], ["df", "dx", 7, [-1, 0], false]];
  const cur = { tr: new Map(), df: new Map() }, list = { tr: [], df: [] };
  const shots = new Map();
  let t = 0, d = 0, s = 0, sh = [];
  for (const f of r.frames) {
    if ("t" in f) t = f.t; else f.t = t = (Math.round(t * 10) + 1) / 10;
    if ("d" in f) d = f.d; else f.d = d;
    if ("s" in f) s = f.s; else f.s = s;
    if (f.sh) sh = f.sh; else f.sh = sh;
    for (const key of ["b", "fd", "ft"]) if (!f[key]) f[key] = [];
    for (const [key, gone, width, defaults, always] of ROWS) {
      if (f[key] || f[gone]) {
        const m = cur[key];
        for (const id of f[gone] || []) m.delete(id);
        for (const row of f[key] || []) {
          while (row.length < width) row.push(defaults[row.length - width + defaults.length]);
          m.set(row[0], row);
        }
        list[key] = [...m.values()].sort((a, b) => a[0] - b[0]);
        delete f[gone];
      }
      if (always || list[key].length) f[key] = list[key];
    }
    for (const row of f.pj || []) {
      if (row.length > 5) shots.set(row[0], row.slice(5));
      else for (const v of shots.get(row[0]) || []) row.push(v);
    }
  }
  delete r.packed;
  return r;
}

function prepareReplay(r) {
  if (r._prep) return r;
  unpackReplay(r);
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
  const tick0 = S.tick || 0.1;
  for (const s of r._spells) {
    // What kind of spell it is, and the last frame it still acts on (a strike: the frame it lands).
    const info = r._spellInfo[s.name] || {};
    s.effect = s.effect || info.effect || (s.duration > 0 ? "lasting" : "lightning");
    s.duration = s.duration || 0;
    s.until = s.frame + Math.round(s.duration / tick0);
  }
  r._lasting = r._spells.filter((s) => s.duration > 0);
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
  for (const f of frames) for (const t of f.tr || []) if (!(t[0] in r._kind)) r._kind[t[0]] = typeName(r, t);

  // ---- heroes: abilities going off, and the troops they brought in.
  r._abilities = Array.isArray(r.abilities) ? r.abilities : [];
  r._summons = Array.isArray(r.summons) ? r.summons : [];
  r._abilityAt = bucket(r._abilities, (a) => a.frame, nF);
  r._summonAt = bucket(r._summons, (m) => m.frame, nF);

  // ---- the base's own units: who they are, when each came out and from where.
  r._defs = Array.isArray(r.defenders) ? r.defenders : [];
  r._defKind = {};
  for (const d of r._defs) r._defKind[d.id] = d.troop;
  for (const f of frames) for (const d of f.df || []) if (!(d[0] in r._defKind)) r._defKind[d[0]] = typeName(r, d);
  r._hasDefenders = r._defs.length > 0 || frames.some((f) => f.df);
  r._defOutAt = bucket(r._defs.filter((d) => d.frame > 0), (d) => d.frame, nF);   // the ones that came out mid-battle
  r._defDeaths = new Array(nF);
  frames.forEach((f, i) => {
    if (f.dk) r._defDeaths[i] = f.dk.map(([id, x, y]) => ({ id, x, y, kind: r._defKind[id] || "unknown",
      flying: !!(r._info[r._defKind[id]] || {}).flying }));
  });
  // Defending units by kind: how many the base has in all (inside its castles
  // at the start, plus the ones that stood outside from the first frame).
  const defTotal = {};
  let inside = 0;
  for (const b of S.buildings || []) for (const g of b.garrison || []) { defTotal[g[0]] = (defTotal[g[0]] || 0) + 1; inside++; }
  const seen = {};
  for (const d of r._defs) seen[d.troop] = (seen[d.troop] || 0) + 1;
  if (inside) { for (const d of r._defs) if (d.hero) defTotal[d.troop] = (defTotal[d.troop] || 0) + 1; }
  for (const k of Object.keys(seen)) defTotal[k] = Math.max(defTotal[k] || 0, seen[k]);
  r._defTotal = defTotal;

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
  // Hidden buildings: the frame each one showed itself (0 = never hidden, -1 = never showed).
  const revealAt = new Int32Array(nB);
  for (const b of B) if (b.hidden && b.id >= 0 && b.id < nB) revealAt[b.id] = -1;
  frames.forEach((f, i) => { for (const id of f.rv || []) if (id >= 0 && id < nB && revealAt[id] < 0) revealAt[id] = i; });
  r._revealAt = revealAt;
  r._hiddenIds = B.filter((b) => b.hidden).map((b) => b.id);
  // Air sweeper gusts.
  const gusts = [];
  frames.forEach((f, i) => { for (const [id, dir] of f.gu || []) gusts.push({ frame: i, id, dir }); });
  r._gusts = gusts;
  r._hasHeal = frames.some((f) => f.hl) || r._spells.some((s) => s.effect === "heal");
  r._gustAt = bucket(gusts, (g) => g.frame, nF);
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

  // ---- the log: drops and spells, hero abilities and the defenders coming
  // out, in the order they happened.
  const log = groups.map((g) => ({ kind: g.spell ? "spell" : "deploy", frame: g.frame, t: g.t0, troop: g.troop, n: g.n,
    x: g.tx, y: g.ty, hero: !!(r._info[g.troop] && r._info[g.troop].hero) }));
  for (const a of r._abilities) {
    const brought = r._summons.filter((m) => m.frame === a.frame || m.frame === a.frame + 1);
    log.push({ kind: "ability", frame: a.frame, t: a.t, troop: a.hero, n: 1, x: Math.floor(a.x), y: Math.floor(a.y),
      auto: !!a.auto, summoned: brought.reduce((n, m) => n + (m.n || 1), 0), summons: brought.length ? brought[0].troop : "" });
  }
  let lastOut = null;
  for (const d of r._defs) {
    if (lastOut && lastOut.troop === d.troop && lastOut.home === d.home && d.frame - lastOut.lastFrame <= 12) {
      lastOut.n++; lastOut.lastFrame = d.frame;
    } else {
      lastOut = { kind: "defender", frame: d.frame, lastFrame: d.frame, t: d.t, troop: d.troop, n: 1, home: d.home,
        x: Math.floor(d.x), y: Math.floor(d.y), hero: !!d.hero };
      log.push(lastOut);
    }
  }
  const order = { deploy: 0, spell: 0, ability: 1, defender: 2 };
  log.forEach((e, i) => (e.i = i));
  log.sort((a, b) => a.frame - b.frame || order[a.kind] - order[b.kind] || a.i - b.i);
  r._log = log;

  // ---- traps: state and position per frame, and one event per time a trap went off.
  const T = S.traps || [], nT = T.length;
  r._traps = T;
  const tState = new Uint8Array(nF * nT), tX = new Float32Array(nF * nT), tY = new Float32Array(nF * nT);
  const state = new Uint8Array(nT), px = new Float32Array(nT), py = new Float32Array(nT);
  // A trap rests in the middle of its footprint (a giant bomb is 2x2).
  T.forEach((trap, i) => { trap.size = trap.size || 1; px[i] = trap.x + trap.size / 2; py[i] = trap.y + trap.size / 2; });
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

// Is building `id` still hidden at frame f (a hidden tesla nothing has come near)?
function hiddenAt(r, f, id) {
  const at = r._revealAt[id];
  return at !== 0 && (at < 0 || f < at);
}
// The lasting spells (healing, rage) that are acting at frame f.
function lastingAt(r, f) {
  return r._lasting.filter((s) => s.frame <= f && f <= s.until);
}

// Army counts at a frame: per name {alive, deployed, army, spell}. Troops a
// hero's ability summoned are counted apart ("summoned": the ones alive), and
// a hero says whether his ability is still to come ("ability": "ready" once
// he is on the field, "used" after it went off).
function armyAt(r, f) {
  const out = {}, army = r.static.army;
  const row = (k) => (out[k] = out[k] || { alive: 0, deployed: 0, army: army[k] || 0, spell: isSpell(r, k) });
  for (const k of Object.keys(army)) row(k);
  for (const d of r.deploys) if (d.frame <= f) row(d.troop).deployed++;
  for (const t of r.frames[f].tr) {
    const n = row(typeName(r, t));
    if (isSummoned(t)) n.summoned = (n.summoned || 0) + 1; else n.alive++;
  }
  for (const k of Object.keys(out)) if (r._info[k] && r._info[k].hero) {
    out[k].hero = true;
    out[k].ability = r._abilities.some((a) => a.hero === k && a.frame <= f) ? "used" : out[k].deployed ? "ready" : null;
  }
  return out;
}
// The base's own units at a frame: per name {alive, out, total, hero}: how
// many are on the field, how many have come out so far, how many it has.
function defendersAt(r, f) {
  const out = {};
  const row = (k) => (out[k] = out[k] || { alive: 0, out: 0, total: r._defTotal[k] || 0, hero: false });
  for (const k of Object.keys(r._defTotal)) row(k);
  for (const d of r._defs) if (d.frame <= f) { const n = row(d.troop); n.out++; if (d.hero) n.hero = true; }
  for (const d of r.frames[f].df || []) row(typeName(r, d)).alive++;
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { prepareReplay, unpackReplay, typeName, troopInfo, isFlying, isBoosted, isSummoned, isSpell, hpAt,
    trapStateAt, trapPosAt, stunnedAt, hiddenAt, lastingAt, trapEventAt, armyAt, defendersAt, shotProgress, shotOrigin,
    TRAP_ARMED, TRAP_TRIGGERED, TRAP_SPENT, DEATH_EJECTED, DEATH_EXPLODED, FLAG_FLYING, FLAG_BOOSTED, FLAG_SUMMONED,
    HEAL_MOVING, HEAL_ON, HEAL_PULSE, HIT_DEFENDER, HIT_TROOP };
}
