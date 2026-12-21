// Pure logic for the replay viewer: turns a replay (see clashrl/replay.py for
// the format) into the lookup tables the page draws from. No DOM access, so it
// also runs under node (tests load it with `require`).
//
// Everything a newer recorder adds is optional here: a replay recorded before
// traps, spells, flying flags, projectiles, heroes or defenders existed
// prepares the same way, with those tables empty.

const TRAP_ARMED = 0, TRAP_TRIGGERED = 1, TRAP_SPENT = 2;
const DEATH_EJECTED = 1, DEATH_EXPLODED = 2, DEATH_VANISHED = 4;
// Town hall 12: a siege machine that broke apart at its goal (or was opened), not destroyed.
const DEATH_BROKE = 8;
// Town hall 13: a unit a recall spell took back (not lost: it can be dropped again).
const DEATH_RECALLED = 16;
// Town hall 14: a druid that turned into a bear (it goes on as the bear, not lost).
const DEATH_TURNED = 32;
// A furnace that burnt out (its time ran out: no death, no wreck).
const DEATH_SPENT = 64;
// Town hall 17: a meteor golem that came apart into two meteormites, meteormites that joined back (neither is lost).
const DEATH_SPLIT = 128, DEATH_JOINED = 256;
const FLAG_FLYING = 1, FLAG_BOOSTED = 2, FLAG_SUMMONED = 4;
// Town hall 8-9 states on a unit row (see clashrl/replay.py).
const FLAG_HASTED = 8, FLAG_FROZEN = 16, FLAG_POISONED = 32, FLAG_HIDDEN = 64, FLAG_SLOWED = 128, FLAG_TANTRUM = 256;
// Town hall 10: a miner underground, a clone spell's copy.
const FLAG_UNDER = 512, FLAG_CLONE = 1024;
// Town hall 11: life gem hit points from a Grand Warden's aura, his eternal tome.
const FLAG_SHIELDED = 2048, FLAG_IMMUNE = 4096;
// Town hall 12: the poison on a unit is a headhunter's.
const FLAG_VENOM = 8192;
// Town hall 13: hit points from an apprentice warden's aura.
const FLAG_WARDED = 16384;
// Town hall 14: held in an ice block spell's ice.
const FLAG_ICED = 32768;
// Town hall 15: a phoenix still in its egg (it rides with its hero), a unit an angry spell is on.
const FLAG_EGG = 65536, FLAG_ANGRY = 131072;
// Town hall 16: a hero an angry jelly sends after defenses.
const FLAG_WASHED = 262144;
// Town hall 17: burning in an inferno artillery's fire pool; under a heroic spell.
const FLAG_BURNING = 524288, FLAG_HEROIC = 1048576;
// What a royal champion's seeking shield hit ("rs"): a building or a unit of the base.
const SHIELD_BUILDING = 0, SHIELD_UNIT = 1;
// What a unit that was not dropped from the army comes out of, for replays
// whose "summons" do not say ("by"); the troop table's own links come first.
const SUMMONED_BY = { golemite: "golem", lava_pup: "lava_hound", skeleton: "witch", spell_skeleton: "skeleton_spell",
  henchman: "minion_prince", trap_skeleton: "skeleton_trap", bat: "bat_spell", yetimite: "yeti",
  ruin_knight: "ruin_witch", totem: "totem_spell", meteormite: "meteor_golem", booger: "sneezy" };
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
// A flag of a troop row ([.., flags] at 7) or a defender row (at 6).
const troopFlag = (t, flag) => t.length > 7 && (t[7] & flag) !== 0;
const defenderFlag = (d, flag) => d.length > 6 && (d[6] & flag) !== 0;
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
  // An older recorder listed the units a golem or lava hound broke into as
  // deploys: anything that is not in the army is no deploy of the attacker.
  const inArmy = Object.keys(S.army).length > 0;
  for (const d of r.deploys) {
    if (d.spell) continue;
    r._kind[d.id !== undefined ? d.id : n] = d.troop;
    if (inArmy && !(d.troop in S.army)) d.summoned = true;
    n++;
  }
  for (const f of frames) for (const t of f.tr || []) if (!(t[0] in r._kind)) r._kind[t[0]] = typeName(r, t);

  // ---- heroes: abilities going off, and the troops they brought in.
  r._abilities = Array.isArray(r.abilities) ? r.abilities : [];
  r._summons = Array.isArray(r.summons) ? r.summons : [];
  // Troop id -> what brought it in (a hero, a troop or a spell): "by" of its
  // summons entry, or, for older replays, what the troop table says.
  r._summonedBy = {};
  // Without "by": what the tables say, else a hero whose ability went off in that frame.
  const heroAt = (m) => {
    let best = null, bd = Infinity;
    for (const a of r._abilities) if (a.frame === m.frame) {
      const d = (a.x - m.x) ** 2 + (a.y - m.y) ** 2;
      if (d < bd) { best = a.hero; bd = d; }
    }
    return best;
  };
  // The attacker's clan castle troops (town hall 12): by the siege machine that
  // carried them, or "clan_castle" when they were dropped without one.
  r._castleIds = new Set();
  for (const m of r._summons) {
    const by = m.by || (m.castle ? "clan_castle" : "") || summonerOf(r, m.troop) || heroAt(m);
    if (by) for (let k = 0; k < (m.n || 1); k++) r._summonedBy[m.id + k] = by;
    if (m.castle) for (let k = 0; k < (m.n || 1); k++) r._castleIds.add(m.id + k);
  }
  r._castleTroops = Array.isArray(S.castle_troops) ? S.castle_troops : [];
  // How many of them are out by each frame.
  r._castleOut = new Int32Array(nF);
  for (const m of r._summons) if (m.castle && m.frame >= 0 && m.frame < nF) r._castleOut[m.frame] += m.n || 1;
  for (let i = 1; i < nF; i++) r._castleOut[i] += r._castleOut[i - 1];
  // The siege machine that carries them: the one the recorder marked ("carries",
  // from the simulator), else (an older replay) the first one dropped; -1: none, or nothing to carry.
  const marked = r.deploys.find((d) => d.carries);
  const carrier = marked || (r._castleTroops.length ? r.deploys.find((d) => !d.spell && r._info[d.troop] && r._info[d.troop].siege) : null);
  r._carrierDeploy = carrier || null;
  r._carrierId = carrier && carrier.id !== undefined ? carrier.id : -1;
  for (const d of r.deploys) if (d.summoned && d.id !== undefined) r._summonedBy[d.id] = summonerOf(r, d.troop) || d.troop;
  r._abilityAt = bucket(r._abilities, (a) => a.frame, nF);
  // The frame each unit of the army was dropped (a siege barracks' lifetime counts from it).
  r._bornAt = new Map();
  for (const d of r.deploys) if (!d.spell && d.id !== undefined) r._bornAt.set(d.id, d.frame);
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
  // The frames each building lost hit points on (a wall's bar shows only for a while after).
  r._hitFrames = B.map(() => []);
  frames.forEach((f, i) => { for (const [id] of f.b || []) if (i > 0 && r._hitFrames[id]) r._hitFrames[id].push(i); });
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
    if (d.summoned) continue;
    const g = groups[groups.length - 1], tx = Math.floor(d.x), ty = Math.floor(d.y);
    if (g && !d.spell && !g.spell && g.troop === d.troop && g.back === !!d.back && Math.abs(g.tx - tx) <= 1 && Math.abs(g.ty - ty) <= 1 && d.frame - g.lastFrame <= 3) {
      g.n++; g.lastFrame = d.frame;
    } else groups.push({ troop: d.troop, tx, ty, x: d.x, y: d.y, n: 1, frame: d.frame, lastFrame: d.frame, t0: d.t,
      spell: !!d.spell, radius: d.radius || 0, back: !!d.back });
  }
  r._groups = groups;

  // ---- the log: drops and spells, hero abilities and the defenders coming
  // out, in the order they happened.
  const log = groups.map((g) => ({ kind: g.spell ? "spell" : "deploy", frame: g.frame, t: g.t0, troop: g.troop, n: g.n,
    x: g.tx, y: g.ty, hero: !!(r._info[g.troop] && r._info[g.troop].hero), back: g.back }));
  // A recall spell's line says what it took back ({name: n}).
  for (const e of log) if (e.kind === "spell") {
    const s = r._spells.find((x) => x.frame === e.frame && x.name === e.troop && Array.isArray(x.recalled));
    if (s) { e.recalled = {}; for (const id of s.recalled) { const k = r._kind[id] || "unknown"; e.recalled[k] = (e.recalled[k] || 0) + 1; } }
  }
  for (const a of r._abilities) {
    const brought = r._summons.filter((m) => (m.frame === a.frame || m.frame === a.frame + 1) && !isPetOrBear(r, m));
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
  // The attacker's clan castle troops coming out (of a siege machine, or dropped), one line per frame.
  // (The ones out of a troop launcher's barrel are on the barrel's line.)
  const barrelAt = new Set();
  frames.forEach((f, i) => { for (const [id] of f.br || []) barrelAt.add(`${i}:${id}`); });
  const castleOut = new Map();
  for (const m of r._summons) if (m.castle && !barrelAt.has(`${m.frame}:${m.from}`)) {
    let e = castleOut.get(m.frame);
    if (!e) {
      e = { kind: "castle", frame: m.frame, t: m.t, troop: m.troop, n: 0, x: Math.floor(m.x), y: Math.floor(m.y),
        by: m.by || "clan_castle", units: {} };
      castleOut.set(m.frame, e); log.push(e);
    }
    e.n += m.n || 1; e.units[m.troop] = (e.units[m.troop] || 0) + (m.n || 1);
  }
  // Town hall 14: a hero's line says which pet came out with him; a druid
  // turning into a bear is a line of its own.
  for (const e of log) if (e.kind === "deploy" && e.hero) {
    const m = r._summons.find((x) => x.by === e.troop && (r._info[x.troop] || {}).pet && x.frame >= e.frame && x.frame <= e.frame + 3);
    if (m) e.pet = m.troop;
  }
  frames.forEach((f, i) => {
    for (const [id, x, y, flags] of f.dd || []) if (flags & DEATH_TURNED) {
      const kind = r._kind[id] || "druid", bear = r._summons.find((m) => m.from === id && Math.abs(m.frame - i) <= 1);
      log.push({ kind: "turn", frame: i, t: f.t, troop: bear ? bear.troop : (r._info[kind] || {}).turns_into || "bear",
        from: kind, n: 1, x: Math.floor(x), y: Math.floor(y) });
    }
  });
  // Town hall 15: heroes revived (by a spell, or by their phoenix), what an
  // angry spell made angry, and the base's spell towers casting.
  for (const e of r.revives || []) {
    const f = frames[Math.max(0, Math.min(nF - 1, e.frame | 0))];
    log.push({ kind: "revive", frame: e.frame | 0, t: f ? f.t : e.t, troop: e.hero, how: e.how, n: 1, x: Math.floor(e.x), y: Math.floor(e.y) });
  }
  for (const e of log) if (e.kind === "spell" && (r._spellInfo[e.troop] || {}).effect === "angry") {
    const before = new Set(), after = new Set();
    for (const t of (frames[Math.max(0, e.frame - 1)] || {}).tr || []) if (t.length > 7 && (t[7] & FLAG_ANGRY)) before.add(t[0]);
    for (let k = e.frame; k <= Math.min(nF - 1, e.frame + 3); k++) for (const t of frames[k].tr || []) if (t.length > 7 && (t[7] & FLAG_ANGRY) && !before.has(t[0])) after.add(t[0]);
    e.angered = after.size;
  }
  frames.forEach((f, i) => {
    for (const [id, x, y] of f.tc || []) {
      const b = B[id]; if (!b) continue;
      log.push({ kind: "tower", frame: i, t: f.t, troop: `${b.mode || "rage"}_spell`, mode: b.mode || "rage", n: 1, x: Math.floor(x), y: Math.floor(y), level: b.level });
    }
  });
  // Town hall 16: a knight rising from rubble a ruin witch cleared, the
  // troops out of each troop launcher barrel, what a totem stunned.
  const clears = [];
  frames.forEach((f, i) => { for (const [witch, id] of f.rx || []) clears.push({ frame: i, witch, id }); });
  for (const m of r._summons) if ((r._info[m.by] || {}).rubble === m.troop || (!r._info[m.by] && m.by === "ruin_witch")) {
    const c = clears.filter((e) => e.witch === m.from && e.frame <= m.frame).pop(), b = c ? B[c.id] : null;
    log.push({ kind: "knight", frame: m.frame, t: m.t, troop: m.troop, by: m.by, n: m.n || 1, x: Math.floor(m.x), y: Math.floor(m.y),
      rubble: b ? b.name : "" });
  }
  frames.forEach((f, i) => {
    for (const [id, x, y, siege] of f.br || []) {
      const units = {};
      let n = 0, castle = 0;
      for (const m of r._summons) if (m.frame === i && m.from === id) {
        units[m.troop] = (units[m.troop] || 0) + (m.n || 1); n += m.n || 1;
        if (m.castle) castle += m.n || 1;
      }
      log.push({ kind: "barrel", frame: i, t: f.t, troop: siege || r._kind[id] || "troop_launcher", n, units, castle, x: Math.floor(x), y: Math.floor(y) });
    }
  });
  for (const e of log) if (e.kind === "spell" && (r._spellInfo[e.troop] || {}).effect === "totem") {
    const s = r._spells.find((x) => x.frame === e.frame && x.name === e.troop);
    e.stunned = s ? (s.stunned || []).length : 0;
  }
  // A hero an angry jelly sends after defenses (from the frame it starts).
  if (Object.values(r._info).some((i) => i && i.wash)) {
    const washed = new Set(), petOf = {};
    for (const m of r._summons) if ((r._info[m.troop] || {}).wash) petOf[m.from] = m.troop;
    frames.forEach((f, i) => {
      for (const t of f.tr) {
        const on = t.length > 7 && (t[7] & FLAG_WASHED);
        if (on && !washed.has(t[0])) log.push({ kind: "wash", frame: i, t: f.t, troop: petOf[t[0]] || "angry_jelly", hero: r._kind[t[0]] || "hero",
          n: 1, x: Math.floor(t[2]), y: Math.floor(t[3]) });
        if (on) washed.add(t[0]); else washed.delete(t[0]);
      }
    });
  }
  // Town hall 17: the units a heroic spell made heroic, a giga bomb going off
  // and what it knocked back, Sneezy sneezing a booger.
  for (const e of log) if (e.kind === "spell" && (r._spellInfo[e.troop] || {}).effect === "heroic") {
    const now = new Set();
    for (let k = e.frame; k <= Math.min(nF - 1, e.frame + 2); k++) for (const t of frames[k].tr || []) if (t.length > 7 && (t[7] & FLAG_HEROIC)) now.add(t[0]);
    e.heroic = now.size;
  }
  frames.forEach((f, i) => {
    for (const [id, ...ids] of f.kb || []) {
      const trap = (S.traps || [])[id]; if (!trap) continue;
      const units = {};
      for (const u of ids) { const k = r._kind[u] || "unknown"; units[k] = (units[k] || 0) + 1; }
      log.push({ kind: "giga", frame: i, t: f.t, troop: trap.name, n: ids.length, units, x: trap.x, y: trap.y, level: trap.level });
    }
  });
  for (const m of r._summons) if ((r._info[m.by] || {}).boogers === m.troop || (!r._info[m.by] && m.troop === "booger"))
    log.push({ kind: "sneeze", frame: m.frame, t: m.t, troop: m.by || "sneezy", n: m.n || 1, booger: m.troop, x: Math.floor(m.x), y: Math.floor(m.y) });
  // Town hall 18 and 19: the base's side. A revenge tower moving to a stage,
  // the smasher enraged as the town hall falls, a guardian falling (the
  // longshot's blast, the smasher's rage), the town hall's troops coming out.
  const hallIds = new Set(B.filter((b) => b.hall_troops || (b.category === "town_hall" && (b.garrison || []).length)).map((b) => b.id));
  const posts = new Map(B.filter((b) => b.guardian).map((b) => [b.id, b]));
  for (const e of log) if (e.kind === "defender") {
    if (hallIds.has(e.home)) e.hall = true;
    if ((r._info[e.troop] || {}).guardian) { e.guardian = true; e.post = posts.has(e.home) ? posts.get(e.home).name : ""; }
  }
  frames.forEach((f, i) => {
    for (const [id, k] of f.rg || []) {
      const b = B[id]; if (!b) continue;
      log.push({ kind: "stage", frame: i, t: f.t, troop: b.name, stage: k, need: (b.stage_at || [])[k - 1], level: b.level,
        n: 1, x: b.x, y: b.y });
    }
  });
  const guardDefs = r._defs.filter((d) => (r._info[d.troop] || {}).guardian);
  if (guardDefs.length) {
    const hall = B.find((b) => b.category === "town_hall"), fell = hall ? r._destroyedAt[hall.id] : -1;
    for (const d of guardDefs) {
      const info = r._info[d.troop] || {};
      if (info.hall_rage && fell >= 0) {
        const alive = (frames[fell].df || []).find((row) => row[0] === d.id);
        if (alive) log.push({ kind: "guard_rage", frame: fell, t: frames[fell].t, troop: d.troop, n: 1, x: Math.floor(alive[2]), y: Math.floor(alive[3]) });
      }
    }
    frames.forEach((f, i) => {
      for (const [id, x, y] of f.dk || []) {
        const d = guardDefs.find((g) => g.id === id); if (!d) continue;
        const info = r._info[d.troop] || {};
        log.push({ kind: "guard_down", frame: i, t: f.t, troop: d.troop, n: 1, x: Math.floor(x), y: Math.floor(y),
          blast: info.death_radius > 0, rage: !!info.death_rage });
      }
    });
  }
  const order = { deploy: 0, spell: 0, ability: 1, castle: 1, turn: 1, revive: 1, barrel: 1, knight: 1, wash: 1, sneeze: 1, defender: 2, tower: 2, giga: 2,
    stage: 2, guard_rage: 2, guard_down: 2 };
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

  // ---- town hall 8-9: spells by kind, walls a jump spell opened, bomb tower blasts.
  r._jumps = r._spells.filter((s) => s.effect === "jump" && Array.isArray(s.walls) && s.walls.length);
  r._freezes = r._spells.filter((s) => s.effect === "freeze");
  r._hasOrbs = frames.some((f) => f.ob);
  r._blasts = [];
  for (const b of B) if (b.death_radius > 0 && destroyedAt[b.id] >= 0)
    r._blasts.push({ id: b.id, frame: destroyedAt[b.id] + Math.max(1, Math.round((b.death_delay || 0) / tick)),
      x: b.x + b.size / 2, y: b.y + b.size / 2, radius: b.death_radius });

  // ---- town hall 10: inferno beams, miners going under and coming up.
  r._hasBeams = frames.some((f) => f.ib);
  const burrows = [], under = new Map();
  frames.forEach((f, i) => {
    for (const t of f.tr) {
      if (t.length <= 7) continue;
      const now = (t[7] & FLAG_UNDER) !== 0, was = under.get(t[0]);
      if (was !== undefined && was !== now) burrows.push({ frame: i, id: t[0], x: t[2], y: t[3], down: now });
      else if (was === undefined && now) burrows.push({ frame: i, id: t[0], x: t[2], y: t[3], down: true });
      under.set(t[0], now);
    }
  });
  r._burrows = burrows;
  r._burrowAt = bucket(burrows, (e) => e.frame, nF);

  // ---- town hall 11: eagle artilleries waking, electro dragon bolts, ice
  // golems freezing as they fall, hero banners and hero modes.
  r._banners = Array.isArray(S.banners) ? S.banners : [];
  // Each banner as a building-like record the page can draw ({hero}: who stands there).
  r._bannerArt = r._banners.map((bn) => ({ id: bn.id, name: bn.name || "hero_banner", category: "banner", x: bn.x, y: bn.y,
    size: bn.size || 2, hero: bn.hero || "" }));
  r._heroModes = S.hero_modes || {};
  r._eagles = B.filter((b) => b.activation > 0);
  r._eagleShock = (r._eagles[0] || {}).shock_radius || 3;
  // Troop type index -> the reach of its aura (the Grand Warden's).
  r._auraTypes = new Map();
  (S.troop_types || []).forEach((name, i) => { const info = r._info[name]; if (info && info.aura > 0) r._auraTypes.set(i, info.aura); });
  r._wakeAt = new Map();
  frames.forEach((f, i) => { for (const id of f.aw || []) if (!r._wakeAt.has(id)) r._wakeAt.set(id, i); });
  // A replay without "aw": an eagle (or a Giga Tesla) is awake from its first shot.
  for (const b of B) if ((b.activation > 0 || b.weapon) && !r._wakeAt.has(b.id)) {
    const i = frames.findIndex((f) => f.fd.some((row) => row[0] === b.id) || (f.ib || []).some((row) => row[0] === b.id));
    if (i >= 0) r._wakeAt.set(b.id, i);
  }
  // What the eagle artillery has counted so far, per frame ("wt"; 0 until something is down).
  r._weight = new Int32Array(nF);
  let wt = 0;
  frames.forEach((f, i) => { if (typeof f.wt === "number") wt = f.wt; r._weight[i] = wt; });
  r._hasWeight = frames.some((f) => typeof f.wt === "number");
  // Where the bolts of a falling electro dragon landed ("eb"; older replays: not known).
  const bolts = [];
  frames.forEach((f, i) => { for (const [id, x, y] of f.eb || []) bolts.push({ frame: i, id, x, y }); });
  r._hasDeathBolts = bolts.length > 0;
  r._boltAt = bucket(bolts, (e) => e.frame, nF);
  const chains = [];
  frames.forEach((f, i) => { for (const [id, ...ids] of f.ch || []) chains.push({ frame: i, id, ids }); });
  r._hasChains = chains.length > 0;
  r._chainAt = bucket(chains, (e) => e.frame, nF);
  // Ice golems freezing what is around them as they fall (not when thrown out).
  const bursts = [];
  frames.forEach((f, i) => {
    for (const d of deaths[i] || []) {
      const info = r._info[d.kind] || {};
      if (info.freeze > 0 && !(d.flags & DEATH_EJECTED))
        bursts.push({ frame: i, x: d.x, y: d.y, radius: info.freeze_radius || 0, seconds: info.freeze, defender: false });
    }
    for (const d of r._defDeaths[i] || []) {
      const info = r._info[d.kind] || {};
      if (info.freeze_defense > 0)
        bursts.push({ frame: i, x: d.x, y: d.y, radius: info.freeze_radius_defense || 0, seconds: info.freeze_defense, defender: true });
    }
  });
  for (const e of bursts) e.until = e.frame + Math.round(e.seconds / tick);
  r._iceBursts = bursts;
  // A golem's freeze holds defenses the way a freeze spell does (it is not one of the base's).
  for (const e of bursts) if (!e.defender) r._freezes.push({ frame: e.frame, until: e.until, x: e.x, y: e.y, radius: e.radius, golem: true });

  // ---- town hall 12: the Giga Tesla, siege machines, overgrowth.
  r._teslas = B.filter((b) => b.weapon);
  // Buildings whose fire is a beam ("ib": inferno towers, the Giga Tesla): their shots are not drawn apart.
  r._beamIds = new Set();
  for (const f of frames) for (const row of f.ib || []) r._beamIds.add(row[0]);
  // Tangled buildings: [from, to) frame spans per building id.
  r._tangles = new Map();
  frames.forEach((f, i) => {
    for (const [id, n] of f.og || []) {
      const spans = r._tangles.get(id) || [];
      const last = spans[spans.length - 1];
      if (last && i <= last[1]) last[1] = Math.max(last[1], i + n); else spans.push([i, i + n]);
      r._tangles.set(id, spans);
    }
  });
  // How many buildings are tangled at each frame (a cheap key for cached pictures).
  r._nTangled = new Int32Array(nF);
  for (const spans of r._tangles.values()) for (const [a, b] of spans) for (let i = a; i < Math.min(b, nF); i++) r._nTangled[i]++;
  // Battle blimp bombs.
  const drops = [];
  frames.forEach((f, i) => { for (const [id, x, y] of f.sb || []) drops.push({ frame: i, id, x, y }); });
  r._dropAt = bucket(drops, (e) => e.frame, nF);
  // Siege machines that broke apart: where, and the castle troops that came out there.
  r._breaks = [];
  frames.forEach((f, i) => {
    for (const d of deaths[i] || []) if (d.flags & DEATH_BROKE) r._breaks.push({ frame: i, id: d.id, x: d.x, y: d.y, kind: d.kind,
      castle: r._summons.filter((m) => m.castle && m.from === d.id).reduce((n, m) => n + (m.n || 1), 0) });
  });

  // ---- town hall 13: seeking shields, logs, recalls, the Giga Inferno.
  // Seeking shield throws: what each one hit, in order ([kind, id]).
  const shields = [];
  frames.forEach((f, i) => {
    for (const [id, ...rest] of f.rs || []) {
      const hits = [];
      for (let k = 0; k + 1 < rest.length; k += 2) hits.push([rest[k], rest[k + 1]]);
      shields.push({ frame: i, id, hits });
    }
  });
  r._shields = shields;
  r._shieldAt = bucket(shields, (e) => e.frame, nF);
  // Logs: where each was launched from, and the buildings it hit in order.
  const logs = [];
  frames.forEach((f, i) => { for (const [id, x, y, ...ids] of f.lg || []) logs.push({ frame: i, id, x, y, ids }); });
  r._logs = logs;
  r._logAt = bucket(logs, (e) => e.frame, nF);
  // Units a recall spell took back: when, and how many of each kind are back
  // in the army at each frame (until they are dropped again).
  r._recalls = [];
  frames.forEach((f, i) => { for (const d of deaths[i] || []) if (d.flags & DEATH_RECALLED) r._recalls.push({ frame: i, id: d.id, x: d.x, y: d.y, kind: d.kind }); });
  r._recalledIds = new Set(r._recalls.map((e) => e.id));
  r._recallAt = bucket(r._recalls, (e) => e.frame, nF);
  // Buildings whose blast slows (the Giga Inferno's).
  for (const bl of r._blasts) { const b = B[bl.id]; if (b && b.death_slow > 0) { bl.slow = b.death_slow; bl.until = bl.frame + Math.round((b.death_slow_time || 0) / tick); } }

  // ---- town hall 14: pets, builders, the electro titan, druids, the flame
  // flinger, ice blocks and the Giga Inferno's poison cloud.
  // Druids that turned into bears: where, and the bear that came out.
  r._turns = [];
  frames.forEach((f, i) => {
    for (const d of deaths[i] || []) if (d.flags & DEATH_TURNED) {
      const bear = r._summons.find((m) => m.from === d.id && Math.abs(m.frame - i) <= 1);
      r._turns.push({ frame: i, id: d.id, x: d.x, y: d.y, kind: d.kind, bear: bear ? bear.id : -1,
        into: bear ? bear.troop : (r._info[d.kind] || {}).turns_into || "bear" });
    }
  });
  r._turnAt = bucket(r._turns, (e) => e.frame, nF);
  r._bearOf = new Map();
  for (const e of r._turns) if (e.bear >= 0) r._bearOf.set(e.bear, e.id);
  // The builders of the armed builder's huts: the rows last written, carried on.
  r._hasBuilders = frames.some((f) => f.bu);
  r._builderRows = new Array(nF);
  let bu = [];
  frames.forEach((f, i) => { if (f.bu) bu = f.bu; r._builderRows[i] = bu; });
  // Repairs, flame flinger fires, poison clouds, titan aura hits, druid heal chains.
  const repairs = [], fires = [], clouds = [], pulses = [], healChains = [];
  frames.forEach((f, i) => {
    for (const [hut, id, hp] of f.rp || []) repairs.push({ frame: i, hut, id, hp });
    for (const [id, x, y] of f.ff || []) {
      const fire = (r._info[r._kind[id]] || {}).fire || [1.5, 0, 0];
      fires.push({ frame: i, id, x, y, radius: fire[0] || 1.5, until: i + Math.round((fire[1] || 0) / tick), dps: fire[2] || 0 });
    }
    // A firemite's fire (town hall 15): no pot flies, it is left where the firemite went off.
    for (const [x, y, radius, seconds] of f.fi || [])
      fires.push({ frame: i, id: -1 - fires.length, x, y, radius, until: i + Math.round(seconds / tick), dps: 0, mite: true });
    for (const [x, y, radius, seconds] of f.pc || []) clouds.push({ frame: i, x, y, radius, until: i + Math.round(seconds / tick) });
    for (const id of f.ea || []) pulses.push({ frame: i, id });
    for (const [id, ...ids] of f.hc || []) healChains.push({ frame: i, id, ids });
  });
  r._repairs = repairs; r._repairAt = bucket(repairs, (e) => e.frame, nF);
  r._fires = fires; r._fireAt = bucket(fires, (e) => e.frame, nF);
  r._clouds = clouds;
  r._pulseAt = bucket(pulses, (e) => e.frame, nF);
  r._hasHealChains = healChains.length > 0;
  r._healChainAt = bucket(healChains, (e) => e.frame, nF);
  // Troop type index -> an electro titan's aura ({radius, hits, every}).
  r._titanTypes = new Map();
  (S.troop_types || []).forEach((name, i) => { const info = r._info[name]; if (info && info.aura_hits > 0) r._titanTypes.set(i, info); });

  // ---- town hall 15: spell towers, the monolith, battle drill and diggy
  // stuns, the Dragon Duke's flame blower, revives, the phoenix's egg.
  // Spell tower casts: rage and invisibility on the tower, poison on a unit.
  r._casts = [];
  frames.forEach((f, i) => {
    for (const [id, x, y] of f.tc || []) {
      const b = B[id]; if (!b) continue;
      r._casts.push({ frame: i, id, x, y, mode: b.mode || "rage", radius: b.spell_radius || 4,
        until: i + Math.max(1, Math.round((b.spell_time || 0) / tick)) });
    }
  });
  r._castAt = bucket(r._casts, (e) => e.frame, nF);
  // Rage and invisibility from a tower act like the spells on its area (a poison one's cloud is in "pc").
  r._towerSpells = r._casts.filter((e) => e.mode !== "poison").map((e) => ({ frame: e.frame, until: e.until, x: e.x, y: e.y,
    radius: e.radius, effect: e.mode, name: `${e.mode}_spell`, tower: e.id }));
  // Buildings an invisibility tower hid: [from frame, to frame) spans per building.
  r._cloak = new Map();
  frames.forEach((f, i) => {
    for (const [id, left] of f.cl || []) {
      const spans = r._cloak.get(id) || [], last = spans[spans.length - 1], to = i + Math.max(1, left);
      if (last && i <= last[1]) last[1] = Math.max(last[1], to); else spans.push([i, to]);
      r._cloak.set(id, spans);
    }
  });
  // A battle drill (or diggy) coming up: where, and the buildings it stunned
  // (they are stunned for its "stun" seconds).
  r._surfaces = [];
  frames.forEach((f, i) => {
    for (const [id, ...ids] of f.su || []) {
      const kind = r._kind[id], info = r._info[kind] || {}, row = rowAt(r, i, id) || rowAt(r, Math.max(0, i - 1), id);
      r._surfaces.push({ frame: i, id, kind, ids, x: row ? row[2] : 0, y: row ? row[3] : 0, radius: info.stun_radius || 0 });
      for (const b of ids) addStun(b, i, i + Math.max(1, Math.round((info.stun || 1) / tick)));
    }
  });
  r._surfaceAt = bucket(r._surfaces, (e) => e.frame, nF);
  // The Dragon Duke's flame blower: who, which way.
  r._breaths = [];
  frames.forEach((f, i) => {
    for (const [id, angle] of f.fb || []) {
      const row = rowAt(r, i, id) || rowAt(r, Math.max(0, i - 1), id), info = r._info[r._kind[id]] || {};
      r._breaths.push({ frame: i, id, angle, x: row ? row[2] : 0, y: row ? row[3] : 0, cone: info.cone || [8, 60, 0] });
    }
  });
  r._breathAt = bucket(r._breaths, (e) => e.frame, nF);
  // Heroes back on their feet: by a revive spell (a new unit) or by the phoenix (the same one).
  r._revives = (r.revives || []).map((e) => ({ ...e, frame: Math.max(0, Math.min(nF - 1, e.frame | 0)) }));
  r._reviveAt = bucket(r._revives, (e) => e.frame, nF);
  r._revivedIds = new Set(r._revives.filter((e) => e.how === "spell").map((e) => e.id));
  // A Dragon Duke's fire heart: the blast where he fell.
  r._hearts = [];
  frames.forEach((f, i) => {
    for (const d of deaths[i] || []) { const info = r._info[d.kind] || {}; if (info.heart && !(d.flags & DEATH_RECALLED)) r._hearts.push({ frame: i, id: d.id, x: d.x, y: d.y, radius: info.heart[0] || 3 }); }
  });
  r._heartAt = bucket(r._hearts, (e) => e.frame, nF);
  // Furnaces that burnt out.
  r._spent = [];
  frames.forEach((f, i) => { for (const d of deaths[i] || []) if (d.flags & DEATH_SPENT) r._spent.push({ frame: i, id: d.id, x: d.x, y: d.y, kind: d.kind }); });
  r._spentAt = bucket(r._spent, (e) => e.frame, nF);
  // Phoenixes hatching: the frame a unit's egg flag goes.
  r._hatches = [];
  const eggs = new Set();
  frames.forEach((f, i) => {
    for (const t of f.tr) {
      const egg = t.length > 7 && (t[7] & FLAG_EGG) !== 0;
      if (egg) eggs.add(t[0]);
      else if (eggs.has(t[0])) { eggs.delete(t[0]); r._hatches.push({ frame: i, id: t[0], x: t[2], y: t[3], kind: r._kind[t[0]] }); }
    }
  });
  r._hatchAt = bucket(r._hatches, (e) => e.frame, nF);
  r._hasTh15 = r._hatches.length > 0 || r._casts.length > 0 || r._cloak.size > 0 || r._surfaces.length > 0 || r._breaths.length > 0 ||
    r._revives.length > 0 || r._hearts.length > 0 || r._spent.length > 0;

  // ---- town hall 16: ricochets, the multi-archer tower's archers, ruin
  // witches and their knights, troop launcher barrels, totems, spirit foxes.
  r._ricochets = [];
  frames.forEach((f, i) => { for (const [id, from, to] of f.rc || []) r._ricochets.push({ frame: i, id, from, to }); });
  r._ricochetAt = bucket(r._ricochets, (e) => e.frame, nF);
  // A multi-archer tower's targets ({tower id: [unit ids]}), carried on from the frame they last changed.
  r._archerAims = null;
  if (frames.some((f) => f.ma)) {
    r._archerAims = new Array(nF);
    let aims = new Map();
    frames.forEach((f, i) => {
      if (f.ma) {
        aims = new Map(aims);
        for (const [id, ...ids] of f.ma) { if (ids.length) aims.set(id, ids); else aims.delete(id); }
      }
      r._archerAims[i] = aims;
    });
  }
  // Ruin witches: the rubble each is on ({witch id: [building id, clearing]}), carried on.
  r._witchRows = null;
  r._clearFrom = new Map();          // building id -> the frame its witch started clearing it
  if (frames.some((f) => f.ru)) {
    r._witchRows = new Array(nF);
    let on = new Map();
    frames.forEach((f, i) => {
      if (f.ru) {
        on = new Map(on);
        for (const [witch, id, clearing] of f.ru) {
          if (id >= 0) on.set(witch, [id, clearing]); else on.delete(witch);
          if (id >= 0 && clearing && !r._clearFrom.has(id)) r._clearFrom.set(id, i);
        }
      }
      r._witchRows[i] = on;
    });
  }
  r._clears = clears;
  r._clearAt = bucket(clears, (e) => e.frame, nF);
  r._clearedAt = new Map(clears.map((e) => [e.id, e.frame]));
  // Knights rising: where, and the rubble each came out of.
  r._knights = [];
  for (const m of r._summons) if ((r._info[m.by] || {}).rubble === m.troop || (!r._info[m.by] && m.by === "ruin_witch")) {
    const c = clears.filter((e) => e.witch === m.from && e.frame <= m.frame).pop();
    for (let k = 0; k < (m.n || 1); k++) r._knights.push({ frame: m.frame, id: m.id + k, x: m.x, y: m.y, witch: m.from, rubble: c ? c.id : -1 });
  }
  r._knightAt = bucket(r._knights, (e) => e.frame, nF);
  r._knightRubble = new Map(r._knights.map((e) => [e.id, e.rubble]));
  // Barrels: where each landed, where its launcher stood, what came out of it.
  r._barrels = [];
  frames.forEach((f, i) => {
    for (const [id, x, y, siege] of f.br || []) {
      const row = rowAt(r, i, id) || rowAt(r, Math.max(0, i - 1), id), d = r.deploys.find((e) => e.id === id && !e.spell);
      const from = row ? [row[2], row[3]] : d ? [d.x, d.y] : [x, y];
      const ids = [];
      for (const m of r._summons) if (m.frame === i && m.from === id) for (let k = 0; k < (m.n || 1); k++) ids.push(m.id + k);
      r._barrels.push({ frame: i, id, x, y, from, ids, dropped: d ? d.frame : r._bornAt.has(id) ? r._bornAt.get(id) : 0,
        // The siege machine's name when the replay says (town hall 18 on), else what the thrower is.
        wagon: siege ? siege === "sky_wagon" : !!(r._info[r._kind[id]] || {}).wagon || r._kind[id] === "sky_wagon" });
    }
  });
  r._barrelAt = bucket(r._barrels, (e) => e.frame, nF);
  // Totems: where each landed, what it stunned, and the unit that stands there.
  r._totems = r._spells.filter((s) => s.effect === "totem").map((s) => ({ frame: s.frame, id: s.totem !== undefined ? s.totem : -1,
    x: s.x, y: s.y, radius: s.radius || 0, stunned: s.stunned || [] }));
  r._totemIds = new Set();
  for (const e of r._totems) if (e.id >= 0) r._totemIds.add(e.id);
  for (const [id, kind] of Object.entries(r._kind)) if ((r._info[kind] || {}).decoy) r._totemIds.add(+id);
  // A spirit fox hiding itself and its hero: when, who, until when.
  r._foxHides = [];
  r._foxHidden = new Map();          // unit id -> [from, to) frame spans it is hidden by a fox
  frames.forEach((f, i) => {
    for (const [fox, hero] of f.fx || []) {
      const hides = (r._info[r._kind[fox]] || {}).hides || [3, 6], until = i + Math.max(1, Math.round(hides[0] / tick));
      r._foxHides.push({ frame: i, fox, hero, until });
      for (const id of [fox, hero]) if (id >= 0) {
        const spans = r._foxHidden.get(id) || [], last = spans[spans.length - 1];
        if (last && i <= last[1]) last[1] = Math.max(last[1], until); else spans.push([i, until]);
        r._foxHidden.set(id, spans);
      }
    }
  });
  r._foxHideAt = bucket(r._foxHides, (e) => e.frame, nF);
  r._hasTh16 = r._ricochets.length > 0 || !!r._archerAims || !!r._witchRows || r._clears.length > 0 || r._knights.length > 0 ||
    r._barrels.length > 0 || r._totemIds.size > 0 || r._foxHides.length > 0;

  // ---- town hall 17: the inferno artillery's volleys and fire pools, the
  // giga bomb, the meteor golem coming apart and together, Sneezy's boogers.
  r._volleys = [];
  frames.forEach((f, i) => { for (const [id, ...ids] of f.av || []) r._volleys.push({ frame: i, id, ids }); });
  r._volleyAt = bucket(r._volleys, (e) => e.frame, nF);
  r._pools = [];
  frames.forEach((f, i) => {
    for (const [x, y, radius, seconds] of f.fp || []) r._pools.push({ frame: i, id: r._pools.length, x, y, radius, until: i + Math.round(seconds / tick) });
  });
  r._poolAt = bucket(r._pools, (e) => e.frame, nF);
  // A giga bomb going off: where, how far it reaches, and each unit it knocked back (from where to where).
  r._knocks = [];
  frames.forEach((f, i) => {
    for (const [id, ...ids] of f.kb || []) {
      const trap = r._traps[id]; if (!trap) continue;
      const units = [];
      for (const u of ids) {
        const a = rowAt(r, Math.max(0, i - 1), u), b = rowAt(r, i, u);
        if (a && b) units.push({ id: u, from: [a[2], a[3]], to: [b[2], b[3]], air: isFlying(r, b) });
      }
      r._knocks.push({ frame: i, trap: id, x: trap.x + (trap.size || 1) / 2, y: trap.y + (trap.size || 1) / 2, radius: trap.splash || 4, ids, units });
    }
  });
  r._knockAt = bucket(r._knocks, (e) => e.frame, nF);
  // The meteor golem: each throw (from where it stood to where the meteormite
  // landed), each time it came apart, and each time two halves joined again.
  r._hurls = [];
  frames.forEach((f, i) => {
    for (const [id, x, y] of f.mh || []) {
      const g = rowAt(r, Math.max(0, i - 1), id) || rowAt(r, i, id);
      r._hurls.push({ frame: i, id, x, y, from: g ? [g[2], g[3]] : [x, y] });
    }
  });
  r._hurlAt = bucket(r._hurls, (e) => e.frame, nF);
  r._splits = []; r._joins = [];
  r._meteorOf = new Map();           // unit id -> how it came about ({how: "thrown" | "stayed" | "joined", by})
  frames.forEach((f, i) => {
    for (const [id, thrown, stayed] of f.ms || []) {
      const d = (deaths[i] || []).find((e) => e.id === id), t = rowAt(r, i, stayed);
      r._splits.push({ frame: i, id, thrown, stayed, x: d ? d.x : t ? t[2] : 0, y: d ? d.y : t ? t[3] : 0 });
      r._meteorOf.set(thrown, { how: "thrown", by: id }); r._meteorOf.set(stayed, { how: "stayed", by: id });
    }
    for (const [id, a, b] of f.mj || []) {
      const t = rowAt(r, i, id);
      r._joins.push({ frame: i, id, a, b, x: t ? t[2] : 0, y: t ? t[3] : 0 });
      r._meteorOf.set(id, { how: "joined", by: b });
    }
  });
  r._splitAt = bucket(r._splits, (e) => e.frame, nF);
  r._joinAt = bucket(r._joins, (e) => e.frame, nF);
  r._rejoined = new Set(r._joins.map((e) => e.id));
  r._hasWalkers = frames.some((f) => f.mw);
  // Sneezy sneezing: where she was, the booger that came out.
  r._sneezes = [];
  for (const m of r._summons) if ((r._info[m.by] || {}).boogers === m.troop || (!r._info[m.by] && m.troop === "booger"))
    r._sneezes.push({ frame: m.frame, id: m.id, from: m.from === undefined ? -1 : m.from, x: m.x, y: m.y });
  r._sneezeAt = bucket(r._sneezes, (e) => e.frame, nF);
  r._heroics = r._spells.filter((s) => s.effect === "heroic");
  r._hasTh17 = r._volleys.length > 0 || r._pools.length > 0 || r._knocks.length > 0 || r._hurls.length > 0 || r._splits.length > 0 ||
    r._joins.length > 0 || r._hasWalkers || r._sneezes.length > 0 || r._heroics.length > 0 ||
    B.some((b) => b.artillery || b.arc > 0 || b.bursts) || (S.traps || []).some((t) => t.visible);

  // ---- town hall 18 and 19: guardians at their posts, the logger's logs,
  // revenge tower stages, super wizard tower bolts, spikes, the town hall's troops.
  r._guardianIds = new Set(r._defs.filter((d) => (r._info[d.troop] || {}).guardian).map((d) => d.id));
  r._guardianPost = new Map(r._defs.filter((d) => r._guardianIds.has(d.id)).map((d) => [d.id, d.home]));
  r._hallIds = new Set(B.filter((b) => b.hall_troops || (b.category === "town_hall" && (b.garrison || []).length)).map((b) => b.id));
  r._hallTroopIds = new Set(r._defs.filter((d) => r._hallIds.has(d.home)).map((d) => d.id));
  r._stageRows = [];
  frames.forEach((f, i) => { for (const [id, k] of f.rg || []) r._stageRows.push({ frame: i, id, stage: k }); });
  r._stageAt = bucket(r._stageRows, (e) => e.frame, nF);
  r._zaps = [];
  frames.forEach((f, i) => { for (const [id, ...ids] of f.zp || []) r._zaps.push({ frame: i, id, ids }); });
  r._zapAt = bucket(r._zaps, (e) => e.frame, nF);
  r._spikes = [];
  frames.forEach((f, i) => { for (const [id, unit, dmg] of f.sk || []) r._spikes.push({ frame: i, id, unit, dmg }); });
  r._spikeAt = bucket(r._spikes, (e) => e.frame, nF);
  r._glogs = [];
  frames.forEach((f, i) => { for (const [id, x, y, ex, ey, ...ids] of f.gl || []) r._glogs.push({ frame: i, id, x, y, ex, ey, ids }); });
  r._glogAt = bucket(r._glogs, (e) => e.frame, nF);
  // A guardian falling: the longshot's blast; the smasher's rage, which lasts on the ground like a rage spell.
  r._guardDowns = []; r._guardRages = [];
  frames.forEach((f, i) => {
    for (const [id, x, y] of f.dk || []) {
      if (!r._guardianIds.has(id)) continue;
      const kind = r._defKind[id], info = r._info[kind] || {};
      r._guardDowns.push({ frame: i, id, kind, x, y, radius: info.death_radius || 0, air: !!info.death_air });
      if (info.death_rage) r._guardRages.push({ frame: i, until: i + Math.round(info.death_rage[1] / tick), x, y,
        radius: info.death_rage[0], effect: "rage", name: "rage_spell", guardian: kind });
    }
  });
  r._guardDownAt = bucket(r._guardDowns, (e) => e.frame, nF);
  r._hasTh18 = r._guardianIds.size > 0 || r._stageRows.length > 0 || r._zaps.length > 0 || r._glogs.length > 0 ||
    B.some((b) => b.stage_at || b.zap || b.guardian);
  r._hasTh19 = r._spikes.length > 0 || r._hallTroopIds.size > 0 || B.some((b) => b.spikes || b.hall_troops || b.scatter_both);

  r._prep = true;
  return r;
}

// Town hall 16 lookups.
// A multi-archer tower's targets at frame f ([] when none).
function archersAt(r, f, id) {
  return (r._archerAims && r._archerAims[f] && r._archerAims[f].get(id)) || [];
}
// The rubble ruin witch `id` is on at frame f: [building id, clearing] or null.
function witchAt(r, f, id) {
  return (r._witchRows && r._witchRows[f] && r._witchRows[f].get(id)) || null;
}
// How much of building `id`'s rubble is left at frame f: 1 untouched, 0 cleared (a ruin witch took it).
function rubbleLeft(r, f, id) {
  const done = r._clearedAt && r._clearedAt.get(id);
  if (done === undefined) return 1;
  if (f >= done) return 0;
  const from = r._clearFrom.get(id);
  if (from === undefined || f < from) return 1;
  return 1 - (f - from) / Math.max(1, done - from);
}
// Town hall 18 lookups.
// The stage a revenge tower is in at frame f (0: not yet doing anything; -1: not a revenge tower).
function stageAt(r, f, id) {
  const b = r._byId[id];
  if (!b || !b.stage_at) return -1;
  let k = 0;
  for (const e of r._stageRows || []) if (e.id === id && e.frame <= f) k = e.stage;
  return k;
}
// Is a spiky tower awake at frame f (an attacker came in range and its spin-up is over)?
const spikyAwakeAt = (r, f, id) => awakeAt(r, f, id);
// Town hall 17 lookups.
// Fire pools burning at frame f.
function poolsAt(r, f) {
  return (r._pools || []).filter((e) => e.frame <= f && f < e.until);
}
// Meteormites walking back to their other half at frame f: [[walker id, other id]].
function walkersAt(r, f) {
  return (r.frames[f] && r.frames[f].mw) || [];
}
// Is unit `id` hidden by its spirit fox at frame f?
function foxHiddenAt(r, f, id) {
  const spans = r._foxHidden && r._foxHidden.get(id);
  if (!spans) return false;
  for (const [a, b] of spans) if (f >= a && f < b) return true;
  return false;
}

// A pet that came out with its hero, or the bear a druid turned into (not
// something a hero's ability brought).
function isPetOrBear(r, m) {
  if ((r._info[m.troop] || {}).pet) return true;
  const from = r._kind && r._kind[m.from];
  return !!(from && (r._info[from] || {}).turns_into === m.troop);
}
// The builders out at frame f ([hut id, x, y, building id, busy]); a builder
// whose hut has fallen is gone.
function buildersAt(r, f) {
  const rows = (r._builderRows && r._builderRows[f]) || [];
  return rows.filter((row) => !r._byId[row[0]] || hpAt(r, f, row[0]) > 0);
}
// Flame flinger fires burning at frame f.
function firesAt(r, f) {
  return (r._fires || []).filter((e) => e.frame <= f && f < e.until);
}
// Poison clouds hanging at frame f.
function cloudsAt(r, f) {
  return (r._clouds || []).filter((e) => e.frame <= f && f < e.until);
}

// What a summoned-only unit comes out of: the troop whose "splits_into" or
// "summons" names it, else the table above ("" = not known).
function summonerOf(r, name) {
  for (const k of Object.keys(r._info || {})) {
    const info = r._info[k];
    if (info && (info.splits_into === name || info.summons === name)) return k;
  }
  return SUMMONED_BY[name] || "";
}

// Frames since building `id` last lost hit points, at frame f (Infinity: not yet).
function sinceHit(r, f, id) {
  const hits = r._hitFrames[id];
  if (!hits || !hits.length || hits[0] > f) return Infinity;
  let lo = 0, hi = hits.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (hits[mid] <= f) lo = mid; else hi = mid - 1; }
  return f - hits[lo];
}
// Is wall `id` open to ground troops at frame f (a jump spell is on it)?
function jumpedAt(r, f, id) {
  for (const s of r._jumps) if (s.frame <= f && f <= s.until && s.walls.includes(id)) return true;
  return false;
}
// Is building b frozen at frame f: stunned while a freeze spell that reaches it lasts?
function frozenAt(r, f, b) {
  if (!r._freezes.length || !stunnedAt(r, f, b.id)) return false;
  for (const s of r._freezes) {
    if (s.frame > f || f > s.until) continue;
    const dx = Math.max(b.x - s.x, 0, s.x - (b.x + b.size)), dy = Math.max(b.y - s.y, 0, s.y - (b.y + b.size));
    if (dx * dx + dy * dy <= s.radius * s.radius) return true;
  }
  return false;
}

// Is eagle artillery (or Giga Tesla) `id` awake at frame f? (Neither: always.)
function awakeAt(r, f, id) {
  const b = r._byId[id];
  if (!b || !(b.activation > 0 || b.weapon || b.spikes)) return true;
  const at = r._wakeAt.get(id);
  return at !== undefined && at <= f;
}
// Is building `id` tangled by an overgrowth spell at frame f?
function tangledAt(r, f, id) {
  const spans = r._tangles && r._tangles.get(id);
  if (!spans) return false;
  for (const [a, b] of spans) if (f >= a && f < b) return true;
  return false;
}
// What the eagle artillery has counted by frame f (0 when the replay does not say).
const weightAt = (r, f) => (r._weight && r._weight[f]) || 0;
// The hero who stands at a banner (by its id), or "".
function bannerHero(r, id) {
  const b = r._banners.find((x) => x.id === id);
  return (b && b.hero) || "";
}

// The row of troop `id` in frame f (null if it is not on the field). Rows are
// in order of id, so this is a binary search (with a plain search to fall back on).
function rowAt(r, f, id) {
  const rows = r.frames[f] ? r.frames[f].tr : null;
  if (!rows || !rows.length) return null;
  let lo = 0, hi = rows.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1, v = rows[mid][0];
    if (v === id) return rows[mid];
    if (v < id) lo = mid + 1; else hi = mid - 1;
  }
  return rows.find((t) => t[0] === id) || null;
}
// The inferno beams at frame f, by tower id: {heat, ids: [troop ids]}.
function beamsAt(r, f) {
  const out = new Map();
  for (const [id, heat, ...ids] of (r.frames[f] && r.frames[f].ib) || []) out.set(id, { heat, ids });
  return out;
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

// Is building `id` hidden by an invisibility tower at frame f?
function cloakedAt(r, f, id) {
  const spans = r._cloak && r._cloak.get(id);
  if (!spans) return false;
  for (const [a, b] of spans) if (f >= a && f < b) return true;
  return false;
}
// The spell tower casts acting at frame f (a poison one's cloud is drawn with the clouds).
function castsAt(r, f) {
  return (r._casts || []).filter((e) => e.frame <= f && f < e.until);
}
// Is a spell tower recharging at frame f (it cast, and has not got its spell back)?
function rechargingAt(r, f, id) {
  const b = r._byId[id]; if (!b || !b.tower) return false;
  const tick = r.static.tick || 0.1;
  for (const e of r._casts || []) if (e.id === id && e.frame <= f && f < e.frame + Math.round((b.recharge || 0) / tick)) return true;
  return false;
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
// Units that did not come from the army are counted under what brought them,
// when that is known and in the army: `brought` = {unit name: alive}, so the
// skeletons a witch raised show under the witch and a lava hound's pups under
// it. Others (an older replay that does not say) keep their own row.
function armyAt(r, f) {
  const out = {}, army = r.static.army;
  const row = (k) => (out[k] = out[k] || { alive: 0, deployed: 0, army: army[k] || 0, spell: isSpell(r, k) });
  for (const k of Object.keys(army)) row(k);
  for (const d of r.deploys) if (d.frame <= f && !d.summoned) row(d.troop).deployed++;
  // Units a recall spell took back are in the army again ("recalled": how many
  // of those wait to be dropped again).
  for (const e of r._recalls || []) if (e.frame <= f) {
    const n = row(e.kind);
    n.deployed--; n.recalled = (n.recalled || 0) + 1;
  }
  for (const d of r.deploys) if (d.back && d.frame <= f && out[d.troop] && out[d.troop].recalled) out[d.troop].recalled--;
  for (const k of Object.keys(out)) if (out[k].recalled === 0) delete out[k].recalled;
  for (const t of r.frames[f].tr) {
    const k = typeName(r, t), by = r._summonedBy[t[0]];
    if (r._rejoined && r._rejoined.has(t[0]) && k in army) { row(k).alive++; continue; }    // a meteor golem whole again
    if (r._castleIds && r._castleIds.has(t[0]) && !(by in army)) {
      // Clan castle troops dropped without a siege machine: under the castle.
      const n = row("clan_castle");
      n.castle = true;
      n.brought = n.brought || {};
      n.brought[k] = (n.brought[k] || 0) + 1;
    } else if (by && by in army) {
      const n = row(by);
      n.brought = n.brought || {};
      n.brought[k] = (n.brought[k] || 0) + 1;
    } else if (isSummoned(t) || by) {
      const n = row(k);
      n.summoned = (n.summoned || 0) + 1;
      if (by) n.by = by;
    } else row(k).alive++;
  }
  // The castle troops still inside: on the siege machine that carries them (the
  // first one dropped), or in the castle when the army has none.
  const inside = r._castleTroops.length - (r._castleOut ? r._castleOut[f] : 0);
  if (inside > 0) {
    const first = r._carrierDeploy && r._carrierDeploy.carries ? (r._carrierDeploy.frame <= f ? r._carrierDeploy : null)
      : r.deploys.find((d) => d.frame <= f && !d.spell && r._info[d.troop] && r._info[d.troop].siege);
    const carrier = first ? first.troop : Object.keys(army).find((k) => army[k] > 0 && r._info[k] && r._info[k].siege);
    const n = row(carrier || "clan_castle");
    if (!carrier) n.castle = true;
    n.carries = inside;
  }
  for (const k of Object.keys(out)) if (r._info[k] && r._info[k].hero) {
    out[k].hero = true;
    out[k].ability = r._abilities.some((a) => a.hero === k && a.frame <= f) ? "used" : out[k].deployed ? "ready" : null;
  }
  return out;
}
// The base's own units at a frame: per name {alive, out, total, hero}: how
// many are on the field, how many have come out so far, how many it has.
// The town hall's own troops (town hall 19) are counted apart, keyed
// "name@town_hall" (hall: true); a guardian says so (guardian: true).
function defendersAt(r, f) {
  const out = {};
  const hall = r._hallTroopIds || new Set(), inHall = {};
  for (const b of r._byId || []) if (r._hallIds && r._hallIds.has(b.id)) for (const g of b.garrison || []) inHall[g[0]] = (inHall[g[0]] || 0) + 1;
  const row = (k) => (out[k] = out[k] || { alive: 0, out: 0, total: r._defTotal[k] || 0, hero: false });
  for (const k of Object.keys(r._defTotal)) {
    const own = (r._defTotal[k] || 0) - (inHall[k] || 0);
    if (own > 0 || !inHall[k]) row(k).total = own > 0 ? own : r._defTotal[k];
  }
  for (const k of Object.keys(inHall)) Object.assign(row(`${k}@town_hall`), { total: inHall[k], hall: true, troop: k });
  const key = (id, k) => (hall.has(id) ? `${k}@town_hall` : k);
  for (const d of r._defs) if (d.frame <= f) {
    const n = row(key(d.id, d.troop)); n.out++;
    if (d.hero) n.hero = true;
    if (hall.has(d.id)) { n.hall = true; n.troop = d.troop; }
    if ((r._info[d.troop] || {}).guardian) n.guardian = true;
  }
  for (const d of r.frames[f].df || []) row(key(d[0], typeName(r, d))).alive++;
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { prepareReplay, unpackReplay, typeName, troopInfo, isFlying, isBoosted, isSummoned, isSpell, hpAt,
    trapStateAt, trapPosAt, stunnedAt, hiddenAt, lastingAt, trapEventAt, armyAt, defendersAt, shotProgress, shotOrigin,
    troopFlag, defenderFlag, summonerOf, jumpedAt, frozenAt, sinceHit, rowAt, beamsAt, awakeAt, bannerHero,
    tangledAt, weightAt, buildersAt, firesAt, cloudsAt, isPetOrBear, cloakedAt, castsAt, rechargingAt,
    archersAt, witchAt, rubbleLeft, foxHiddenAt, poolsAt, walkersAt, stageAt, spikyAwakeAt, FLAG_BURNING, FLAG_HEROIC, DEATH_SPLIT, DEATH_JOINED, FLAG_WASHED, FLAG_EGG, FLAG_ANGRY, DEATH_SPENT, FLAG_ICED, DEATH_TURNED, FLAG_VENOM, DEATH_BROKE, FLAG_WARDED, DEATH_RECALLED, SHIELD_BUILDING, SHIELD_UNIT,
    FLAG_SHIELDED, FLAG_IMMUNE, TRAP_ARMED, TRAP_TRIGGERED, TRAP_SPENT, DEATH_EJECTED, DEATH_EXPLODED, DEATH_VANISHED, FLAG_FLYING, FLAG_BOOSTED,
    FLAG_SUMMONED, FLAG_HASTED, FLAG_FROZEN, FLAG_POISONED, FLAG_HIDDEN, FLAG_SLOWED, FLAG_TANTRUM, FLAG_UNDER, FLAG_CLONE,
    HEAL_MOVING, HEAL_ON, HEAL_PULSE, HIT_DEFENDER, HIT_TROOP };
}
