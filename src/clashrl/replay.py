"""Record attacks tick by tick and bake them into a standalone HTML replay viewer.

A replay is plain JSON: a static description of the base plus one compact
frame per sim tick. The viewer (replay_viewer.html) can then scrub freely,
because every frame is stored, not just the moments the agent acted.

Replay format (everything marked "optional" may be missing: old replays, and
replays of a sim without that feature, still load):

    {"label", "seed", "result": {"destruction", "stars", "th_destroyed", "time"},
     "static": {"map_size", "tick", "troop_types": [name], "army": {name: n},
                "troop_info": {name: {"flying", "range", "housing", "splash",
                                      "death_radius", "suicide"}},
                "spell_info": {name: {"radius", "housing", "stun", "damage"}},   optional
                "buildings": [{"id", "name", "category", "x", "y", "size",
                               "level", "range", "min_range", "splash",
                               "air", "ground"}],
                "traps": [{"id", "name", "x", "y", "level", "trigger_radius",   optional
                           "splash", "delay", "speed", "air", "ground"}],
                "projectiles": bool},      optional: the sim reported shots in flight
     "deploys": [{"frame", "t", "troop", "x", "y", "id"}          a troop, or
                 {"frame", "t", "troop", "x", "y", "spell": true, "level", "radius"}],
     "spells": [{"frame", "t", "name", "level", "x", "y", "radius",             optional
                 "stun", "stunned": [building id]}],
     "frames": [{"t", "d": destruction, "s": stars,
                 "b":  [[building id, hp fraction]]      only the ones that changed
                 "tr": [[id, type index, x, y, hp fraction, target id, wall id, flags]]
                                                         flags: 1 = flying
                 "sh": [[defense id, troop id]]          who each defense aims at
                 "fd": [[defense id, troop id, x, y]]    defense shots this tick
                 "ft": [[troop id, building id, x, y, exploded]]  troop hits this tick
                 # The rest are optional and left out of a frame when empty.
                 "tp": [[trap id, state, px, py, triggered at, troop id]]
                                                         traps that changed: state is
                                                         0 armed, 1 triggered, 2 spent;
                                                         px, py is where it is now (an
                                                         air bomb flies to its target)
                 "dd": [[troop id, x, y, flags]]         troops that died this tick;
                                                         flags: 1 = thrown out by a
                                                         spring trap, 2 = blew itself up
                 "bs": [[building id, seconds]]          defenses that are stunned
                 "pj": [[id, x, y, target x, target y, kind, splash, start x, start y]]
                                                         shots in flight (kind = name of
                                                         what fired it; the start is
                                                         there only when the sim says)
                }]}

A trap is hidden until something sets it off, so the viewer only shows the
ones a frame has revealed unless asked to show all of them. Spells never
become troops: they are listed in "spells" and also in "deploys" (marked
"spell"), in the order things were dropped.

The recorder only relies on the long-standing parts of the sim (World.buildings /
troops / time / destruction / stars and the basic Building and Troop fields);
everything else (traps, spells, flying, stun, projectiles) is read with a
default, so a sim with or without those features can be recorded.

Two ways to record:

    replay = record_episode(env, agent, seed, label)      # an agent playing the env

    rec = Recorder(world)                                  # or any World you drive yourself
    rec(world)                                             #   frame 0, then once after every world.step()
    replay = rec.replay(label)

    write_viewer([replay, ...], "renders/replay.html")
"""

from __future__ import annotations

from pathlib import Path

from .web import embed_json, inline_shared

VIEWER_TEMPLATE = Path(__file__).parent / "replay_viewer.html"
DATA_PLACEHOLDER = "/*__REPLAY_DATA__*/null"

_FLYING_FLAGS = ("flying", "is_flying", "is_air", "air", "flies")

# Troop row flags ("tr") and death flags ("dd").
FLAG_FLYING = 1
DEATH_EJECTED, DEATH_EXPLODED = 1, 2
# Trap states as stored in "tp".
TRAP_ARMED, TRAP_TRIGGERED, TRAP_SPENT = 0, 1, 2
_TRAP_STATES = {"armed": TRAP_ARMED, "triggered": TRAP_TRIGGERED, "spent": TRAP_SPENT}


def _is_building(obj) -> bool:
    """True for sim buildings (as opposed to troops), whatever a target may be."""
    return obj is not None and hasattr(getattr(obj, "stats", None), "category")


def _building_id(obj) -> int:
    return int(obj.id) if _is_building(obj) else -1


def _alive(obj) -> bool:
    return bool(getattr(obj, "alive", True))


def _num(obj, name: str, default: float = 0.0) -> float:
    try:
        return float(getattr(obj, name, default))
    except (TypeError, ValueError):
        return default


def _r2(v) -> float:
    """A position rounded for the replay, as a plain float (the sim's can be numpy scalars)."""
    return round(float(v), 2)


def _hp_fraction(obj) -> float:
    full = _num(obj.stats, "hp", 0.0)
    return round(max(0.0, min(1.0, obj.hp / full)), 3) if full > 0 else float(obj.hp > 0)


def _flying(stats) -> bool:
    return any(bool(getattr(stats, k, False)) for k in _FLYING_FLAGS)


def _troop_flies(t) -> bool:
    """Per troop when the sim says so, otherwise whatever its type does."""
    own = getattr(t, "flying", None)
    return bool(own) if own is not None else _flying(t.stats)


def _trap_state(trap) -> int:
    state = getattr(trap, "state", None)
    if state in _TRAP_STATES:
        return _TRAP_STATES[state]
    if isinstance(state, int) and not isinstance(state, bool) and 0 <= state <= 2:
        return state
    return TRAP_ARMED if getattr(trap, "armed", True) else TRAP_SPENT


def _traps(w) -> list:
    traps = getattr(w, "traps", None)
    return list(traps) if traps else []


def _spell_info(name: str, level: int = 1) -> dict | None:
    """What the data files say about a spell, or None if `name` is not one."""
    try:
        from . import stats

        if not stats.is_spell(name):
            return None
        sp = stats.spell(name, level)
    except Exception:
        return None
    return {"radius": _num(sp, "radius"), "housing": _num(sp, "housing", 1.0),
            "stun": _num(sp, "stun"), "damage": _num(sp, "damage"), "level": int(_num(sp, "level", level))}


def _static(w, troop_types: list[str] | None = None, troop_info: dict | None = None) -> dict:
    from .world import MAP_SIZE, TICK

    if troop_types is None:
        troop_types = _env_troop_types()

    buildings = []
    for b in w.buildings:
        st = b.stats
        buildings.append({
            "id": b.id, "name": st.name, "category": getattr(st, "category", "other"),
            "x": b.x, "y": b.y, "size": int(getattr(st, "size", 1)),
            "level": int(getattr(st, "level", 1)),
            "range": _num(st, "range"), "min_range": _num(st, "min_range"),
            "splash": _num(st, "splash_radius"),
            "air": bool(getattr(st, "hits_air", False)), "ground": bool(getattr(st, "hits_ground", True)),
        })
    traps = []
    for i, trap in enumerate(_traps(w)):
        st = trap.stats
        traps.append({
            "id": i, "name": st.name, "x": int(trap.x), "y": int(trap.y),
            "level": int(getattr(st, "level", 1)),
            "trigger_radius": _num(st, "trigger_radius"), "splash": _num(st, "splash_radius"),
            "delay": _num(st, "delay"), "speed": _num(st, "speed"),
            "air": bool(getattr(st, "hits_air", False)), "ground": bool(getattr(st, "hits_ground", True)),
        })
    army = getattr(w, "army_total", None)
    if not isinstance(army, dict):
        # Fall back to what was actually deployed.
        army = {}
        for t in w.troops:
            army[t.stats.name] = army.get(t.stats.name, 0) + 1
    levels = getattr(w, "troop_levels", None)
    levels = levels if isinstance(levels, dict) else {}
    spell_info = {}
    for name in army:
        info = _spell_info(str(name), levels.get(name, 1))
        if info is not None:
            spell_info[str(name)] = info
    return {
        "map_size": MAP_SIZE,
        "tick": TICK,
        "troop_types": list(troop_types),
        "troop_info": troop_info or {},
        "spell_info": spell_info,
        "buildings": buildings,
        "traps": traps,
        "army": {str(k): int(v) for k, v in army.items()},
    }


def _projectile_start(p) -> list[float]:
    """Where a shot was fired from, if the sim object says so ([] otherwise)."""
    src = getattr(p, "source", None)
    if src is not None and hasattr(src, "cx") and hasattr(src, "cy"):
        return [_r2(src.cx), _r2(src.cy)]
    for kx, ky in (("start_x", "start_y"), ("source_x", "source_y"), ("sx", "sy"), ("x0", "y0")):
        if hasattr(p, kx) and hasattr(p, ky):
            return [_r2(_num(p, kx)), _r2(_num(p, ky))]
    return []


class Recorder:
    """Call it with the world once per tick; it collects the frames of a replay."""

    def __init__(self, w, troop_types: list[str] | None = None):
        self.w = w
        self.frames: list[dict] = []
        self.deploys: list[dict] = []
        self.spells: list[dict] = []
        # Type names by index. Starts from the env's list (so indices match
        # older replays) and grows when the sim fields a troop it did not list.
        self.troop_types: list[str] = list(_env_troop_types() if troop_types is None else troop_types)
        self.troop_info: dict[str, dict] = {}
        self._hp: dict[int, float] = {}
        self._n_troops = 0
        self._n_spells = 0
        self._exploded: set[int] = set()
        self._dead: set[int] = set()
        self._trap: dict[int, tuple] = {}
        # Shots in flight: id(sim object) -> (our id, the object). Holding the
        # object keeps its id() from being reused while it is listed.
        self._shots: dict[int, tuple[int, object]] = {}
        self._next_shot = 0
        self.has_projectiles = False

    def _type_index(self, t) -> int:
        name = t.stats.name
        if name not in self.troop_types:
            self.troop_types.append(name)
        if name not in self.troop_info:
            st = t.stats
            dies_with_a_bang = _num(st, "death_damage") > 0
            self.troop_info[name] = {
                "flying": _flying(st), "range": _num(st, "range"), "housing": _num(st, "housing", 1.0),
                "splash": _num(st, "splash_radius"),
                "death_radius": _num(st, "death_radius") if dies_with_a_bang else 0.0,
                "suicide": bool(getattr(st, "suicide", False)),
            }
        return self.troop_types.index(name)

    def _new_spells(self, w) -> None:
        """Spells cast since the last frame. They never show up in w.troops."""
        cast = getattr(w, "spells_cast", None) or ()
        for sp in cast[self._n_spells:]:
            name = str(getattr(sp, "name", "spell"))
            level = int(_num(sp, "level", 1))
            x, y, radius = _num(sp, "x"), _num(sp, "y"), _num(sp, "radius")
            when = round(_num(sp, "time", w.time), 1)
            info = _spell_info(name, level) or {}
            stun = info.get("stun", 0.0)
            # The sim stuns the defenses a strike leaves standing, usually for
            # less than the tick between two frames, so it is worked out here.
            stunned = []
            if stun > 0:
                for b in w.buildings:
                    st = b.stats
                    if not (getattr(st, "is_defense", False) and _alive(b)) or getattr(st, "lightning_immune", False):
                        continue
                    size = int(getattr(st, "size", 1))
                    dx = max(b.x - x, 0.0, x - (b.x + size))
                    dy = max(b.y - y, 0.0, y - (b.y + size))
                    if dx * dx + dy * dy <= radius * radius:
                        stunned.append(int(b.id))
            frame = len(self.frames)
            self.spells.append({
                "frame": frame, "t": when, "name": name, "level": level,
                "x": _r2(x), "y": _r2(y), "radius": radius, "stun": stun, "stunned": stunned,
            })
            self.deploys.append({
                "frame": frame, "t": when, "troop": name, "x": _r2(x), "y": _r2(y),
                "spell": True, "level": level, "radius": radius,
            })
        self._n_spells = len(cast)

    def _trap_changes(self, w) -> list:
        changed = []
        for i, trap in enumerate(_traps(w)):
            state = _trap_state(trap)
            px = _r2(_num(trap, "px", _num(trap, "x") + 0.5))
            py = _r2(_num(trap, "py", _num(trap, "y") + 0.5))
            # A trap nothing has been recorded for yet is armed, on its own tile.
            key = (state, px, py)
            if key == self._trap.get(i, (TRAP_ARMED, _num(trap, "x") + 0.5, _num(trap, "y") + 0.5)):
                continue
            self._trap[i] = key
            at = getattr(trap, "triggered_at", None)
            target = getattr(trap, "target", None)
            changed.append([i, state, px, py, -1 if at is None else round(float(at), 1),
                            int(getattr(target, "id", -1)) if target is not None else -1])
        return changed

    def _projectiles(self, w) -> list:
        shots = getattr(w, "projectiles", None)
        if shots is None:
            return []
        self.has_projectiles = True
        rows, seen = [], {}
        for p in shots:
            known = self._shots.get(id(p))
            if known is None:
                known = (self._next_shot, p)
                self._next_shot += 1
            seen[id(p)] = known
            rows.append([known[0], _r2(_num(p, "x")), _r2(_num(p, "y")),
                         _r2(_num(p, "target_x", _num(p, "x"))), _r2(_num(p, "target_y", _num(p, "y"))),
                         str(getattr(p, "kind", "")), _num(p, "splash"), *_projectile_start(p)])
        self._shots = seen
        return rows

    def __call__(self, w) -> None:
        # New troops since the last frame are deploy events.
        for t in w.troops[self._n_troops:]:
            self._type_index(t)
            self.deploys.append({
                "frame": len(self.frames), "t": round(_num(t, "deployed_at", w.time), 1),
                "troop": t.stats.name, "x": _r2(t.x), "y": _r2(t.y), "id": int(t.id),
            })
        self._n_troops = len(w.troops)
        self._new_spells(w)

        # Buildings: only record HP that changed (the viewer accumulates).
        changed = []
        stunned = []
        for b in w.buildings:
            hp = _hp_fraction(b)
            if hp != self._hp.get(b.id):
                self._hp[b.id] = hp
                changed.append([b.id, hp])
            stun = _num(b, "stun")
            if stun > 0 and hp > 0:
                stunned.append([b.id, round(stun, 2)])

        troops = []
        deaths = []
        for t in w.troops:
            if _alive(t):
                troops.append([
                    t.id, self._type_index(t),
                    _r2(t.x), _r2(t.y), _hp_fraction(t),
                    _building_id(getattr(t, "target", None)),
                    _building_id(getattr(t, "blocking_wall", None)),
                    FLAG_FLYING if _troop_flies(t) else 0,
                ])
            elif t.id not in self._dead:
                self._dead.add(t.id)
                self._type_index(t)
                flags = DEATH_EJECTED if getattr(t, "ejected", False) else 0
                deaths.append([t.id, _r2(t.x), _r2(t.y), flags])

        shots = []
        # Attacks that happened this tick (for projectile/explosion animation).
        # The sim resets cooldown to exactly attack_speed on the tick something
        # attacks, so that equality marks a shot.
        # Dead units stop updating, so their cooldown freezes: only live ones
        # count, plus a suicide troop exactly once, on the tick it explodes.
        fired = []
        for b in w.buildings:
            st = b.stats
            tgt = getattr(b, "target", None)
            if not (getattr(st, "is_defense", False) and _alive(b)):
                continue
            if tgt is None or _is_building(tgt) or not hasattr(tgt, "x"):
                continue
            if _alive(tgt):
                shots.append([b.id, tgt.id])
            speed = _num(st, "attack_speed")
            # The shot that kills its target still counts as fired.
            if speed > 0 and getattr(b, "cooldown", None) == speed and w.time > 0:
                fired.append([b.id, tgt.id, _r2(tgt.x), _r2(tgt.y)])
        hits = []
        for t in w.troops:
            speed = _num(t.stats, "attack_speed")
            if speed <= 0 or getattr(t, "cooldown", None) != speed or w.time == 0:
                continue
            boom = bool(getattr(t.stats, "suicide", False)) and not _alive(t)
            if boom:
                if t.id in self._exploded:
                    continue
                self._exploded.add(t.id)
                for d in deaths:
                    if d[0] == t.id:
                        d[3] |= DEATH_EXPLODED
            elif not _alive(t):
                continue
            victim = getattr(t, "blocking_wall", None) or getattr(t, "target", None)
            if _is_building(victim):
                hits.append([t.id, victim.id, _r2(t.x), _r2(t.y), int(boom)])

        frame = {
            "t": round(w.time, 1), "b": changed, "tr": troops, "sh": shots,
            "fd": fired, "ft": hits, "d": round(float(w.destruction), 4), "s": int(w.stars),
        }
        # Optional records: only present in the frames that have any.
        for key, rows in (("tp", self._trap_changes(w)), ("dd", deaths), ("bs", stunned),
                          ("pj", self._projectiles(w))):
            if rows:
                frame[key] = rows
        self.frames.append(frame)

    def replay(self, label: str, seed: int = 0, result: dict | None = None) -> dict:
        """Everything recorded so far as a replay dict (see the module docstring)."""
        w = self.w
        res = {
            "destruction": float(w.destruction), "stars": int(w.stars),
            "th_destroyed": bool(getattr(w, "town_hall_destroyed", False)), "time": float(w.time),
        }
        res.update(result or {})
        static = _static(w, self.troop_types, self.troop_info)
        if self.has_projectiles:
            static["projectiles"] = True
        return {
            "label": label,
            "seed": seed,
            "static": static,
            "frames": self.frames,
            "deploys": self.deploys,
            "spells": self.spells,
            "result": res,
        }


_Recorder = Recorder  # the name it had before it was public


def _env_troop_types() -> list[str]:
    try:
        from . import env as env_module
        return list(getattr(env_module, "TROOP_TYPES", []))
    except Exception:
        return []


def record_episode(env, agent, seed: int, label: str) -> dict:
    """Play one attack with `agent` and return it as a replay dict."""
    env.reset(seed=seed)
    if hasattr(agent, "_waits"):
        agent._waits, agent._phase_done = 0, False
    rec = Recorder(env.world)
    rec(env.world)  # frame 0: before anything happens
    env.on_tick = rec
    info: dict = {}
    try:
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(agent.act(env))
            done = bool(terminated or truncated)
    finally:
        env.on_tick = None
    result = {}
    for key, cast in (("destruction", float), ("stars", int), ("th_destroyed", bool), ("time", float)):
        if key in info:
            result[key] = cast(info[key])
    return rec.replay(label, seed, result)


def render_viewer(replays: list[dict]) -> str:
    """The viewer page as a string, with the shared drawing code and data inlined."""
    html = VIEWER_TEMPLATE.read_text()
    assert DATA_PLACEHOLDER in html
    return inline_shared(html).replace(DATA_PLACEHOLDER, embed_json(replays))


def write_viewer(replays: list[dict], out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_viewer(replays))
    return out
