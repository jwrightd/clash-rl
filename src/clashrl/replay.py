"""Record attacks tick by tick and bake them into a standalone HTML replay viewer.

A replay is plain JSON: a static description of the base plus one compact
frame per sim tick. The viewer (replay_viewer.html) can then scrub freely,
because every frame is stored, not just the moments the agent acted.

Replay format (all additions so far are optional keys, old replays still load):

    {"label", "seed", "result": {"destruction", "stars", "th_destroyed", "time"},
     "static": {"map_size", "tick", "troop_types": [name], "army": {name: n},
                "troop_info": {name: {"flying", "range", "housing"}},
                "buildings": [{"id", "name", "category", "x", "y", "size",
                               "level", "range", "min_range", "splash"}]},
     "deploys": [{"frame", "t", "troop", "x", "y", "id"}],
     "frames": [{"t", "d": destruction, "s": stars,
                 "b":  [[building id, hp fraction]]      only the ones that changed
                 "tr": [[id, type index, x, y, hp fraction, target id, wall id]]
                 "sh": [[defense id, troop id]]          who each defense aims at
                 "fd": [[defense id, troop id, x, y]]    defense shots this tick
                 "ft": [[troop id, building id, x, y, exploded]]  troop hits this tick
                }]}

The recorder only relies on the long-standing parts of the sim (World.buildings /
troops / time / destruction / stars and the basic Building and Troop fields);
everything else is read with a default, so new sim features do not break it.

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


def _hp_fraction(obj) -> float:
    full = _num(obj.stats, "hp", 0.0)
    return round(max(0.0, min(1.0, obj.hp / full)), 3) if full > 0 else float(obj.hp > 0)


def _flying(stats) -> bool:
    return any(bool(getattr(stats, k, False)) for k in _FLYING_FLAGS)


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
        })
    army = getattr(w, "army_total", None)
    if not isinstance(army, dict):
        # Fall back to what was actually deployed.
        army = {}
        for t in w.troops:
            army[t.stats.name] = army.get(t.stats.name, 0) + 1
    return {
        "map_size": MAP_SIZE,
        "tick": TICK,
        "troop_types": list(troop_types),
        "troop_info": troop_info or {},
        "buildings": buildings,
        "army": {str(k): int(v) for k, v in army.items()},
    }


class Recorder:
    """Call it with the world once per tick; it collects the frames of a replay."""

    def __init__(self, w, troop_types: list[str] | None = None):
        self.w = w
        self.frames: list[dict] = []
        self.deploys: list[dict] = []
        # Type names by index. Starts from the env's list (so indices match
        # older replays) and grows when the sim fields a troop it did not list.
        self.troop_types: list[str] = list(_env_troop_types() if troop_types is None else troop_types)
        self.troop_info: dict[str, dict] = {}
        self._hp: dict[int, float] = {}
        self._n_troops = 0
        self._exploded: set[int] = set()

    def _type_index(self, t) -> int:
        name = t.stats.name
        if name not in self.troop_types:
            self.troop_types.append(name)
        if name not in self.troop_info:
            st = t.stats
            self.troop_info[name] = {
                "flying": _flying(st), "range": _num(st, "range"), "housing": _num(st, "housing", 1.0),
            }
        return self.troop_types.index(name)

    def __call__(self, w) -> None:
        # New troops since the last frame are deploy events.
        for t in w.troops[self._n_troops:]:
            self._type_index(t)
            self.deploys.append({
                "frame": len(self.frames), "t": round(_num(t, "deployed_at", w.time), 1),
                "troop": t.stats.name, "x": round(t.x, 2), "y": round(t.y, 2), "id": t.id,
            })
        self._n_troops = len(w.troops)

        # Buildings: only record HP that changed (the viewer accumulates).
        changed = []
        for b in w.buildings:
            hp = _hp_fraction(b)
            if hp != self._hp.get(b.id):
                self._hp[b.id] = hp
                changed.append([b.id, hp])

        troops = []
        for t in w.troops:
            if _alive(t):
                troops.append([
                    t.id, self._type_index(t),
                    round(t.x, 2), round(t.y, 2), _hp_fraction(t),
                    _building_id(getattr(t, "target", None)),
                    _building_id(getattr(t, "blocking_wall", None)),
                ])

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
                fired.append([b.id, tgt.id, round(tgt.x, 2), round(tgt.y, 2)])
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
            elif not _alive(t):
                continue
            victim = getattr(t, "blocking_wall", None) or getattr(t, "target", None)
            if _is_building(victim):
                hits.append([t.id, victim.id, round(t.x, 2), round(t.y, 2), int(boom)])

        self.frames.append({
            "t": round(w.time, 1), "b": changed, "tr": troops, "sh": shots,
            "fd": fired, "ft": hits, "d": round(float(w.destruction), 4), "s": int(w.stars),
        })


    def replay(self, label: str, seed: int = 0, result: dict | None = None) -> dict:
        """Everything recorded so far as a replay dict (see the module docstring)."""
        w = self.w
        res = {
            "destruction": float(w.destruction), "stars": int(w.stars),
            "th_destroyed": bool(getattr(w, "town_hall_destroyed", False)), "time": float(w.time),
        }
        res.update(result or {})
        return {
            "label": label,
            "seed": seed,
            "static": _static(w, self.troop_types, self.troop_info),
            "frames": self.frames,
            "deploys": self.deploys,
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
