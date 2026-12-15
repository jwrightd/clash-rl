"""Record attacks tick by tick and bake them into a standalone HTML replay viewer.

A replay is plain JSON: a static description of the base plus one compact
frame per sim tick. The viewer (replay_viewer.html) can then scrub freely,
because every frame is stored, not just the moments the agent acted.
"""

from __future__ import annotations

import json
from pathlib import Path

from .env import TROOP_TYPES, ClashAttackEnv
from .world import MAP_SIZE, TICK, World

VIEWER_TEMPLATE = Path(__file__).parent / "replay_viewer.html"
DATA_PLACEHOLDER = "/*__REPLAY_DATA__*/null"


def _static(w: World) -> dict:
    return {
        "map_size": MAP_SIZE,
        "tick": TICK,
        "troop_types": TROOP_TYPES,
        "buildings": [
            {
                "id": b.id, "name": b.stats.name, "category": b.stats.category,
                "x": b.x, "y": b.y, "size": b.size, "level": b.stats.level,
                "range": b.stats.range, "min_range": b.stats.min_range,
            }
            for b in w.buildings
        ],
        "army": dict(w.army_total),
    }


class _Recorder:
    def __init__(self, w: World):
        self.w = w
        self.frames: list[dict] = []
        self.deploys: list[dict] = []
        self._hp = [None] * len(w.buildings)
        self._n_troops = 0
        self._exploded: set[int] = set()

    def __call__(self, w: World) -> None:
        # New troops since the last frame are deploy events.
        for t in w.troops[self._n_troops:]:
            self.deploys.append({
                "frame": len(self.frames), "t": round(t.deployed_at, 1),
                "troop": t.stats.name, "x": round(t.x, 2), "y": round(t.y, 2),
            })
        self._n_troops = len(w.troops)

        # Buildings: only record HP that changed (the viewer accumulates).
        changed = []
        for b in w.buildings:
            hp = round(b.hp / b.stats.hp, 3)
            if hp != self._hp[b.id]:
                self._hp[b.id] = hp
                changed.append([b.id, hp])

        troops = []
        for t in w.troops:
            if t.alive:
                troops.append([
                    t.id, TROOP_TYPES.index(t.stats.name),
                    round(t.x, 2), round(t.y, 2), round(t.hp / t.stats.hp, 3),
                    t.target.id if t.target is not None else -1,
                    t.blocking_wall.id if t.blocking_wall is not None else -1,
                ])
        shots = [[b.id, b.target.id] for b in w.buildings
                 if b.alive and b.stats.is_defense and b.target is not None and b.target.alive]

        # Attacks that happened this tick (for projectile/explosion animation).
        # The sim resets cooldown to exactly attack_speed on the tick something
        # attacks, so that equality marks a shot.
        # Dead units stop updating, so their cooldown freezes: only live ones
        # count, plus a suicide troop exactly once, on the tick it explodes.
        fired = []
        for b in w.buildings:
            st = b.stats
            if (st.is_defense and b.alive and b.target is not None
                    and b.cooldown == st.attack_speed and w.time > 0):
                fired.append([b.id, b.target.id, round(b.target.x, 2), round(b.target.y, 2)])
        hits = []
        for t in w.troops:
            if t.cooldown != t.stats.attack_speed or w.time == 0:
                continue
            boom = t.stats.suicide and not t.alive
            if boom:
                if t.id in self._exploded:
                    continue
                self._exploded.add(t.id)
            elif not t.alive:
                continue
            victim = t.blocking_wall or t.target
            if victim is not None:
                hits.append([t.id, victim.id, round(t.x, 2), round(t.y, 2), int(boom)])

        self.frames.append({
            "t": round(w.time, 1), "b": changed, "tr": troops, "sh": shots,
            "fd": fired, "ft": hits, "d": round(w.destruction, 4), "s": w.stars,
        })


def record_episode(env: ClashAttackEnv, agent, seed: int, label: str) -> dict:
    """Play one attack with `agent` and return it as a replay dict."""
    env.reset(seed=seed)
    if hasattr(agent, "_waits"):
        agent._waits, agent._phase_done = 0, False
    rec = _Recorder(env.world)
    rec(env.world)  # frame 0: before anything happens
    env.on_tick = rec
    try:
        done = False
        while not done:
            _, _, done, _, info = env.step(agent.act(env))
    finally:
        env.on_tick = None
    return {
        "label": label,
        "seed": seed,
        "static": _static(env.world),
        "frames": rec.frames,
        "deploys": rec.deploys,
        "result": {
            "destruction": info["destruction"], "stars": info["stars"],
            "th_destroyed": bool(info["th_destroyed"]), "time": info["time"],
        },
    }


def write_viewer(replays: list[dict], out: str | Path) -> Path:
    html = VIEWER_TEMPLATE.read_text()
    assert DATA_PLACEHOLDER in html
    data = json.dumps(replays, separators=(",", ":"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(DATA_PLACEHOLDER, data))
    return out
