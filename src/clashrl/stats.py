"""Loads troop and building stats from the TOML files in `data/`.

Keeping every number in data files (not code) is what makes the 1:1 goal
tractable: calibrating the sim against the real game is mostly editing TOML.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Conversion from the game's movement-speed units to tiles per second.
# ASSUMPTION: speed 16 (barbarian) ~= 2 tiles/s. Calibrate against real footage.
SPEED_TO_TILES = 1.0 / 8.0


@dataclass(frozen=True)
class TroopStats:
    name: str
    level: int
    hp: float
    dps: float
    housing: int
    speed: float  # tiles per second
    range: float
    attack_speed: float
    targets: str
    splash_radius: float
    wall_damage_mult: float
    suicide: bool

    @property
    def damage_per_hit(self) -> float:
        # Suicide troops store their single-explosion damage in `dps`.
        return self.dps if self.suicide else self.dps * self.attack_speed


@dataclass(frozen=True)
class BuildingStats:
    name: str
    level: int
    category: str
    size: int
    hp: float
    # Defense-only fields (zero for non-defenses).
    dps: float = 0.0
    range: float = 0.0
    min_range: float = 0.0
    attack_speed: float = 0.0
    splash_radius: float = 0.0
    hits_ground: bool = False
    hits_air: bool = False

    @property
    def is_defense(self) -> bool:
        return self.category == "defense"

    @property
    def is_wall(self) -> bool:
        return self.category == "wall"

    @property
    def damage_per_hit(self) -> float:
        return self.dps * self.attack_speed


@cache
def _load(filename: str) -> dict:
    with open(DATA_DIR / filename, "rb") as f:
        return tomllib.load(f)


def troop_names() -> list[str]:
    return list(_load("troops.toml").keys())


def max_level(kind: str, name: str) -> int:
    table = _load("troops.toml" if kind == "troop" else "buildings.toml")
    return len(table[name]["levels"])


@cache
def troop(name: str, level: int = 1) -> TroopStats:
    raw = _load("troops.toml")[name]
    lv = raw["levels"][min(level, len(raw["levels"])) - 1]
    return TroopStats(
        name=name,
        level=level,
        hp=float(lv["hp"]),
        dps=float(lv["dps"]),
        housing=int(raw["housing"]),
        speed=raw["speed"] * SPEED_TO_TILES,
        range=float(raw["range"]),
        attack_speed=float(raw["attack_speed"]),
        targets=raw["targets"],
        splash_radius=float(raw["splash_radius"]),
        wall_damage_mult=float(raw["wall_damage_mult"]),
        suicide=bool(raw["suicide"]),
    )


@cache
def building(name: str, level: int = 1) -> BuildingStats:
    raw = _load("buildings.toml")[name]
    lv = raw["levels"][min(level, len(raw["levels"])) - 1]
    return BuildingStats(
        name=name,
        level=level,
        category=raw["category"],
        size=int(raw["size"]),
        hp=float(lv["hp"]),
        dps=float(lv.get("dps", 0.0)),
        range=float(raw.get("range", 0.0)),
        min_range=float(raw.get("min_range", 0.0)),
        attack_speed=float(raw.get("attack_speed", 0.0)),
        splash_radius=float(raw.get("splash_radius", 0.0)),
        hits_ground=bool(raw.get("hits_ground", False)),
        hits_air=bool(raw.get("hits_air", False)),
    )
