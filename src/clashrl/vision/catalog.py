"""The list of building types the parser can recognise.

Names, footprints and level caps are read from `clashrl.stats` at runtime, so
buildings added to `data/buildings.toml` show up in the parser without
touching this package.
A trained model stores the catalog it was trained with (see `to_dict`), because
its output channels only make sense for that exact class list.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass

from .. import stats

# Footprints (and a level cap) for real buildings and traps that can appear in
# a screenshot label before the simulator knows them. Only used for names that
# `clashrl.stats` does not define; as soon as the simulator adds a building,
# its own data wins. Traps are included: they are visible in the owner's
# layout view, which is what layout-sharing screenshots show.
EXTRA_BUILDINGS: dict[str, tuple[int, int, str]] = {
    # name: (size, max level, category)
    "air_defense": (3, 15, "defense"),
    "wizard_tower": (3, 17, "defense"),
    "air_sweeper": (2, 7, "defense"),
    "hidden_tesla": (2, 16, "defense"),
    "spell_factory": (3, 8, "other"),
    "dark_elixir_storage": (3, 12, "resource"),
    "dark_elixir_drill": (3, 10, "resource"),
    "bomb": (1, 13, "trap"),
    "spring_trap": (1, 10, "trap"),
    "air_bomb": (1, 12, "trap"),
    "giant_bomb": (2, 11, "trap"),
    "seeking_air_mine": (1, 7, "trap"),
    # red-roofed cottage with a crown sign (the dark barracks' house without
    # its skulls and water wheel), seen in a Town Hall 6 picture where no
    # dark barracks can stand yet; the tables put the helper hut at TH9+,
    # so the name is a best guess
    "helper_hut": (3, 1, "other"),
}

# Sprite footprints the screenshots contradict: the hero hall's sprite stands
# on a 3x3 patch in the Town Hall 7-10 pictures, in three of the six Town Hall
# 7 labels with labelled buildings on every side of that patch so that no 4x4
# fits there. The simulator (and the wiki) say 4x4. The parser matches and
# labels the sprite at 3x3, and hands the simulator a 4x4 footprint
# (`rules.to_simulator_footprints`).
SIZE_OVERRIDES: dict[str, int] = {"hero_hall": 3}


def _all_building_names() -> list[str]:
    names = getattr(stats, "building_names", None)
    if callable(names):
        return list(names())
    with open(stats.DATA_DIR / "buildings.toml", "rb") as f:
        return list(tomllib.load(f).keys())


@dataclass(frozen=True)
class Catalog:
    names: tuple[str, ...]
    sizes: tuple[int, ...]        # footprint is size x size tiles
    max_levels: tuple[int, ...]
    categories: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def __contains__(self, name: str) -> bool:
        return name in self.names

    def size(self, name: str) -> int:
        return self.sizes[self.index(name)]

    @property
    def top_level(self) -> int:
        """Highest level of any building (the width of the level head)."""
        return max(self.max_levels)

    def to_dict(self) -> dict:
        return {"names": list(self.names), "sizes": list(self.sizes),
                "max_levels": list(self.max_levels), "categories": list(self.categories)}

    @classmethod
    def from_dict(cls, d: dict) -> "Catalog":
        return cls(tuple(d["names"]), tuple(int(s) for s in d["sizes"]),
                   tuple(int(m) for m in d["max_levels"]), tuple(d["categories"]))


def building_catalog(simulator_sizes: bool = False) -> Catalog:
    """Every building type known to the simulator, in file order, followed by
    the EXTRA_BUILDINGS the simulator does not define yet. Footprints are the
    sprites' (SIZE_OVERRIDES), or with `simulator_sizes` the simulator's."""
    names, sizes, levels, cats = [], [], [], []
    for name in _all_building_names():
        st = stats.building(name, 1)
        names.append(name)
        sizes.append(int(st.size) if simulator_sizes else SIZE_OVERRIDES.get(name, int(st.size)))
        levels.append(int(stats.max_level("building", name)))
        cats.append(st.category)
    for name, (size, top, cat) in EXTRA_BUILDINGS.items():
        if name not in names:
            names.append(name)
            sizes.append(size)
            levels.append(top)
            cats.append(cat)
    return Catalog(tuple(names), tuple(sizes), tuple(levels), tuple(cats))
