"""Base layouts: real per-town-hall building caps, validation, and generators
that build bases the way people design them.

    uv run python -m clashrl.layouts export            # rewrite bases/*.json
    uv run python -m clashrl.layouts check FILE...     # validate layout files
    uv run python -m clashrl.layouts render FILE...    # PNGs under renders/
    uv run python -m clashrl.layouts bench             # baselines vs. random bases

A layout is the list-of-buildings format from PLAN.md
(`[{"name", "x", "y", "level"}]`, x/y = top-left tile on the 44x44 map).

Where the numbers come from
---------------------------
Counts and maximum levels per town hall level are read at run time from the
project's reference table, `reference/stats/town_halls.json`, when that file
is present (it is maintained with its sources in `reference/SOURCES.md`).
The tables below are the fallback when it is not, and hold the same numbers.

They were read on 2026-12-15 from the Clash of Clans wiki on Fandom (newest
game update known to the wiki then: 2026-11-16):

  * https://clashofclans.fandom.com/wiki/Town_Hall
    sections "Resource Buildings", "Army Buildings and Heroes" and
    "Defensive Buildings and Traps": the "Number Available" tables (-> _CAPS)
    and the "Maximum Levels" tables (-> _MAX_LEVELS).
  * Each building's own page (for example
    https://clashofclans.fandom.com/wiki/Cannon/Home_Village): the
    "number available" and "size" boxes, used to cross-check the counts and
    for _REAL_SIZES.

Every count was checked against both places and against the reference table.
All three agree except:

  * cannon at TH1: the Town Hall page says 1, the Cannon page says 2. The
    reference table (backed by a game-file extract) says 1; we use 1.
  * clan_castle at TH1-2: it stands on the map as a ruin (TH1: cannot be
    rebuilt, TH2: only with bought elixir). The Town Hall page lists it from
    TH2, the reference table from TH3, the game-file extract from TH1. A real
    TH1-2 village has the ruin on its map, so here it counts as 1 at every
    level (_RUIN) and a layout containing it is not rejected. The generators
    do not place it below TH3.
  * builder_hut (5 at every level) and bob_hut (TH10) are the game's limits,
    not what a village usually owns; the generators use _TYPICAL instead.

Town hall 11 (eagle artillery, crafting station, tornado trap and the higher
counts and levels) was added on 2026-12-17 from the reference table. Hero
banners are not in it: their caps (wiki Hero_Banner, revision 626643) are
only in the tables below.

Town hall 12 (the workshop, a fifth hidden tesla, a third inferno tower and
the higher counts and levels) was added on 2026-12-17 from the reference
table; three hero banners, as at TH11 (wiki Hero_Banner, revision 626643:
TH11=3, TH13=4).

Town hall 13 (two scattershots, the higher counts and levels) was added on
2026-12-18 from the reference table; four hero banners (wiki Hero_Banner,
revision 626643: TH13=4).

Town hall 14 (pet house, armed builder's huts) was added on 2026-12-18 from
the reference table; town hall 15 (two spell towers, the monolith, pet house
level 8 and the higher levels) on 2026-12-18 the same way. Hero banners stay
at four at TH15 (UNVERIFIED: the banner page lists TH13=4 and nothing
higher; six heroes share the hero hall's four slots there).

Town hall 16 was added on 2026-12-19 from the reference table: the two
Ricochet Cannons and two Multi-Archer Towers, each made by merging two level
21 cannons or archer towers, so the cannon count falls from 7 to 3 and the
archer tower count from 8 to 4 (the counts the wiki's table gives with every
merge done; a base part way through its merges is legal in the game but not
here). Hero banners stay at four (UNVERIFIED, as at TH15).

Town hall 17 was added on 2026-12-19 from the reference table: the
Multi-Gear Tower (one, made by merging the last cannon and an archer tower:
no cannons are left and two archer towers), two Firespitters, a third
ricochet cannon and multi-archer tower, the Giga Bomb trap (one; the attacker
can see it), and the town hall's own Inferno Artillery, which replaces the
eagle artillery (none at TH17). Hero banners stay at four (UNVERIFIED).

Town hall 18 was added on 2026-12-19 from the reference table: the Revenge
Tower (one) and two Super Wizard Towers, each made by merging two level 17
wizard towers (so two wizard towers are left), an eighth air bomb, and the
town hall's guardian in place of its weapon (a town hall's `mode` names it:
longshot, the default, smasher or logger). Hero banners stay at four
(UNVERIFIED).

Town hall 19 was added on 2026-12-19 from the reference table: two Spiky
Towers, two Firecracker Towers (each a level 21 archer tower and a level 7
scattershot merged: no archer towers or scattershots are left), the
Guardian Shrine (the guardian's post from now on: its `mode` names the
guardian), a fifth air defense, a tenth spring trap and 350 walls. The town
hall's `mode` now names the troops it holds (barbarian, the default, archer
or wizard). Hero banners stay at four (UNVERIFIED).

Not covered: anything first available above TH19, obstacles and
decorations. The game changes these numbers with updates (the hero hall moved
to TH4 in May 2026, barracks were merged into one long ago), so re-read the
sources before trusting this table for a different date.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import stats
from .world import MAP_SIZE, Placement

MIN_TH, MAX_TH = 1, 19

# --------------------------------------------------------------------- data

# name -> maximum count at TH1..TH19.
_CAPS: dict[str, tuple[int, ...]] = {
    "town_hall":           (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    # Defenses.
    "cannon":              (1, 2, 2, 2, 3, 3, 5, 5, 5, 6, 7, 7, 7, 7, 7, 3, 0, 0, 0),
    "archer_tower":        (0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 4, 2, 2, 0),
    "mortar":              (0, 0, 1, 1, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    "air_defense":         (0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5),
    "wizard_tower":        (0, 0, 0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 2, 2),
    "air_sweeper":         (0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2),
    "hidden_tesla":        (0, 0, 0, 0, 0, 0, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5),
    "bomb_tower":          (0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2),
    "x_bow":               (0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    "inferno_tower":       (0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
    "eagle_artillery":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0),
    "scattershot":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0),
    "crafting_station":    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "workshop":            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
    "wall":                (0, 25, 50, 75, 100, 125, 175, 225, 250, 275, 300, 300, 300, 325, 325, 325, 325, 325, 350),
    # Traps.
    "bomb":                (0, 0, 2, 2, 4, 4, 6, 6, 6, 6, 6, 6, 7, 8, 8, 8, 8, 8, 8),
    "spring_trap":         (0, 0, 0, 2, 2, 4, 4, 6, 6, 6, 6, 8, 9, 9, 9, 9, 9, 9, 10),
    "air_bomb":            (0, 0, 0, 0, 2, 2, 2, 4, 4, 5, 5, 6, 6, 7, 7, 7, 7, 8, 8),
    "giant_bomb":          (0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8),
    "seeking_air_mine":    (0, 0, 0, 0, 0, 0, 1, 2, 4, 5, 5, 6, 7, 8, 8, 8, 9, 9, 9),
    "skeleton_trap":       (0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4),
    "tornado_trap":        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    # Resources.
    "gold_mine":           (1, 2, 3, 4, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7),
    "elixir_collector":    (1, 2, 3, 4, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7),
    "dark_elixir_drill":   (0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
    "gold_storage":        (1, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    "elixir_storage":      (1, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    "dark_elixir_storage": (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    # Army and everything else.
    "clan_castle":         (0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),   # see _RUIN
    "army_camp":           (1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    "barracks":            (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "laboratory":          (0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "spell_factory":       (0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "hero_hall":           (0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "dark_barracks":       (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "dark_spell_factory":  (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "squad_barracks":      (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "blacksmith":          (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "helper_hut":          (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "builder_hut":         (5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5),
    "bob_hut":             (0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "pet_house":           (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
    "spell_tower":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2),
    "monolith":            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
    "multi_archer_tower":  (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 3),
    "ricochet_cannon":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 3),
    "multi_gear_tower":    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1),
    "firespitter":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2),
    "giga_bomb":           (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1),
    "revenge_tower":       (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1),
    "super_wizard_tower":  (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    "spiky_tower":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2),
    "firecracker_tower":   (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2),
    "guardian_shrine":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    # Not in the reference table (not a building there): wiki Hero_Banner,
    # revision 626643, NumberAvailable TH7=1, TH9=2, TH11=3, TH13=4 (still 4 at TH14 to TH17, UNVERIFIED for TH15 to TH17). See _BANNERS.
    "hero_banner":         (0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4),
}

# name -> highest level the building can have at TH1..TH19 (0 = not available).
_MAX_LEVELS: dict[str, tuple[int, ...]] = {
    "town_hall":           (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
    "cannon":              (2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 15, 17, 19, 20, 21, 21, 0, 0, 0),
    "archer_tower":        (0, 2, 3, 4, 6, 7, 8, 10, 11, 13, 15, 17, 19, 20, 21, 21, 21, 21, 0),
    "mortar":              (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 18),
    "air_defense":         (0, 0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    "wizard_tower":        (0, 0, 0, 0, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17, 17, 17),
    "air_sweeper":         (0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7),
    "hidden_tesla":        (0, 0, 0, 0, 0, 0, 3, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18),
    "bomb_tower":          (0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 13),
    "x_bow":               (0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14),
    "inferno_tower":       (0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 5, 6, 7, 8, 9, 10, 11, 12, 12),
    "eagle_artillery":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7, 0, 0, 0),
    "scattershot":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 6, 7, 0),
    "crafting_station":    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "workshop":            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 5, 6, 7, 8, 9, 9, 9),
    "wall":                (0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
    "bomb":                (0, 0, 2, 2, 3, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 14),
    "spring_trap":         (0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
    "air_bomb":            (0, 0, 0, 0, 2, 2, 3, 3, 4, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14),
    "giant_bomb":          (0, 0, 0, 0, 0, 2, 2, 3, 3, 4, 5, 5, 7, 8, 9, 10, 11, 12, 12),
    "seeking_air_mine":    (0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 8),
    "skeleton_trap":       (0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6),
    "tornado_trap":        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 3, 3, 3, 3, 3, 3),
    "gold_mine":           (2, 4, 6, 8, 10, 10, 11, 12, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18),
    "elixir_collector":    (2, 4, 6, 8, 10, 10, 11, 12, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18),
    "dark_elixir_drill":   (0, 0, 0, 0, 0, 0, 3, 3, 6, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12),
    "gold_storage":        (1, 3, 6, 8, 9, 10, 11, 11, 11, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
    "elixir_storage":      (1, 3, 6, 8, 9, 10, 11, 11, 11, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
    "dark_elixir_storage": (0, 0, 0, 0, 0, 0, 2, 4, 6, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14),
    "clan_castle":         (0, 0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),   # see _RUIN
    "army_camp":           (1, 2, 3, 4, 5, 6, 6, 6, 7, 8, 9, 10, 11, 11, 12, 12, 13, 14, 14),
    "barracks":            (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19, 19),
    "laboratory":          (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
    "spell_factory":       (0, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 9, 10, 10, 10),
    "hero_hall":           (0, 0, 0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
    "dark_barracks":       (0, 0, 0, 0, 0, 0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13),
    "dark_spell_factory":  (0, 0, 0, 0, 0, 0, 0, 2, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8, 8),
    "squad_barracks":      (0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    "blacksmith":          (0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11),
    "helper_hut":          (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),   # has no levels
    "builder_hut":         (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 5, 6, 7, 8, 9),   # unarmed below TH14
    "bob_hut":             (0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "pet_house":           (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 8, 10, 11, 12, 12),
    "spell_tower":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 4, 4, 4),
    "monolith":            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 5),
    "multi_archer_tower":  (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5),
    "ricochet_cannon":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5),
    "multi_gear_tower":    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 4),
    "firespitter":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3),
    "giga_bomb":           (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4),
    "revenge_tower":       (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    "super_wizard_tower":  (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    "spiky_tower":         (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2),
    "firecracker_tower":   (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2),
    "guardian_shrine":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    "hero_banner":         (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),   # has no levels
}

# Footprint (tiles per side) of every building above. Used to check bounds
# and overlaps for buildings the simulator does not model yet.
_REAL_SIZES: dict[str, int] = {
    "town_hall": 4, "cannon": 3, "archer_tower": 3, "mortar": 3, "air_defense": 3,
    "wizard_tower": 3, "air_sweeper": 2, "hidden_tesla": 2, "bomb_tower": 3,
    "x_bow": 3, "inferno_tower": 2, "wall": 1, "bomb": 1, "spring_trap": 1,
    "air_bomb": 1, "giant_bomb": 2, "seeking_air_mine": 1, "skeleton_trap": 1,
    "gold_mine": 3, "elixir_collector": 3, "dark_elixir_drill": 3,
    "gold_storage": 3, "elixir_storage": 3, "dark_elixir_storage": 3,
    "clan_castle": 3, "army_camp": 4, "barracks": 3, "laboratory": 3,
    "spell_factory": 3, "hero_hall": 4, "dark_barracks": 3,
    "dark_spell_factory": 3, "squad_barracks": 3, "blacksmith": 3,
    "helper_hut": 3, "builder_hut": 2, "bob_hut": 2, "hero_banner": 2,
    "eagle_artillery": 4, "crafting_station": 3, "tornado_trap": 1, "workshop": 4,
    "scattershot": 3, "pet_house": 3, "spell_tower": 2, "monolith": 3,
    "multi_archer_tower": 3, "ricochet_cannon": 3,
    "multi_gear_tower": 3, "firespitter": 3, "giga_bomb": 2,
    "revenge_tower": 3, "super_wizard_tower": 3,
    "spiky_tower": 3, "firecracker_tower": 3, "guardian_shrine": 3,
}

# Depth exponents a generated base draws its trap style from (`place_traps`):
# 1 spreads the traps over the base, 8 keeps them tight in the core. The same
# values as the solver's trap styles (solve.TRAP_DEPTHS).
TRAP_TIGHTNESS = (1, 2, 4, 8)

# The level a spell tower needs for each spell (DEF-28, buildings.toml).
_SPELL_TOWER_FROM = {"rage": 1, "poison": 2, "invisibility": 3}

_TRAPS = frozenset({"bomb", "spring_trap", "air_bomb", "giant_bomb",
                    "seeking_air_mine", "skeleton_trap", "tornado_trap", "giga_bomb"})

# What generated bases own instead of the cap (see the module docstring).
_TYPICAL: dict[str, tuple[int, ...]] = {
    "builder_hut": (2, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5),
    "bob_hut":     (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
}
_HUTS = frozenset(_TYPICAL)

# Hero banners (the posts of the defending heroes). Below BANNERS_FROM_TH the
# generators leave them out (a defending hero then stands at the hero hall, as
# he did before banners were modeled, and those bases stay as they were); from
# it they place every banner the town hall allows next to the hero hall, the
# way real bases do (`_add_banners`). They block nothing, so lint_layout does
# not count them as solid.
_BANNERS = frozenset({"hero_banner"})
BANNERS_FROM_TH = 11

# The clan castle stands on the map as a ruin before it can be rebuilt (TH3):
# name -> (count, level) used wherever the tables say 0.
_RUIN = {"clan_castle": (1, 1)}
_REBUILT_AT = 3

# The project's reference table, used instead of _CAPS / _MAX_LEVELS when present.
REFERENCE_FILE = Path(__file__).resolve().parents[2] / "reference" / "stats" / "town_halls.json"
_tables_cache: dict[tuple, tuple[dict, dict, str]] = {}


def _tables() -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]], str]:
    """(caps, max levels, where they came from), each name -> TH1..TH19."""
    try:
        key = (str(REFERENCE_FILE), REFERENCE_FILE.stat().st_mtime_ns)
    except OSError:
        key = (None, 0)
    if key not in _tables_cache:
        caps, levels, source = _CAPS, _MAX_LEVELS, "built-in table"
        if key[0] is not None:
            try:
                caps, levels = _read_reference(REFERENCE_FILE)
                source = str(REFERENCE_FILE)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass   # unreadable or a schema we do not know: keep the built-in table
        caps, levels = dict(caps), dict(levels)
        for name, (n, lv) in _RUIN.items():
            caps[name] = tuple(c or n for c in caps.get(name, (0,) * MAX_TH))
            levels[name] = tuple(v or lv for v in levels.get(name, (0,) * MAX_TH))
        _tables_cache.clear()
        _tables_cache[key] = (caps, levels, source)
    return _tables_cache[key]


def _read_reference(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1:
        raise ValueError("unknown reference schema")
    entries = data["entries"]
    caps: dict[str, list[int]] = {}
    levels: dict[str, list[int]] = {}
    for th in range(MIN_TH, MAX_TH + 1):
        e = entries[str(th)]
        counts = {**e["counts"]["buildings"], **e["counts"]["traps"], "wall": e["counts"]["walls"]}
        tops = {**e["max_levels"]["buildings"], **e["max_levels"]["traps"]}
        for table, row in ((caps, counts), (levels, tops)):
            for name, value in row.items():
                table.setdefault(name, [0] * MAX_TH)[th - 1] = int(value)
    if not caps.get("town_hall") or not caps.get("wall"):
        raise ValueError("reference table is incomplete")
    # Buildings only the built-in table knows keep their built-in numbers.
    for name in _CAPS:
        caps.setdefault(name, list(_CAPS[name]))
        levels.setdefault(name, list(_MAX_LEVELS[name]))
    for name in caps:
        levels.setdefault(name, [1 if c else 0 for c in caps[name]])
    return {k: tuple(v) for k, v in caps.items()}, {k: tuple(v) for k, v in levels.items()}


def caps_source() -> str:
    """Where building_caps is reading from: the reference file or the built-in table."""
    return _tables()[2]


def _check_th(th: int) -> int:
    if isinstance(th, bool) or not isinstance(th, (int, np.integer)) or not MIN_TH <= th <= MAX_TH:
        raise ValueError(f"town hall level must be {MIN_TH}..{MAX_TH}, got {th!r}")
    return int(th)


def building_caps(th: int) -> dict[str, int]:
    """Real maximum count of every building, wall and trap at a town hall level.

    Every known name is present, with 0 for things not unlocked yet, so
    `building_caps(th)[name]` never fails for a real TH1-19 building. Names
    are the wiki's in snake_case; they include buildings the simulator does
    not model yet.
    """
    th = _check_th(th)
    return {name: counts[th - 1] for name, counts in _tables()[0].items()}


def max_building_level(name: str, th: int) -> int | None:
    """Highest level `name` can have at town hall `th` in the real game.

    0 if it is not available at that level, None if the name is unknown.
    """
    th = _check_th(th)
    levels = _tables()[1].get(name)
    return None if levels is None else levels[th - 1]


# ----------------------------------------------------------- sim catalog

def sim_buildings() -> list[str]:
    """Building names the simulator knows right now (read from its data, so
    buildings added to the data later are picked up without changes here)."""
    names_fn = getattr(stats, "building_names", None)
    if callable(names_fn):
        return list(names_fn())
    import tomllib
    with open(stats.DATA_DIR / "buildings.toml", "rb") as f:
        return list(tomllib.load(f))


def _sim_stats(name: str):
    """The simulator's stats for a building (size, category, ...)."""
    return stats.building(name)


def _sim_levels(name: str) -> int:
    """How many levels of a building the simulator has data for."""
    return stats.max_level("building", name)


def _sim_size(name: str) -> int | None:
    try:
        return int(_sim_stats(name).size)
    except Exception:
        return None


def _is_trap(name: str) -> bool:
    if name in _TRAPS:
        return True
    try:
        return _sim_stats(name).category == "trap"
    except Exception:
        return False


def supported_ths() -> list[int]:
    """Town hall levels the generators can build for: 1..12, limited by the
    town hall levels the simulator has data for."""
    top = min(MAX_TH, _sim_levels("town_hall"))
    return list(range(MIN_TH, top + 1))


# -------------------------------------------------------------- validation

def _entries(layout: Iterable) -> tuple[list[tuple[str, int, int, int]], list[str]]:
    """Normalize a layout (Placements or plain dicts) into tuples."""
    good, problems = [], []
    if isinstance(layout, (str, bytes, dict)) or not isinstance(layout, Iterable):
        return [], ["layout must be a list of buildings"]
    for i, item in enumerate(layout):
        if isinstance(item, Placement):
            raw = (item.name, item.x, item.y, item.level)
        elif isinstance(item, dict):
            missing = [k for k in ("name", "x", "y") if k not in item]
            if missing:
                problems.append(f"entry {i}: missing {', '.join(missing)}")
                continue
            raw = (item["name"], item["x"], item["y"], item.get("level", 1))
        else:
            problems.append(f"entry {i}: not a building ({type(item).__name__})")
            continue
        name, x, y, level = raw
        if not isinstance(name, str) or not name:
            problems.append(f"entry {i}: name must be a non-empty string")
            continue
        nums = []
        for label, v in (("x", x), ("y", y), ("level", level)):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                if isinstance(v, float) and v.is_integer():
                    v = int(v)
                else:
                    problems.append(f"entry {i} ({name}): {label} must be a whole number, got {v!r}")
                    break
            nums.append(int(v))
        else:
            good.append((name, *nums))
    return good, problems


def _town_hall_levels(entries: list[tuple[str, int, int, int]]) -> list[int]:
    return [lv for name, _, _, lv in entries if name == "town_hall"]


def infer_th(layout: Iterable) -> int:
    """Town hall level of a layout = the level of its town hall building."""
    entries, _ = _entries(layout)
    levels = _town_hall_levels(entries)
    if not levels:
        raise ValueError("layout has no town hall")
    if len(levels) > 1:
        raise ValueError(f"layout has {len(levels)} town halls")
    return levels[0]


def validate_layout(layout: Iterable, th: int | None = None, max_reports: int = 20) -> list[str]:
    """Problems that make a layout wrong, as readable sentences ([] = valid).

    Checks: malformed entries, building names the simulator does not know,
    footprints off the map or overlapping, exactly one town hall, counts over
    the real cap for the town hall level, levels above what the town hall
    level allows or above what the simulator has data for, and modes the
    simulator would refuse (a mode on a building without modes, an unknown
    mode, or one the building's level cannot hold).

    `th` defaults to the level of the layout's town hall. Buildings the
    simulator does not model are reported but still checked for bounds and
    overlaps when their real size is known.
    """
    entries, problems = _entries(layout)
    sim = set(sim_buildings())

    # Town hall.
    th_levels = _town_hall_levels(entries)
    if not th_levels:
        problems.append("no town hall")
    elif len(th_levels) > 1:
        problems.append(f"{len(th_levels)} town halls (a base has exactly one)")
    if th is None:
        th = th_levels[0] if len(th_levels) == 1 else None
        if th is not None and not MIN_TH <= th <= MAX_TH:
            problems.append(f"town hall level {th} is outside {MIN_TH}..{MAX_TH}; caps not checked")
            th = None
    else:
        th = _check_th(th)
        for lv in th_levels:
            if lv != th:
                problems.append(f"town hall is level {lv} but the layout was checked as TH{th}")

    # Names.
    unknown = sorted({n for n, *_ in entries if n not in sim})
    for name in unknown:
        if name in _tables()[0]:
            problems.append(f"'{name}' is a real building the simulator does not model yet")
        else:
            problems.append(f"unknown building '{name}'")

    # Bounds and overlaps.
    owner = np.full((MAP_SIZE, MAP_SIZE), -1, dtype=np.int32)
    overlaps: list[str] = []
    for i, (name, x, y, _) in enumerate(entries):
        size = _sim_size(name) or _REAL_SIZES.get(name)
        if size is None:
            continue   # unknown footprint: already reported by name
        if x < 0 or y < 0 or x + size > MAP_SIZE or y + size > MAP_SIZE:
            problems.append(f"{name} at ({x}, {y}) is off the {MAP_SIZE}x{MAP_SIZE} map")
            continue
        hit = owner[x:x + size, y:y + size]
        for j in sorted(set(hit[hit >= 0].tolist())):
            on, ox, oy, _ = entries[j]
            overlaps.append(f"{name} at ({x}, {y}) overlaps {on} at ({ox}, {oy})")
        owner[x:x + size, y:y + size] = i
    problems += overlaps[:max_reports]
    if len(overlaps) > max_reports:
        problems.append(f"... and {len(overlaps) - max_reports} more overlaps")

    # Counts against the real caps.
    counts: dict[str, int] = {}
    for name, *_ in entries:
        counts[name] = counts.get(name, 0) + 1
    if th is not None:
        caps = building_caps(th)
        for name, n in sorted(counts.items()):
            if name == "town_hall" or name not in caps:
                continue
            if n > caps[name]:
                allowed = "has none" if caps[name] == 0 else f"allows {caps[name]}"
                problems.append(f"{n} x {name}: TH{th} {allowed}")

    # Levels.
    seen: set[tuple[str, int]] = set()
    for name, x, y, level in entries:
        if (name, level) in seen:
            continue
        seen.add((name, level))
        if level < 1:
            problems.append(f"{name} at ({x}, {y}) has level {level} (levels start at 1)")
            continue
        if name in sim:
            top = _sim_levels(name)
            if level > top:
                problems.append(f"{name} level {level}: the simulator only has data up to level {top}")
        if th is not None and name != "town_hall":
            real = max_building_level(name, th)
            if real and level > real:
                problems.append(f"{name} level {level}: TH{th} allows at most level {real}")

    # Modes, checked the way the simulator checks them when it builds the base.
    problems += _mode_problems(layout, sim)
    return problems


def _mode_problems(layout: Iterable, sim: set[str]) -> list[str]:
    """A mode on a building that has none, a mode the building does not know,
    or one its level cannot hold (a spell tower: poison from level 2,
    invisibility from 3), as World refuses them."""
    problems: list[str] = []
    if isinstance(layout, (str, bytes, dict)) or not isinstance(layout, Iterable):
        return problems
    seen: set[tuple] = set()
    for item in layout:
        if isinstance(item, Placement):
            name, x, y, level, mode = item.name, item.x, item.y, item.level, getattr(item, "mode", None)
        elif isinstance(item, dict) and {"name", "x", "y"} <= set(item):
            name, x, y, level, mode = item["name"], item["x"], item["y"], item.get("level", 1), item.get("mode")
        else:
            continue
        if mode is None:
            continue        # every building takes no mode (its default one)
        if not isinstance(name, str) or name not in sim or isinstance(level, bool) \
                or not isinstance(level, (int, np.integer)) or not 1 <= level <= _sim_levels(name):
            continue        # already reported, or a level the simulator has no data for
        key = (name, int(level), mode)
        if key in seen:
            continue
        seen.add(key)
        try:
            st = stats.building(name)
        except (KeyError, ValueError):
            continue
        if st.category == "banner":
            continue        # a hero banner takes no mode
        if st.guardian_from:
            # DEF-36: the mode of a guardian's post (the town hall at 18, the
            # guardian shrine from 19) names the guardian; DEF-39: a level 19
            # town hall's names its troops.
            here = stats.building(name, int(level))
            if here.guardians:
                if mode not in here.guardians:
                    problems.append(f"{name} at ({x}, {y}): the guardian is one of {list(here.guardians)}, "
                                    f"not {mode!r}")
            elif here.hall_troops:
                options = [n for n, *_ in here.hall_troops]
                if mode not in options:
                    problems.append(f"{name} at ({x}, {y}): a level {level} town hall holds one of {options}, "
                                    f"not {mode!r}")
            else:
                problems.append(f"{name} at ({x}, {y}): a level {level} town hall has no guardian "
                                f"and takes no mode (got {mode!r})")
            continue
        if st.stage_at:
            problems.append(f"{name} at ({x}, {y}) has no mode (got {mode!r}): its stage follows the "
                            f"buildings destroyed")
            continue
        if st.category == "trap":
            if st.spawned:
                if mode not in (None, "ground", "air"):
                    problems.append(f"{name} at ({x}, {y}): a skeleton trap's mode is 'ground' or 'air', "
                                    f"not {mode!r}")
            else:
                problems.append(f"{name} at ({x}, {y}) has no mode (got {mode!r})")
            continue
        try:
            stats.building(name, int(level), mode)
        except ValueError as e:
            problems.append(f"{name} at ({x}, {y}): {e}")
    return problems


def lint_layout(layout: Iterable) -> list[str]:
    """Warnings about a layout that is valid but probably not what was meant:
    buildings sealed in by other buildings (the simulator's troops cannot
    path to them), deployable ground enclosed inside the base, unused walls.
    """
    entries, _ = _entries(layout)
    warnings: list[str] = []
    solid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)   # non-wall buildings
    taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)   # anything with a red zone
    placed = []
    for name, x, y, _ in entries:
        size = _sim_size(name) or _REAL_SIZES.get(name)
        if size is None or x < 0 or y < 0 or x + size > MAP_SIZE or y + size > MAP_SIZE:
            continue
        if _is_trap(name):
            continue
        taken[x:x + size, y:y + size] = True
        if name != "wall" and name not in _BANNERS:
            solid[x:x + size, y:y + size] = True
            placed.append((name, x, y, size))

    # Tiles a troop can stand on or break through, reachable from the border.
    open_ = _flood_from_border(~solid)
    for name, x, y, size in placed:
        x0, y0, x1, y1 = max(x - 1, 0), max(y - 1, 0), min(x + size + 1, MAP_SIZE), min(y + size + 1, MAP_SIZE)
        touching = open_[x0:x1, y:y + size].any() or open_[x:x + size, y0:y1].any()
        if not touching:
            warnings.append(f"{name} at ({x}, {y}) is sealed in by other buildings; "
                            "troops have no path to it")

    # Deployable tiles (more than 1 tile from every building) cut off from the border.
    pockets = _pockets(taken)
    if pockets.any():
        px, py = (int(v) for v in np.argwhere(pockets)[0])
        warnings.append(f"{int(pockets.sum())} deployable tiles are enclosed inside the base "
                        f"(for example ({px}, {py}))")

    try:
        th = infer_th(layout)
        cap = building_caps(th)["wall"]
        used = sum(1 for n, *_ in entries if n == "wall")
        if used < cap:
            warnings.append(f"uses {used} of the {cap} walls TH{th} allows")
    except ValueError:
        pass
    return warnings


def _flood_from_border(passable: np.ndarray) -> np.ndarray:
    """Tiles of `passable` 4-connected to the map border."""
    seen = np.zeros_like(passable)
    seen[0, :], seen[-1, :], seen[:, 0], seen[:, -1] = passable[0, :], passable[-1, :], passable[:, 0], passable[:, -1]
    while True:
        grown = seen.copy()
        grown[1:, :] |= seen[:-1, :]
        grown[:-1, :] |= seen[1:, :]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= passable
        if (grown == seen).all():
            return seen
        seen = grown


def _pockets(taken: np.ndarray) -> np.ndarray:
    """Deployable tiles (more than one tile from anything in `taken`) that
    are cut off from the map border: places inside a base where troops
    could be dropped behind the outer buildings."""
    red = _box_sum(taken, 1, 1, 1) > 0
    return ~red & ~_flood_from_border(~red)


def _box_sum(mask: np.ndarray, w: int, h: int, pad: int) -> np.ndarray:
    """out[x, y] = how many tiles of `mask` lie in the w x h box whose
    top-left tile is (x, y), grown by `pad` tiles on every side."""
    n = MAP_SIZE
    kw, kh = w + 2 * pad, h + 2 * pad
    m = np.zeros((n + kw, n + kh), dtype=np.int32)
    m[pad:pad + n, pad:pad + n] = mask
    c = np.zeros((n + kw + 1, n + kh + 1), dtype=np.int32)
    c[1:, 1:] = m.cumsum(0).cumsum(1)
    return c[kw:kw + n, kh:kh + n] - c[0:n, kh:kh + n] - c[kw:kw + n, 0:n] + c[0:n, 0:n]


# -------------------------------------------------------------- generators
#
# How the generators think about a base (the same vocabulary people use):
#
#   room      a rectangle of tiles closed off by a wall ring. Neighbouring
#             rooms share their wall, which is what makes compartments cheap.
#   housed    a building that sits inside a room.
#   shield    the buildings outside the walls. Troops have to chew through
#             them (under fire) before they reach a wall.
#   lane      a 1-tile strip left empty on purpose so every building can be
#             reached and no two buildings fuse into one block.
#
# Each style is a different answer to "what goes in the rooms, where is the
# town hall, and where does everything else go". All of them spend exactly
# the walls the town hall level allows.

EDGE = 3   # same border as basegen: keeps room to deploy on every side

FREE, BUILDING, WALL, KEEP, LANE, TRAP = 0, 1, 2, 3, 4, 5
# KEEP: empty on purpose (inside a room, in front of a door); nothing is built there.
# LANE: where a wall would be at a town hall level that has no walls yet.

STYLES: dict[str, str] = {
    "turtle": "Town hall in the walled core next to the splash defense, other defenses "
              "in rooms around it, storages and the rest packed outside as a shield.",
    "compartment": "Every defense in its own small room, rooms sharing walls, so one "
                   "breach opens only one building.",
    "farming": "Storages and the splash defense in the core, town hall left outside "
               "far from the base: gives up a star to keep the loot.",
    "funnel": "One ring with deliberate doors that lead troops into lanes between the "
              "defenses; the town hall sits in the middle (in its own keep when walls allow).",
    "spread": "Anti-3-star: every defense on its own walled island, the rest two tiles apart "
              "so the base is as wide as it can be, builder huts in the map corners to run out the clock.",
    "corner": "The whole base pushed into one corner of the map with the town hall "
              "deepest, so it can only be approached from two sides.",
}


class _Canvas:
    """The map being drawn, plus the buildings still to place."""

    def __init__(self, th: int, rng: np.random.Generator):
        self.th = th
        self.rng = rng
        self.grid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.int8)
        self.out: list[Placement] = []
        self.cut_corners: list[list[tuple[int, int]]] = []   # per room: corners left out to save walls
        self.doors: list[tuple[tuple[int, int], tuple[int, int]]] = []   # (tile, outward dir)
        self.centers: dict[str, list[tuple[float, float]]] = {}

        caps = building_caps(th)
        self.inv: dict[str, int] = {}
        self.role: dict[str, str] = {}
        self.size: dict[str, int] = {}
        self.level: dict[str, int] = {}
        for name in sim_buildings():
            n = caps.get(name, 0)
            if name in _TYPICAL:
                n = min(n, _TYPICAL[name][th - 1])
            if name in _RUIN and th < _REBUILT_AT:
                n = 0   # still a ruin
            if name in _BANNERS:
                n = 0   # see _BANNERS
            if n <= 0:
                continue
            st = _sim_stats(name)
            self.inv[name] = n
            self.size[name] = int(st.size)
            self.level[name] = max(1, min(max_building_level(name, th) or th, _sim_levels(name)))
            self.role[name] = self._role(name, st)
        self.walls_left = self.inv.pop("wall", 0)
        self.has_walls = self.walls_left > 0
        self.inv.pop("town_hall", None)

    @staticmethod
    def _role(name: str, st) -> str:
        cat = getattr(st, "category", "other")
        if cat == "town_hall":
            return "town_hall"
        if cat == "wall":
            return "wall"
        if cat == "trap" or name in _TRAPS:
            return "trap"
        if cat == "defense":
            if getattr(st, "splash_radius", 0) > 0:
                return "splash"
            if getattr(st, "hits_air", False) and not getattr(st, "hits_ground", True):
                return "air"
            return "point"
        if name.endswith("_storage"):
            return "storage"
        if name == "clan_castle":
            return "castle"
        if name in _HUTS:
            return "hut"
        if cat == "resource":
            return "collector"
        return "army"

    # ---------------------------------------------------------- inventory

    def take(self, *roles: str) -> list[str]:
        """Remove and return every remaining building with one of these roles,
        most valuable first within a role, kinds interleaved."""
        out: list[str] = []
        for role in roles:
            names = [n for n in self.inv if self.role[n] == role and self.inv[n] > 0]
            if role == "point":   # longer reach first: archer towers before cannons
                names.sort(key=lambda n: -getattr(_sim_stats(n), "range", 0))
            while any(self.inv[n] > 0 for n in names):
                for n in names:
                    if self.inv[n] > 0:
                        self.inv[n] -= 1
                        out.append(n)
        return out

    # ------------------------------------------------------------ drawing

    def put(self, name: str, x: int, y: int) -> None:
        s = self.size[name]
        cell = self.grid[x:x + s, y:y + s]
        assert cell.shape == (s, s) and not np.isin(cell, (BUILDING, WALL, TRAP)).any(), (name, x, y)
        self.grid[x:x + s, y:y + s] = TRAP if self.role.get(name) == "trap" else BUILDING
        p = Placement(name, int(x), int(y), int(self.level[name]))
        if name == "skeleton_trap":
            # Every second skeleton trap is set to air mode.
            p.mode = "air" if sum(q.name == name for q in self.out) % 2 else "ground"
        elif name == "x_bow":
            # Every second X-Bow hits air too.
            p.mode = "ground_and_air" if sum(q.name == name for q in self.out) % 2 else "ground"
        elif name == "inferno_tower":
            # Every second inferno tower is set to multi mode (DEF-16).
            p.mode = "multi" if sum(q.name == name for q in self.out) % 2 else "single"
        elif name == "spell_tower":
            # DEF-28: the first spell tower holds invisibility, the second rage,
            # a third poison (as far as the tower's level allows; an
            # ASSUMPTION about what players load).
            k = sum(q.name == name for q in self.out)
            allowed = [m for m in ("invisibility", "rage", "poison")
                       if _SPELL_TOWER_FROM[m] <= p.level] or ["rage"]
            p.mode = allowed[k % len(allowed)]
        self.out.append(p)
        self.centers.setdefault(name, []).append((x + s / 2, y + s / 2))

    def put_walls(self, tiles: Iterable[tuple[int, int]]) -> int:
        """Build walls on the free tiles among `tiles` (a lane where the town
        hall level has no walls). Returns how many pieces were used."""
        used = 0
        for x, y in tiles:
            if self.grid[x, y] not in (FREE, KEEP):
                continue
            if not self.has_walls:
                self.grid[x, y] = LANE
                continue
            if self.walls_left <= 0:
                continue
            self.grid[x, y] = WALL
            self.out.append(Placement("wall", int(x), int(y), int(self.level["wall"])))
            self.walls_left -= 1
            used += 1
        return used

    @property
    def wallish(self) -> np.ndarray:
        return (self.grid == WALL) | (self.grid == LANE)

    def keep(self, x: int, y: int, w: int, h: int) -> None:
        cell = self.grid[x:x + w, y:y + h]
        cell[cell == FREE] = KEEP

    # -------------------------------------------------------------- rooms

    @staticmethod
    def ring(x: int, y: int, w: int, h: int, corners: bool = True) -> list[tuple[int, int]]:
        tiles = [(i, j) for i in range(x, x + w) for j in (y - 1, y + h)]
        tiles += [(i, j) for j in range(y, y + h) for i in (x - 1, x + w)]
        if corners:
            tiles += [(x - 1, y - 1), (x + w, y - 1), (x - 1, y + h), (x + w, y + h)]
        return tiles

    def room_cost(self, x: int, y: int, w: int, h: int, corners: bool = True) -> int:
        return sum(1 for t in self.ring(x, y, w, h, corners) if self.grid[t] not in (WALL, LANE))

    def build_room(self, x: int, y: int, w: int, h: int, corners: bool = True) -> None:
        if not corners:
            self.cut_corners.append([t for t in ((x - 1, y - 1), (x + w, y - 1), (x - 1, y + h), (x + w, y + h))
                                     if self.grid[t] == FREE])
        self.put_walls(self.ring(x, y, w, h, corners))

    def affordable(self, cost: int) -> bool:
        return not self.has_walls or cost <= self.walls_left

    def find_room(self, w: int, h: int, anchor: tuple[float, float],
                  attach: bool = True) -> tuple[int, int, bool] | None:
        """Best place for a new w x h room: prefers sharing walls with the
        rooms already there (cheap) and staying close to `anchor`. Returns
        (x, y, with_corners) or None when no room is affordable."""
        g = self.grid
        n = MAP_SIZE
        inside_free = _box_sum(g != FREE, w, h, 0) == 0
        ring_clear = _box_sum((g == BUILDING) | (g == KEEP) | (g == TRAP), w, h, 1) == 0
        walls = self.wallish
        shared = _box_sum(walls, w, h, 1)                    # ring tiles already built
        xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        ok = inside_free & ring_clear
        ok &= (xs - 1 >= EDGE) & (ys - 1 >= EDGE) & (xs + w + 1 <= n - EDGE) & (ys + h + 1 <= n - EDGE)
        if attach and walls.any():
            ok &= shared >= 3
        if not ok.any():
            return None
        full = 2 * (w + h) + 4 - shared
        # Corners of the new ring that are not built yet can be left out:
        # walls touching diagonally still close the room.
        pad = np.zeros((n + 2, n + 2), dtype=bool)
        pad[1:-1, 1:-1] = walls
        missing = np.zeros((n, n), dtype=np.int32)
        for dx, dy in ((-1, -1), (w, -1), (-1, h), (w, h)):
            cx, cy = np.clip(xs + dx + 1, 0, n + 1), np.clip(ys + dy + 1, 0, n + 1)
            missing += ~pad[cx, cy]
        cut = full - missing
        budget = self.walls_left if self.has_walls else 10 ** 6
        use_full = full <= budget
        cost = np.where(use_full, full, cut)
        ok &= cost <= budget
        if not ok.any():
            return None
        dist = np.hypot(xs + w / 2 - anchor[0], ys + h / 2 - anchor[1])
        score = cost + 0.35 * dist + self.rng.uniform(0, 0.8, size=(n, n))
        score[~ok] = np.inf
        x, y = (int(v) for v in np.unravel_index(np.argmin(score), score.shape))
        return x, y, bool(use_full[x, y])

    def house(self, names: list[str], anchor: tuple[float, float]) -> list[str]:
        """Give each building its own tight room next to the existing rooms
        while walls last. Returns the buildings that did not get one."""
        rest = []
        for name in names:
            s = self.size[name]
            spot = self.find_room(s, s, anchor) if s <= 3 else None
            if spot is None:
                rest.append(name)
                continue
            x, y, corners = spot
            self.build_room(x, y, s, s, corners)
            self.put(name, x, y)
        return rest

    def fill_room(self, x: int, y: int, w: int, h: int, items: list[tuple[str, int, int]]) -> None:
        """Place a pack of buildings (offsets inside the room), mirrored at random."""
        flip_x, flip_y = self.rng.random() < 0.5, self.rng.random() < 0.5
        for name, dx, dy in items:
            s = self.size[name]
            px = w - dx - s if flip_x else dx
            py = h - dy - s if flip_y else dy
            self.put(name, x + px, y + py)
        self.keep(x, y, w, h)

    def spend_leftover_walls(self) -> None:
        """Use every remaining wall piece: first restore corners that were
        left out (a whole room at a time, so rings stay symmetric), then grow
        short arms out of the outer corners of the walls (they split the
        ground outside into lanes)."""
        if not self.has_walls:
            return
        for room in self.cut_corners:
            room = [t for t in room if self.grid[t] == FREE]
            if room and len(room) <= self.walls_left:
                self.put_walls(room)
        self.cut_corners = []
        walls = [tuple(int(v) for v in t) for t in np.argwhere(self.grid == WALL)]
        if not walls or self.walls_left <= 0:
            return
        tips = []
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            tip = max(walls, key=lambda p: (sx * p[0] + sy * p[1], sx * p[0]))
            tips.append([tip, (sx, 0) if self.rng.random() < 0.5 else (0, sy)])
        self._grow_arms(tips)
        # Anything still left (arms ran into the border): thicken the ring.
        if self.walls_left > 0:
            for x, y in walls:
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if self.walls_left > 0 and self._arm_ok(nx, ny):
                        self.put_walls([(nx, ny)])

    def _arm_ok(self, x: int, y: int) -> bool:
        return (EDGE <= x < MAP_SIZE - EDGE and EDGE <= y < MAP_SIZE - EDGE
                and self.grid[x, y] == FREE)

    def _grow_arms(self, tips: list, max_len: int = 6) -> None:
        length = [0] * len(tips)
        alive = [True] * len(tips)
        while self.walls_left > 0 and any(alive):
            for i, (tip, d) in enumerate(tips):
                if not alive[i] or self.walls_left <= 0:
                    continue
                nxt = (tip[0] + d[0], tip[1] + d[1])
                if length[i] >= max_len or not self._arm_ok(*nxt):
                    alive[i] = False
                    continue
                self.put_walls([nxt])
                tips[i][0] = nxt
                length[i] += 1

    # ---------------------------------------------------- free placement

    def spots(self, s: int, pad: int = 1, wall_pad: int = 1, edge: int = EDGE) -> np.ndarray:
        """Bool grid of top-left tiles where an s x s building fits with
        `pad` empty tiles to other buildings and `wall_pad` to walls."""
        g = self.grid
        n = MAP_SIZE
        ok = _box_sum(g != FREE, s, s, 0) == 0
        ok &= _box_sum(g == BUILDING, s, s, pad) == 0
        if wall_pad:
            ok &= _box_sum(g == WALL, s, s, wall_pad) == 0
        xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        ok &= (xs >= edge) & (ys >= edge) & (xs + s <= n - edge) & (ys + s <= n - edge)
        return ok

    def place(self, name: str, score, pads=((1, 1), (1, 0), (0, 0)), tries: int = 6) -> tuple[int, int]:
        """Put `name` on the fitting spot with the lowest score(cx, cy).
        Among the best few spots, one that does not wall off a pocket of
        deployable ground inside the base is preferred. Spacing is relaxed
        step by step if the map is too full."""
        s = self.size[name]
        n = MAP_SIZE
        xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        for edge in (EDGE, 1, 0):
            for pad, wall_pad in pads:
                ok = self.spots(s, pad, wall_pad, edge)
                if not ok.any():
                    continue
                sc = np.asarray(score(xs + s / 2, ys + s / 2), dtype=float)
                sc = np.where(ok, sc + self.rng.uniform(0, 0.6, size=sc.shape), np.inf)
                order = np.argsort(sc, axis=None)[:tries]
                spots = [tuple(int(v) for v in np.unravel_index(i, sc.shape)) for i in order
                         if np.isfinite(sc.flat[i])]
                taken = (self.grid == BUILDING) | (self.grid == WALL)
                before = int(_pockets(taken).sum())
                x, y = spots[0]
                for cx, cy in spots:
                    trial = taken.copy()
                    trial[cx:cx + s, cy:cy + s] = True
                    if int(_pockets(trial).sum()) <= before:
                        x, y = cx, cy
                        break
                self.put(name, x, y)
                return x, y
        raise RuntimeError(f"no room left on the map for {name}")

    def place_near(self, name: str, anchor: tuple[float, float], apart: list | None = None,
                   pads=((1, 1), (1, 0), (0, 0))) -> tuple[int, int]:
        """As close to `anchor` as possible. With `apart` (a list of points),
        take the spot on the innermost ring that is farthest from them, so
        defenses end up on different sides and cover each other."""
        def score(cx, cy):
            d = np.hypot(cx - anchor[0], cy - anchor[1])
            if not apart:
                return d
            ok = self.spots(self.size[name], *pads[0])
            if not ok.any():
                return d
            dd = np.full(d.shape, np.inf)
            dd[ok] = d[ok]
            near = d <= dd.min() + 2.5
            far = np.min([np.hypot(cx - px, cy - py) for px, py in apart], axis=0)
            return np.where(near, -far, 1000 + d)
        return self.place(name, score, pads)

    def all_centers(self, names: Iterable[str] | None = None) -> list[tuple[float, float]]:
        return [c for n, cs in self.centers.items() if names is None or n in names for c in cs]

    # --------------------------------------------------------------- traps

    def place_traps(self, anchor: tuple[float, float]) -> None:
        """Traps go where troops are forced to walk: in front of doors, in
        the lanes between buildings, and deeper in the base than not.

        How deep depends on the base: real bases keep all their traps tight
        in the core or spread them out (the solver's trap prior found this on
        23 labelled bases). Each base draws an exponent from
        `TRAP_TIGHTNESS` first; a tile's weight is its depth (1.05 at
        `anchor`, 0.05 at the farthest building and beyond) to that power,
        three times more in front of a door, and every trap is drawn on its
        own from those weights."""
        traps = self.take("trap")
        if not traps:
            return
        self.trap_tightness = k = TRAP_TIGHTNESS[int(self.rng.integers(len(TRAP_TIGHTNESS)))]
        n = MAP_SIZE
        xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        door = np.zeros((n, n), dtype=bool)
        for (dx, dy), (ox, oy) in self.doors:
            for j in range(0, 3):
                tx, ty = dx + ox * j, dy + oy * j
                if 0 <= tx < n and 0 <= ty < n:
                    door[tx, ty] = True
        reach = max((math.hypot(cx - anchor[0], cy - anchor[1]) for cs in self.centers.values() for cx, cy in cs),
                    default=n / 2) + 1.0
        for name in traps:
            s = self.size[name]
            g = self.grid
            free = _box_sum(np.isin(g, (BUILDING, WALL, TRAP)), s, s, 0) == 0
            free &= (xs >= EDGE) & (ys >= EDGE) & (xs + s <= n - EDGE) & (ys + s <= n - EDGE)
            beside = _box_sum(g == BUILDING, s, s, 1) > 0      # hidden next to a building
            ok = free & beside & (_box_sum(g == TRAP, s, s, 2) == 0)   # not bunched up
            if not ok.any():
                # A full map (town hall 13): bunched up, then anywhere free.
                ok = free & beside
                if not ok.any():
                    ok = free
            if not ok.any():
                # No room left for this trap (a crowded town hall 19 map):
                # make_base draws the base again.
                raise RuntimeError(f"no room for a {name}")
            depth = 0.05 + np.clip(1.0 - np.hypot(xs + s / 2 - anchor[0], ys + s / 2 - anchor[1]) / reach, 0.0, 1.0)
            w = np.where(ok, depth ** k * (1.0 + 2.0 * door), 0.0).ravel()
            i = int(self.rng.choice(w.size, p=w / w.sum()))
            self.put(name, *divmod(i, n))


def sample_traps(layout: Iterable[Placement], th: int | None = None,
                 rng: np.random.Generator | None = None,
                 anchor: tuple[float, float] | None = None) -> list[Placement]:
    """`layout` with its own traps replaced by a set drawn the way the base
    generators place traps (`_Canvas.place_traps`), for a solver to plan
    against traps it cannot see. Nothing the generators make changes.

    The same rules as the generators: every trap the town hall has room
    for, at the level they give it, interleaved by kind in the same order;
    a trap style (an exponent from `TRAP_TIGHTNESS`) drawn first; each trap
    on free ground inside the border, next to a building and at least two
    tiles from the other traps (relaxed, as there, on a full map); a tile's
    weight its depth from the base's anchor to that power, three times more
    on a door and the two tiles in front of it.

    What a generator knew and a layout does not say is read from the
    layout. The anchor (the point the base was built around) is, unless
    given, the town hall's middle or the middle of the defenses, one of the
    two at random each draw: the first is right for most styles, the second
    where the town hall stands away from the core (farming, spread).
    Doors are gaps one tile wide in a wall line, with walled-in ground on one
    side and the outside on the other. Hero banners, which the generators add
    after the traps, are kept clear.
    """
    rng = rng if rng is not None else np.random.default_rng()
    base = [p for p in layout if not _is_trap(p.name)]
    th = int(th) if th is not None else infer_th(base)
    n = MAP_SIZE
    caps = building_caps(th)
    kinds = [name for name in sim_buildings() if _is_trap(name) and caps.get(name, 0) > 0]
    left = {name: int(caps[name]) for name in kinds}
    traps: list[str] = []
    while any(left.values()):                 # interleaved, as `_Canvas.take` does
        for name in kinds:
            if left[name] > 0:
                left[name] -= 1
                traps.append(name)
    if not traps:
        return base
    building = np.zeros((n, n), dtype=bool)
    wall = np.zeros((n, n), dtype=bool)
    banner = np.zeros((n, n), dtype=bool)
    centers, defenses, hall = [], [], None
    for p in base:
        st = _sim_stats(p.name)
        x1, y1 = p.x + int(st.size), p.y + int(st.size)
        if p.name in _BANNERS:
            banner[max(p.x, 0):x1, max(p.y, 0):y1] = True
            continue
        if st.category == "wall":
            wall[max(p.x, 0):x1, max(p.y, 0):y1] = True
            continue
        building[max(p.x, 0):x1, max(p.y, 0):y1] = True
        c = (p.x + st.size / 2, p.y + st.size / 2)
        centers.append(c)
        if st.category == "defense" and not getattr(st, "hidden", False):
            defenses.append(c)
        if st.category == "town_hall":
            hall = c
    if not centers:
        return base
    k = TRAP_TIGHTNESS[int(rng.integers(len(TRAP_TIGHTNESS)))]
    if anchor is None:
        options = [a for a in (hall, tuple(np.mean(defenses, axis=0)) if defenses else None) if a is not None]
        anchor = options[int(rng.integers(len(options)))] if options else tuple(np.mean(centers, axis=0))
    reach = max(math.hypot(cx - anchor[0], cy - anchor[1]) for cx, cy in centers) + 1.0

    # Doors: an open tile between two walls in a line, open on both other
    # sides, one of which is walled in (with every such gap closed) and the
    # other not. A door counts with the two tiles in front of it.
    door = np.zeros((n, n), dtype=bool)
    if wall.any():
        open_ = ~building & ~wall
        pad = np.pad(wall, 1)
        gap_x = pad[:-2, 1:-1] & pad[2:, 1:-1]      # walls left and right: a gap in a row of walls
        gap_y = pad[1:-1, :-2] & pad[1:-1, 2:]
        gap = open_ & (gap_x | gap_y)
        outside = _flood_from_border(open_ & ~gap)
        inside = open_ & ~gap & ~outside
        for x, y in zip(*np.nonzero(gap)):
            for (dx, dy), along in (((0, 1), gap_x), ((1, 0), gap_y)):
                if not along[x, y]:
                    continue
                for sx in (-1, 1):
                    ix, iy = x - sx * dx, y - sx * dy        # walled-in side
                    ox, oy = sx * dx, sx * dy                # out of the base
                    if 0 <= ix < n and 0 <= iy < n and inside[ix, iy]:
                        for j in range(3):
                            tx, ty = x + ox * j, y + oy * j
                            if 0 <= tx < n and 0 <= ty < n:
                                door[tx, ty] = True

    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    taken = building | wall
    placed = np.zeros((n, n), dtype=bool)
    out = list(base)
    for name in traps:
        s = int(_sim_stats(name).size)
        free = _box_sum(taken | placed, s, s, 0) == 0
        free &= _box_sum(banner, s, s, 0) == 0
        free &= (xs >= EDGE) & (ys >= EDGE) & (xs + s <= n - EDGE) & (ys + s <= n - EDGE)
        beside = _box_sum(building, s, s, 1) > 0
        ok = free & beside & (_box_sum(placed, s, s, 2) == 0)
        if not ok.any():
            ok = free & beside
            if not ok.any():
                ok = free
        if not ok.any():
            continue
        depth = 0.05 + np.clip(1.0 - np.hypot(xs + s / 2 - anchor[0], ys + s / 2 - anchor[1]) / reach, 0.0, 1.0)
        w = np.where(ok, depth ** k * (1.0 + 2.0 * door), 0.0).ravel()
        i = int(rng.choice(w.size, p=w / w.sum()))
        x, y = divmod(i, n)
        placed[x:x + s, y:y + s] = True
        level = max(1, min(max_building_level(name, th) or th, _sim_levels(name)))
        p = Placement(name, int(x), int(y), int(level))
        if name == "skeleton_trap":
            p.mode = "air" if sum(q.name == name for q in out) % 2 else "ground"
        out.append(p)
    return out


# How the generators' hidden buildings (hidden teslas) are drawn back
# (`sample_hidden`). A tesla is a small point defense: the generators give it
# a tight walled room of its own while walls last (`_Canvas.house`) and
# otherwise put it on the innermost free ring, away from the other defenses
# (`_shield`). Fit on 90 generated town hall 13-17 bases (seeds of their own,
# not the fixtures), a tesla at a time: a walled-in empty 2x2 room is a tesla
# all but always (every one of them was), other spots go by depth from the
# base's anchor and distance from the other defenses. -2.25 nats a tesla
# under these weights against -4.41 under the solver's own guess
# (`solve._hidden_weights`, made for real bases).
_HIDDEN_ROOM = 1000.0      # weight of an empty 2x2 room closed by walls on every side
_HIDDEN_TOUCHING = 0.3     # of a spot next to a building or a wall (the first choice keeps a tile clear)
_HIDDEN_DEPTH = 0.4        # weight exp(-distance / (this * the base's reach)) from the anchor
_HIDDEN_APART = 3.0        # extra weight per 10 tiles from the nearest defense (up to 20)


def _hidden_spot_weights(building: np.ndarray, wall: np.ndarray, blocked: np.ndarray, s: int,
                         anchor: tuple[float, float], reach: float,
                         defenses: list[tuple[float, float]]) -> np.ndarray:
    """Weight of each top-left tile for an s x s hidden building (see
    `sample_hidden`): 0 where it would overlap anything or leave the border."""
    n = MAP_SIZE
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    free = _box_sum(building | wall | blocked, s, s, 0) == 0
    free &= (xs >= EDGE) & (ys >= EDGE) & (xs + s <= n - EDGE) & (ys + s <= n - EDGE)
    clear = free & (_box_sum(building, s, s, 1) == 0) & (_box_sum(wall, s, s, 1) == 0)
    # A room: every tile along the four sides a wall (corners may be cut).
    pad = np.pad(wall, 1)
    corners = np.zeros((n, n), dtype=np.int64)
    for dx, dy in ((-1, -1), (s, -1), (-1, s), (s, s)):
        corners += pad[np.clip(xs + dx + 1, 0, n + 1), np.clip(ys + dy + 1, 0, n + 1)]
    sides = _box_sum(wall, s, s, 1) - _box_sum(wall, s, s, 0) - corners
    room = free & (sides >= 4 * s)
    weight = np.where(clear, 1.0, np.where(free, _HIDDEN_TOUCHING, 0.0))
    weight = np.where(room, _HIDDEN_ROOM, weight)
    cx, cy = xs + s / 2, ys + s / 2
    weight = weight * np.exp(-np.hypot(cx - anchor[0], cy - anchor[1]) / (_HIDDEN_DEPTH * reach))
    if defenses:
        far = np.min([np.hypot(cx - dx_, cy - dy_) for dx_, dy_ in defenses], axis=0)
        weight = weight * (1.0 + _HIDDEN_APART * np.clip(far / 10.0, 0.0, 2.0))
    return weight


def sample_hidden(layout: Iterable[Placement], th: int | None = None,
                  rng: np.random.Generator | None = None,
                  anchor: tuple[float, float] | None = None) -> list[Placement]:
    """`layout` with its own hidden buildings (hidden teslas) replaced by a
    set drawn the way the base generators place them, for a solver to plan
    against teslas it cannot see, as `sample_traps` does for traps. Nothing
    the generators make changes.

    As many as a generated base has (the town hall's cap), at the level the
    generators give them, one at a time on free ground inside the border, on
    no building, wall, trap or hero banner: an empty 2x2 room closed by walls
    is taken first (the generators wall a tesla in while walls last), then a
    spot by its depth from the anchor and its distance from the defenses,
    less where it touches a building or a wall (`_HIDDEN_*`). The anchor is
    read from the layout as in `sample_traps` (the town hall's middle or the
    middle of the defenses, one of the two at random each draw) unless
    given. The new buildings go in just before the first trap; the rest
    keeps its order.
    """
    rng = rng if rng is not None else np.random.default_rng()
    layout = list(layout)
    seen = [p for p in layout if not getattr(_sim_stats(p.name), "hidden", False)]
    th = int(th) if th is not None else infer_th(seen)
    caps = building_caps(th)
    kinds = [name for name in sim_buildings()
             if caps.get(name, 0) > 0 and getattr(_sim_stats(name), "hidden", False)]
    if not kinds:
        return seen
    n = MAP_SIZE
    building = np.zeros((n, n), dtype=bool)
    wall = np.zeros((n, n), dtype=bool)
    blocked = np.zeros((n, n), dtype=bool)        # traps and hero banners: not to stand on
    centers, defenses, hall = [], [], None
    for p in seen:
        st = _sim_stats(p.name)
        x1, y1 = p.x + int(st.size), p.y + int(st.size)
        if p.name in _BANNERS or _is_trap(p.name):
            blocked[max(p.x, 0):x1, max(p.y, 0):y1] = True
            continue
        if st.category == "wall":
            wall[max(p.x, 0):x1, max(p.y, 0):y1] = True
            continue
        building[max(p.x, 0):x1, max(p.y, 0):y1] = True
        c = (p.x + st.size / 2, p.y + st.size / 2)
        centers.append(c)
        if st.category == "defense":
            defenses.append(c)
        if st.category == "town_hall":
            hall = c
    if not centers:
        return seen
    if anchor is None:
        options = [a for a in (hall, tuple(np.mean(defenses, axis=0)) if defenses else None) if a is not None]
        anchor = options[int(rng.integers(len(options)))] if options else tuple(np.mean(centers, axis=0))
    reach = max(math.hypot(cx - anchor[0], cy - anchor[1]) for cx, cy in centers) + 1.0
    placed: list[Placement] = []
    for name in kinds:
        count = int(caps[name])
        if name in _TYPICAL:
            count = min(count, _TYPICAL[name][th - 1])
        s = int(_sim_stats(name).size)
        level = max(1, min(max_building_level(name, th) or th, _sim_levels(name)))
        for _ in range(count):
            w = _hidden_spot_weights(building, wall, blocked, s, anchor, reach, defenses).ravel()
            total = w.sum()
            if total <= 0:
                break
            x, y = divmod(int(rng.choice(w.size, p=w / total)), n)
            building[x:x + s, y:y + s] = True
            placed.append(Placement(name, int(x), int(y), int(level)))
    at = next((i for i, p in enumerate(seen) if _is_trap(p.name)), len(seen))
    return seen[:at] + placed + seen[at:]


# ------------------------------------------------------------------ styles

def _center(rng: np.random.Generator, jitter: int = 2) -> tuple[float, float]:
    mid = MAP_SIZE / 2
    return mid + int(rng.integers(-jitter, jitter + 1)), mid + int(rng.integers(-jitter, jitter + 1))


def _th_pack(c: _Canvas, companions: list[str], anchor: tuple[float, float]) -> list[str]:
    """Build the core room: the town hall with as many of `companions`
    (3, 1 or 0) as the walls pay for. Returns the companions not used."""
    packs = []
    # Without walls nothing is gained by packing buildings against the town hall.
    companions_ok = len(companions) if c.has_walls else 0
    if companions_ok >= 3:
        packs += [(3, 7, 7, True), (3, 7, 7, False)]
    if companions_ok >= 1:
        packs += [(1, 7, 4, True), (1, 7, 4, False)]
    packs += [(0, 4, 4, True), (0, 4, 4, False)]
    for k, w, h, corners in packs:
        if k and any(c.size[n] != 3 for n in companions[:k]):
            continue
        cost = 2 * (w + h) + (4 if corners else 0)
        if c.affordable(cost):
            break
    else:
        k, w, h, corners = 0, 4, 4, None   # not even a bare ring: town hall stands open
    if k == 1 and c.rng.random() < 0.5:
        w, h = h, w
    x, y = int(round(anchor[0] - w / 2)), int(round(anchor[1] - h / 2))
    if corners is not None:
        c.build_room(x, y, w, h, corners)
    if k == 3:
        items = [("town_hall", 0, 0), (companions[0], 4, 0), (companions[1], 0, 4), (companions[2], 4, 4)]
    elif k == 1:
        items = [("town_hall", 0, 0), (companions[0], 4, 0) if w == 7 else (companions[0], 0, 4)]
    else:
        items = [("town_hall", 0, 0)]
    c.fill_room(x, y, w, h, items)
    return companions[k:]


def _shield(c: _Canvas, anchor: tuple[float, float], loose_defenses: list[str],
            first: list[str] | None = None, pads=((1, 1), (1, 0), (0, 0)), huts: bool = True,
            big_first: bool = False) -> None:
    """Everything that is not housed, placed ring by ring around the walls:
    leftover defenses innermost and on different sides, then storages (the
    most hitpoints, so the best shield), then the rest, huts last."""
    for name in loose_defenses:
        apart = c.all_centers({n for n in c.centers if c.role.get(n) in ("splash", "air", "point")})
        c.place_near(name, anchor, apart or None, pads)
    for name in (first or []) + c.take("storage", "castle"):
        c.place_near(name, anchor, pads=pads)
    # Mix collectors and army buildings so no side is all one kind.
    rest = c.take("collector", "army")
    small = [n for n in rest if c.size[n] <= 3]
    big = [n for n in rest if c.size[n] > 3]
    for name in (big + small if big_first else small + big) + (c.take("hut") if huts else []):
        c.place_near(name, anchor, pads=pads)


def _defenses(c: _Canvas) -> list[str]:
    return c.take("splash", "air", "point")


def _gen_turtle(c: _Canvas, anchor: tuple[float, float] | None = None) -> None:
    a = anchor or _center(c.rng)
    rest = _th_pack(c, _defenses(c), a)
    rest = c.house(rest, a)
    loose = c.house(c.take("storage", "castle"), a) if not rest else []
    c.spend_leftover_walls()
    _shield(c, a, rest, first=loose)
    c.place_traps(a)


def _gen_corner(c: _Canvas) -> None:
    lo = EDGE + 6
    a = (lo + int(c.rng.integers(0, 3)), lo + int(c.rng.integers(0, 3)))
    _gen_turtle(c, a)


def _gen_compartment(c: _Canvas) -> None:
    a = _center(c.rng)
    defs = _defenses(c)
    # With few walls the defenses get the rooms and the town hall stands
    # between them; with enough for both, the town hall gets the middle room.
    th_first = not c.has_walls or c.walls_left >= 20 + 11 * min(2, len(defs))
    if th_first:
        _th_pack(c, [], a)
        rest = c.house(defs, a)
    else:
        first, others = defs[:1], defs[1:]
        s = c.size[first[0]] if first else 3
        x, y = int(round(a[0] - s / 2)), int(round(a[1] - s / 2))
        if first:
            cost = 4 * s + 4
            c.build_room(x, y, s, s, corners=c.affordable(cost))
            c.put(first[0], x, y)
        rest = c.house(others, a)
        c.spend_leftover_walls()
        c.place_near("town_hall", a)
    loose = c.house(c.take("storage", "castle"), a) if not rest else []
    c.spend_leftover_walls()
    _shield(c, a, rest, first=loose)
    c.place_traps(a)


def _gen_farming(c: _Canvas) -> None:
    a = _center(c.rng)
    storages = c.take("storage")
    k = 4 if len(storages) >= 4 else 2 if len(storages) >= 2 else 1 if storages else 0
    if not c.has_walls:
        k = min(k, 1)   # nothing to save by packing them together
    shapes = {4: (6, 6, [(0, 0), (3, 0), (0, 3), (3, 3)]), 2: (6, 3, [(0, 0), (3, 0)]), 1: (3, 3, [(0, 0)])}
    while k and not (c.affordable(2 * sum(shapes[k][:2])) or k == 1):
        k = {4: 2, 2: 1}[k]
    if k:
        w, h, offs = shapes[k]
        full = c.affordable(2 * (w + h) + 4)
        x, y = int(round(a[0] - w / 2)), int(round(a[1] - h / 2))
        if full or c.affordable(2 * (w + h)):
            c.build_room(x, y, w, h, corners=full)
        c.fill_room(x, y, w, h, [(n, dx, dy) for n, (dx, dy) in zip(storages, offs)])
    rest = c.house(_defenses(c), a)
    loose = c.house(storages[k:] + c.take("castle"), a) if not rest else storages[k:]
    c.spend_leftover_walls()
    _shield(c, a, rest, first=loose)
    # Town hall alone, well outside the base, toward whichever side has room.
    pts = c.all_centers()
    radius = max(math.hypot(px - a[0], py - a[1]) for px, py in pts)
    angle = c.rng.uniform(0, 2 * math.pi)
    target = (a[0] + (radius + 9) * math.cos(angle), a[1] + (radius + 9) * math.sin(angle))
    c.place("town_hall", lambda cx, cy: np.hypot(cx - target[0], cy - target[1])
            + 50.0 * (np.hypot(cx - a[0], cy - a[1]) < radius + 5))
    c.place_traps(a)


def _gen_funnel(c: _Canvas) -> None:
    a = _center(c.rng)
    budget = c.walls_left
    if c.has_walls and budget < 50:
        # Small ring: the town hall with an L-shaped lane, one door into the lane.
        n, keep_ring, n_doors = 5, False, 1
    else:
        n, n_doors = 12, 2
        keep_ring = c.has_walls and budget >= 4 * n + 4 - n_doors + 20
    x0, y0 = int(round(a[0] - n / 2)), int(round(a[1] - n / 2))
    ring = c.ring(x0, y0, n, n)

    if n == 5:
        c.put("town_hall", x0, y0)
        door_cols = [4]
    else:
        tx, ty = x0 + 4, y0 + 4
        c.put("town_hall", tx, ty)
        door_cols = [3, 8]
        # Eight slots around the town hall: four corners, four mid-sides.
        # Point defenses take the corners (they watch the doors), splash
        # and air defenses the mid-sides, storages fill what is left.
        corners = [(0, 0), (9, 0), (0, 9), (9, 9)]
        m = [4 + int(c.rng.integers(0, 2)) for _ in range(4)]
        mids = [(m[0], 0), (9, m[1]), (m[2], 9), (0, m[3])]
        c.rng.shuffle(corners)
        c.rng.shuffle(mids)
        slots = {}
        for name in c.take("splash", "air"):
            if c.size[name] == 3 and mids:
                slots[mids.pop()] = name
            elif c.size[name] == 3 and corners:
                slots[corners.pop()] = name
            else:
                c.inv[name] += 1
        point = c.take("point")
        for name in point:
            if c.size[name] == 3 and corners:
                slots[corners.pop()] = name
            elif c.size[name] == 3 and mids:
                slots[mids.pop()] = name
            else:
                c.inv[name] += 1
        for name in c.take("storage", "castle"):
            free = corners or mids
            if c.size[name] == 3 and free and c.th >= 3:
                slots[free.pop()] = name
            else:
                c.inv[name] += 1
        if keep_ring:
            c.put_walls(c.ring(tx, ty, 4, 4))
        for (dx, dy), name in slots.items():
            c.put(name, x0 + dx, y0 + dy)

    # Doors: openings in the ring that line up with a lane inside.
    sides = [((0, -1), lambda k: (x0 + k, y0 - 1)), ((0, 1), lambda k: (x0 + n - 1 - k, y0 + n)),
             ((-1, 0), lambda k: (x0 - 1, y0 + n - 1 - k)), ((1, 0), lambda k: (x0 + n, y0 + k))]
    first = int(c.rng.integers(0, 4))
    chosen = [sides[first]] if n_doors == 1 else [sides[first], sides[first ^ 1]]
    door_tiles = []
    for out_dir, at in chosen:
        # A door must open onto a lane, not onto the back of a building.
        lanes = [k for k in range(n)
                 if c.grid[at(k)[0] - out_dir[0], at(k)[1] - out_dir[1]] != BUILDING]
        best = [k for k in lanes if k in door_cols or n - 1 - k in door_cols] or lanes
        if best:
            door_tiles.append((at(best[int(c.rng.integers(0, len(best)))]), out_dir))
    if c.has_walls:
        c.doors = door_tiles
    skip = {t for t, _ in door_tiles} if c.has_walls else set()
    c.put_walls([t for t in ring if t not in skip])
    c.keep(x0, y0, n, n)
    # Keep the approach to each door open, and flank it with short arms.
    flanks = []
    for (tx_, ty_), (ox, oy) in door_tiles if c.has_walls else []:
        for k in range(0, 4):
            px, py = tx_ + ox * k, ty_ + oy * k
            if 0 <= px < MAP_SIZE and 0 <= py < MAP_SIZE and c.grid[px, py] == FREE:
                c.grid[px, py] = KEEP
        for side in (-1, 1):
            flanks.append([(tx_ + side * abs(oy), ty_ + side * abs(ox)), (ox, oy)])

    rest = c.house(_defenses(c), a)
    loose = c.house(c.take("storage", "castle"), a) if not rest else []
    if c.has_walls and flanks:
        c._grow_arms(flanks, max_len=2)
    c.spend_leftover_walls()
    _shield(c, a, rest, first=loose)
    c.place_traps(a)


def _gen_spread(c: _Canvas) -> None:
    a = _center(c.rng, jitter=1)
    n = MAP_SIZE
    spacing = 7.0   # islands this far apart are well inside each other's range

    # Islands: the splash defense in the middle, then the town hall and the
    # other defenses around it, each far enough from the next for its own ring.
    order = c.take("splash") + ["town_hall"] + c.take("air", "point")
    islands = []
    for name in order:
        pts = [(x + s_ / 2, y + s_ / 2) for _, x, y, s_ in islands]

        def score(cx, cy, pts=pts):
            d = np.hypot(cx - a[0], cy - a[1])
            if not pts:
                return d
            near = np.min([np.hypot(cx - px, cy - py) for px, py in pts], axis=0)
            return np.abs(near - spacing) * 2 + 0.15 * d
        x, y = c.place(name, score, pads=((3, 3), (2, 2), (1, 1), (0, 0)))
        islands.append((name, x, y, c.size[name]))

    # Walls: a ring per island, defenses before the town hall. Rings go up
    # without corners first (still closed, 4 pieces cheaper each); corners
    # come back if walls remain.
    if c.has_walls:
        for name, x, y, s_ in sorted(islands, key=lambda isl: isl[0] == "town_hall"):
            if x < 1 or y < 1 or x + s_ >= n or y + s_ >= n:
                continue
            if c.room_cost(x, y, s_, s_, corners=False) <= c.walls_left and \
                    all(c.grid[t] in (FREE, WALL) for t in c.ring(x, y, s_, s_)):
                c.build_room(x, y, s_, s_, corners=False)
        c.spend_leftover_walls()

    # Huts in the four corners of the map: an attacker has to send something
    # to each of them before the clock runs out.
    huts = c.take("hut")
    corners = [(EDGE, EDGE), (n - EDGE, EDGE), (EDGE, n - EDGE), (n - EDGE, n - EDGE)]
    c.rng.shuffle(corners)
    for name, (kx, ky) in zip(huts, corners):
        c.place(name, lambda cx, cy, kx=kx, ky=ky: np.hypot(cx - kx, cy - ky))
    c.inv["builder_hut"] = max(0, len(huts) - len(corners))

    # Everything else two tiles apart: as wide as a base gets without leaving
    # ground inside it where troops could be dropped.
    # Town hall 13 has too much for that: there the 4x4 buildings go first,
    # before the small ones break the free ground up.
    _shield(c, a, [], pads=((2, 2), (1, 1), (0, 0)), big_first=c.th >= 13)
    c.place_traps(a)


_GENERATORS = {
    "turtle": _gen_turtle,
    "compartment": _gen_compartment,
    "farming": _gen_farming,
    "funnel": _gen_funnel,
    "spread": _gen_spread,
    "corner": _gen_corner,
}


def _mirror(layout: list[Placement], rng: np.random.Generator) -> list[Placement]:
    """Random flip/rotation of the whole map, so no style favors one side."""
    flip_x, flip_y, swap = (bool(rng.integers(0, 2)) for _ in range(3))
    out = []
    for p in layout:
        s = _sim_stats(p.name).size
        x = MAP_SIZE - p.x - s if flip_x else p.x
        y = MAP_SIZE - p.y - s if flip_y else p.y
        if swap:
            x, y = y, x
        out.append(Placement(p.name, int(x), int(y), int(p.level), mode=getattr(p, "mode", None)))
    return out


def _build(th: int, style: str, rng: np.random.Generator, info: dict | None = None) -> list[Placement]:
    c = _Canvas(th, rng)
    _GENERATORS[style](c)
    if info is not None:
        info["trap_tightness"] = getattr(c, "trap_tightness", None)
    return _mirror(c.out, rng)


def make_base(th: int, style: str, rng: np.random.Generator | None = None,
              info: dict | None = None) -> list[Placement]:
    """A base for town hall `th` designed in one of STYLES.

    Uses the buildings the simulator knows, in the real counts for that town
    hall level and at the highest level it allows (limited to the levels the
    simulator has data for), and every wall piece. Deterministic for a given
    `rng` state. `info`, if given, gets "trap_tightness": the exponent the
    base drew from TRAP_TIGHTNESS (None without traps).
    """
    th = _check_th(th)
    if th not in supported_ths():
        raise ValueError(f"the simulator has no town hall level {th} yet "
                         f"(supported: {supported_ths()})")
    if style not in _GENERATORS:
        raise ValueError(f"unknown style {style!r}; choose from {sorted(_GENERATORS)}")
    rng = rng if rng is not None else np.random.default_rng()
    last: list[str] = []
    for _ in range(20):
        try:
            layout = _build(th, style, rng, info)
            if th >= BANNERS_FROM_TH:
                layout = _add_banners(layout, th)
        except RuntimeError as e:
            # From town hall 11 a wide style now and then leaves no room for
            # the last big building: draw again (same generator, so the result
            # still depends on its state alone).
            last = [str(e)]
            continue
        last = validate_layout(layout, th) + [w for w in lint_layout(layout) if "sealed" in w]
        if not last:
            return layout
    raise RuntimeError(f"could not build a valid TH{th} {style} base: {last[:3]}")


def _add_banners(layout: list[Placement], th: int) -> list[Placement]:
    """`layout` with the town hall's hero banners added beside its hero hall:
    each on the free 2x2 spot closest to the hall (touching it if there is
    room; ties: nearer centers, then lower x, then lower y), on no building,
    wall, trap or other banner. Uses no randomness."""
    n = building_caps(th).get("hero_banner", 0)
    hall = next((p for p in layout if p.name == "hero_hall"), None)
    if n <= 0 or hall is None:
        return layout
    taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for p in layout:
        size = _sim_size(p.name) or _REAL_SIZES.get(p.name, 1)
        taken[max(p.x, 0):p.x + size, max(p.y, 0):p.y + size] = True
    hs = _sim_size("hero_hall") or 4
    bs = _sim_size("hero_banner") or 2
    hx, hy = hall.x + hs / 2, hall.y + hs / 2
    spots = []
    for x in range(MAP_SIZE - bs + 1):
        for y in range(MAP_SIZE - bs + 1):
            gap = max(hall.x - (x + bs), x - (hall.x + hs), hall.y - (y + bs), y - (hall.y + hs), 0)
            spots.append((gap, (x + bs / 2 - hx) ** 2 + (y + bs / 2 - hy) ** 2, x, y))
    spots.sort()
    out = list(layout)
    for _, _, x, y in spots:
        if n == 0:
            break
        if taken[x:x + bs, y:y + bs].any():
            continue
        taken[x:x + bs, y:y + bs] = True
        out.append(Placement("hero_banner", x, y, 1))
        n -= 1
    if n:
        raise RuntimeError(f"no room for {n} more hero banner(s)")
    return out


# --------------------------------------------------------------------- files

FIXTURE_THS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
# Styles that need walls say nothing new at TH1 (which has none).
_NEEDS_WALLS = ("compartment", "funnel")
BASES_DIR = Path(__file__).resolve().parents[2] / "bases"


def fixture_plan(ths: Iterable[int] = FIXTURE_THS) -> list[tuple[int, str]]:
    return [(th, style) for th in ths for style in STYLES
            if building_caps(th)["wall"] > 0 or style not in _NEEDS_WALLS]


def fixture_base(th: int, style: str, info: dict | None = None) -> list[Placement]:
    """The base `export` writes to bases/th{th}_{style}.json (`info` as in
    make_base). The files stored now differ from it from town hall 4 on: they
    were kept when the hero hall went back to 4x4 (see bases/README.md)."""
    seed = [th, list(STYLES).index(style)]
    return make_base(th, style, np.random.default_rng(seed), info)


def to_json(layout: Iterable[Placement]) -> str:
    rows = []
    for p in layout:
        row = {"name": p.name, "x": int(p.x), "y": int(p.y), "level": int(p.level)}
        if getattr(p, "facing", None) is not None:
            row["facing"] = int(p.facing)        # air sweeper, firespitter
        if getattr(p, "troops", None):
            row["troops"] = p.troops             # clan castle
        if getattr(p, "mode", None) is not None:
            row["mode"] = p.mode                 # skeleton trap, x-bow, inferno tower, guardian
        rows.append(json.dumps(row))
    return "[\n " + ",\n ".join(rows) + "\n]\n"


def read_layout(path: str | Path) -> list:
    """Raw entries of a layout file (dicts, not Placements, so that a file
    with mistakes can still be validated)."""
    return json.loads(Path(path).read_text())


def export(out_dir: str | Path = BASES_DIR, ths: Iterable[int] = FIXTURE_THS) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, lines = [], []
    for th, style in fixture_plan(ths):
        info: dict = {}
        layout = fixture_base(th, style, info)
        path = out_dir / f"th{th}_{style}.json"
        path.write_text(to_json(layout))
        paths.append(path)
        walls = sum(1 for p in layout if p.name == "wall")
        tight = info.get("trap_tightness")
        lines.append(f"| `{path.name}` | {th} | {style} | {len(layout) - walls} | {walls} | "
                     f"{'-' if tight is None else tight} | {STYLES[style]} |")
    readme = [
        "# Bases",
        "",
        "Hand-style bases to benchmark the solver on, one file per town hall level and",
        "design style. They are generated (deterministically) by `clashrl.layouts`, with",
        "the real building counts for each town hall level and every wall piece used:",
        "",
        "    uv run python -m clashrl.layouts export            # rewrite these files",
        "    uv run python -m clashrl.layouts check bases/*.json",
        "    uv run python -m clashrl.layouts render bases/*.json   # PNGs in renders/",
        "",
        "Format: a JSON list of `{\"name\", \"x\", \"y\", \"level\"}`; `x, y` is the top-left tile",
        "of the footprint on the 44x44 map (see PLAN.md). Load one with",
        "`clashrl.basegen.load_layout`. Two optional keys, which the bases here do not",
        "use: `\"facing\"` on an air sweeper (where it points, 0 to 7 in steps of 45",
        "degrees, 0 = +x, 2 = +y; without it the sweeper points away from the middle of",
        "the base) or a firespitter (0, 2, 4 or 6: it turns in steps of 90 degrees, the",
        "same default) and `\"troops\"` on a clan castle (the defending troops inside, names",
        "or `[name, level]` pairs; none without it). A skeleton trap (town hall 8 on)",
        "has `\"mode\"`: `\"ground\"` or `\"air\"`, the kind of attacker it lets its",
        "skeletons out for; the bases here set every second one to air. An X-Bow (town",
        "hall 9 on) has `\"mode\"`: `\"ground\"` (range 14, ground only) or",
        "`\"ground_and_air\"` (range 11.5); the bases here set every second one to",
        "ground and air. An inferno tower (town hall 10 on) has `\"mode\"`: `\"single\"`",
        "(range 9, one target, the damage climbs the longer it stays on it) or `\"multi\"`",
        "(range 10, several targets at a low steady damage); the bases here set every",
        "second one to multi.",
        "",
        "Town hall 11 adds the eagle artillery (4x4), the crafting station (3x3, a",
        "defense that does not shoot here) and the tornado trap. A layout may also",
        "have hero banners (`\"hero_banner\"`, 2x2, one from town hall 7, two from 9,",
        "three from 11, four from 13): each defending hero stands at one. The town",
        "hall 11 to 14 bases here have all of them, on the free spots closest to the",
        "hero hall; the bases below town hall 11 have none, so their heroes stand at",
        "the hero hall.",
        "",
        "Town hall 12 adds the workshop (4x4, a plain building in battle) and the",
        "Giga Tesla inside the town hall: it wakes when the town hall is hit or half",
        "the base is down, then shoots like a multi-mode inferno tower.",
        "",
        "Town hall 13 adds two scattershots (3x3, a rock that splashes in a cone",
        "behind its target) and a fourth hero banner; the town hall's weapon is now",
        "the Giga Inferno, whose blast also slows the attackers it reaches.",
        "",
        "Town hall 14 adds the pet house (3x3, a plain building in battle) and arms",
        "the builder's huts (level 2 on: a turret that shoots ground and air, and a",
        "builder who walks out to repair damaged buildings nearby); the Giga",
        "Inferno's blast now also leaves a poison cloud.",
        "",
        "Town hall 15 adds the monolith (3x3, one heavy shot that also takes a share",
        "of its target's hit points) and two spell towers (2x2, they never shoot).",
        "A spell tower has `\"mode\"`, the spell it holds: `\"rage\"` (level 1 on),",
        "`\"poison\"` (level 2 on) or `\"invisibility\"` (level 3); the bases here",
        "load the first with invisibility and the second with rage. The Giga Inferno's",
        "blast reaches further.",
        "",
        "Town hall 16 adds two ricochet cannons (3x3, ground only: each ball bounces on",
        "to a second unit near the first) and two multi-archer towers (3x3, three",
        "archers that spread their arrows over up to three units). Each is made by",
        "merging two level 21 cannons or archer towers, so the bases here have 3",
        "cannons and 4 archer towers, the counts with every merge done.",
        "",
        "Town hall 17 adds the multi-gear tower (3x3, ground and air; `\"mode\"`",
        "`\"long_range\"`, the default the bases here use, or `\"fast_attack\"`: shorter",
        "range, bursts of four shots), two firespitters (3x3, bursts of fireballs that",
        "each burn the first two units on their line, only within 150 degrees of where",
        "it faces) and the giga bomb trap (2x2, the attacker can see it). The town hall",
        "shoots from the start (the Inferno Artillery: volleys of four fireballs that",
        "leave fire pools), so there is no eagle artillery; with the last merges there",
        "are no cannons, 2 archer towers, 3 ricochet cannons and 3 multi-archer towers.",
        "",
        "Town hall 18 adds the revenge tower (3x3, ground and air: it does nothing until",
        "5 buildings are down and gets stronger at 25 and 50) and two super wizard",
        "towers (3x3, a bolt that chains to up to 15 more units near its target), each",
        "merged from two level 17 wizard towers, so 2 wizard towers are left. The town",
        "hall has no weapon any more: a guardian stands at it and comes out for",
        "attackers nearby. Its `\"mode\"` names the guardian: `\"longshot\"` (the",
        "default, which the bases here use), `\"smasher\"` or `\"logger\"`.",
        "",
        "Town hall 19 adds two spiky towers (3x3: they never shoot, but answer every hit",
        "a unit lands on them with a share of that unit's hit points), two firecracker",
        "towers (3x3, a scattershot without its blind spot whose cone reaches ground and",
        "air), each merged from a level 21 archer tower and a level 7 scattershot (so no",
        "archer towers or scattershots are left), and the guardian shrine (3x3): the",
        "guardian stands there now, and its `\"mode\"` names it. The town hall holds",
        "defending troops that come out like clan castle troops; its `\"mode\"` names",
        "them: `\"barbarian\"` (the default, which the bases here use), `\"archer\"` or",
        "`\"wizard\"`.",
        "",
        "Traps sit next to buildings, in front of doors and deeper in the base than",
        "not; how deep is the base's trap style, an exponent drawn from 1, 2, 4 or 8",
        "(column Traps: 1 spreads them over the base, 8 keeps them tight in the core).",
        "",
        "| File | TH | Style | Buildings | Walls | Traps | Design idea |",
        "|---|---|---|---|---|---|---|",
        *lines,
        "",
        "Town hall 1 has no walls, so the two styles that are only about walls",
        "(compartment, funnel) start at town hall 2.",
        "",
        "Buildings are at the highest level their town hall allows (capped at the levels",
        "the simulator has data for). Builder huts follow what a village of that level",
        "usually owns (2, 2, 3, 4, then 5), not the cap of 5; the clan castle appears from town",
        "hall 3, where it can be rebuilt.",
        "",
        "How hard they are for the two baseline attackers, next to bases from the random",
        "generator:",
        "",
        "    uv run python -m clashrl.layouts bench                   # default (under-strength) army",
        "    uv run python -m clashrl.layouts bench --full-army",
        "    uv run python -m clashrl.layouts bench --basegen-levels  # same levels as generate_base",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(readme))
    return paths


# ----------------------------------------------------------------------- CLI

def _cmd_check(args) -> int:
    bad = 0
    for path in args.files:
        try:
            layout = read_layout(path)
        except (OSError, ValueError) as e:
            print(f"{path}: cannot read: {e}")
            bad += 1
            continue
        problems = validate_layout(layout, args.th)
        warnings = lint_layout(layout) if not problems else []
        if problems:
            bad += 1
            print(f"{path}: {len(problems)} problem(s)")
            for p in problems:
                print(f"  - {p}")
        else:
            th = infer_th(layout)
            walls = sum(1 for e in layout if e["name"] == "wall")
            print(f"{path}: ok (TH{th}, {len(layout) - walls} buildings, {walls} walls)")
        for w in warnings:
            print(f"  ? {w}")
    return 1 if bad else 0


def _cmd_export(args) -> int:
    paths = export(args.out, args.th or FIXTURE_THS)
    print(f"wrote {len(paths)} bases and README.md to {args.out}")
    return 0


def _cmd_render(args) -> int:
    from .render import Renderer
    from .world import World
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(headless=True)
    for path in args.files:
        layout = [Placement(e["name"], e["x"], e["y"], e.get("level", 1), mode=e.get("mode"))
                  for e in read_layout(path)]
        world = World(layout, {})
        renderer.draw(world, caption=Path(path).stem)
        target = out / (Path(path).stem + ".png")
        renderer.save(str(target))
        print(target)
    renderer.close()
    return 0


def bench(ths: Iterable[int] = FIXTURE_THS, episodes: int = 20, random_bases: int = 5,
          bases_dir: str | Path = BASES_DIR, basegen_levels: bool = False,
          full_army: bool = False) -> list[dict]:
    """Average result of the two baseline attackers on every fixture and on
    bases from the random generator (same town hall level, default army).

    The fixtures use the real maximum building levels for their town hall,
    generate_base uses level = town hall level for everything. With
    `basegen_levels` the fixtures are re-leveled the generate_base way, which
    leaves layout and building counts as the only differences. `full_army`
    attacks with env.FULL_ARMIES instead of the default under-strength army.
    """
    from .basegen import generate_base, load_layout
    from .baselines import FunnelAgent, RandomAgent, run_episode
    from .env import FULL_ARMIES, ClashAttackEnv

    def measure(th: int, layout: list[Placement]) -> dict:
        row = {}
        for label, agent in (("random", RandomAgent(seed=0)), ("funnel", FunnelAgent())):
            env = ClashAttackEnv(th_level=th, fixed_layout=layout,
                                 army=FULL_ARMIES[th] if full_army else None)
            runs = [run_episode(env, agent, seed=s) for s in range(episodes)]
            row[f"{label}_destruction"] = float(np.mean([r["destruction"] for r in runs]))
            row[f"{label}_stars"] = float(np.mean([r["stars"] for r in runs]))
            row[f"{label}_three_star"] = float(np.mean([r["stars"] == 3 for r in runs]))
        return row

    rows = []
    for th in ths:
        gen = [measure(th, generate_base(th, np.random.default_rng(seed))) for seed in range(random_bases)]
        rows.append({"th": th, "base": f"generate_base x{random_bases}",
                     **{k: float(np.mean([g[k] for g in gen])) for k in gen[0]}})
        for fth, style in fixture_plan([th]):
            path = Path(bases_dir) / f"th{fth}_{style}.json"
            layout = load_layout(path)
            if basegen_levels:
                layout = [Placement(p.name, p.x, p.y, min(th, _sim_levels(p.name))) for p in layout]
            rows.append({"th": th, "base": path.name, **measure(th, layout)})
    return rows


def _cmd_bench(args) -> int:
    rows = bench(args.th or FIXTURE_THS, args.episodes, args.random_bases,
                 basegen_levels=args.basegen_levels, full_army=args.full_army)
    print(f"{'TH':>2}  {'base':<24} {'random: destr':>13} {'stars':>6} {'3-star':>7}   "
          f"{'funnel: destr':>13} {'stars':>6} {'3-star':>7}")
    for r in rows:
        print(f"{r['th']:>2}  {r['base']:<24} {r['random_destruction'] * 100:>12.0f}% {r['random_stars']:>6.2f} "
              f"{r['random_three_star'] * 100:>6.0f}%   {r['funnel_destruction'] * 100:>12.0f}% "
              f"{r['funnel_stars']:>6.2f} {r['funnel_three_star'] * 100:>6.0f}%")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m clashrl.layouts", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="regenerate the fixture bases")
    e.add_argument("--out", default=str(BASES_DIR))
    e.add_argument("--th", type=int, nargs="*", help=f"town hall levels (default {list(FIXTURE_THS)})")
    e.set_defaults(fn=_cmd_export)

    k = sub.add_parser("check", help="validate layout files")
    k.add_argument("files", nargs="+")
    k.add_argument("--th", type=int, default=None, help="check against this town hall level")
    k.set_defaults(fn=_cmd_check)

    r = sub.add_parser("render", help="draw layout files to PNG")
    r.add_argument("files", nargs="+")
    r.add_argument("--out", default="renders/bases")
    r.set_defaults(fn=_cmd_render)

    b = sub.add_parser("bench", help="baseline attackers on the fixtures vs. random bases")
    b.add_argument("--th", type=int, nargs="*")
    b.add_argument("--episodes", type=int, default=20)
    b.add_argument("--random-bases", type=int, default=5)
    b.add_argument("--basegen-levels", action="store_true",
                   help="re-level the fixtures like generate_base (level = town hall level)")
    b.add_argument("--full-army", action="store_true",
                   help="attack with the full army instead of the under-strength default")
    b.add_argument("--json", default=None, help="also write the rows to this file")
    b.set_defaults(fn=_cmd_bench)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
