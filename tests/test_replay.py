"""Replay recorder, replay viewer build and base editor build."""

import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from clashrl import layouts, stats, web
from clashrl.baselines import RandomAgent
from clashrl.env import CHALLENGE_ARMIES, ClashAttackEnv
from clashrl.replay import (DATA_PLACEHOLDER, DEATH_BROKE, DEATH_EJECTED, DEATH_EXPLODED, DEATH_JOINED, DEATH_RECALLED,
                            DEATH_SPENT, DEATH_SPLIT, DEATH_TURNED, DEATH_VANISHED, FLAG_ANGRY, FLAG_BURNING, FLAG_HEROIC, FLAG_CLONE, FLAG_EGG, FLAG_ICED, FLAG_FLYING, FLAG_FROZEN, FLAG_HASTED, FLAG_HIDDEN, FLAG_IMMUNE, FLAG_POISONED,
                            FLAG_SHIELDED, FLAG_SLOWED, FLAG_SUMMONED, FLAG_TANTRUM, FLAG_UNDER, FLAG_VENOM, FLAG_WARDED, FLAG_WASHED,
                            SHIELD_BUILDING, SHIELD_UNIT, TRAP_ARMED, TRAP_SPENT, TRAP_TRIGGERED, Recorder,
                            _static, pack_replay, record_episode, unpack_replay, write_viewer)
from clashrl.world import Placement, World

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _script_module(name: str):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _embedded(html: str, const: str):
    """The JSON value a page assigns to `const NAME = ...;` on one line."""
    m = re.search(rf"^const {const} = (.*);$", html, re.M)
    assert m, f"no `const {const} = ...;` line in the page"
    return json.loads(m.group(1))


def _page_scripts(html: str) -> str:
    return "\n".join(re.findall(r"<script>(.*?)</script>", html, re.S))


@pytest.fixture(scope="module")
def replay():
    env = ClashAttackEnv(th_level=1)  # the smallest base: quick to play out
    return record_episode(env, RandomAgent(0), seed=3, label="random · test")


# A small town hall 5 base with one of each trap, laid out so a scripted attack
# sets them all off: ground troops walk west to east over the bomb and the
# spring trap on their way to the cannon, a balloon comes in from the east
# over the air bomb, and lightning hits the cannon (which survives it).
TH5_LAYOUT = [
    Placement("town_hall", 20, 20, 5),
    Placement("cannon", 14, 20, 6),
    Placement("air_defense", 26, 20, 3),
    Placement("bomb", 9, 21, 3),
    Placement("spring_trap", 11, 21, 1),
    Placement("air_bomb", 35, 21, 2),
]
TH5_PLAN = [(0.0, "giant", 4, 21), (0.5, "barbarian", 4, 21), (0.6, "barbarian", 4, 21), (0.7, "barbarian", 4, 22),
            (1.0, "balloon", 38, 21), (3.0, "lightning_spell", 15, 21)]
CANNON, BOMB, SPRING, AIR_BOMB = 1, 0, 1, 2   # building id of the cannon; trap ids


def drive(world: World, plan, seconds: float = 30.0, hp: dict | None = None) -> Recorder:
    """Play a scripted attack on a World, recording every tick. A plan step
    (t, "ability", hero, None) fires that hero's ability; `hp` sets the hit
    points a unit of that name enters with."""
    rec = Recorder(world)
    rec(world)
    todo = list(plan)
    while not world.done and world.time < seconds:
        while todo and todo[0][0] <= world.time + 1e-9:
            _, name, x, y = todo.pop(0)
            if name == "ability":
                assert world.use_ability(x), x
                continue
            assert world.deploy(name, x, y), (name, x, y)
            if hp and name in hp:
                world.troops[-1].hp = hp[name]
        world.step()
        rec(world)
    return rec


@pytest.fixture(scope="module")
def th5_replay():
    army = {"barbarian": 3, "giant": 1, "balloon": 1, "lightning_spell": 1}
    levels = {name: stats.troop_level_at_th(name, 5) for name in army}
    world = World(TH5_LAYOUT, army, levels, seed=0)
    return drive(world, TH5_PLAN).replay("th5 · scripted")


# A town hall 9 attack that uses everything town halls 8 and 9 add: the new
# troops and heroes, all six new spells and both heroes' abilities, against an
# X-Bow set to hit air, a bomb tower, skeleton traps in both modes and a level 3
# hero hall with two defending heroes (whom the poison is dropped on). The
# golem and the lava hound go in alone first so the defenses break them up.
TH9_LAYOUT = [
    Placement("town_hall", 20, 20, 9),
    Placement("x_bow", 14, 20, 3, mode="ground_and_air"),
    Placement("bomb_tower", 26, 20, 2),
    Placement("cannon", 20, 14, 5),
    Placement("archer_tower", 20, 26, 5),
    Placement("hero_hall", 30, 30, 3, troops=["archer_queen", "minion_prince"]),
    Placement("skeleton_trap", 11, 21, 2, mode="air"),
    Placement("skeleton_trap", 10, 24, 2, mode="ground"),
    Placement("air_defense", 8, 30, 6),
    Placement("air_defense", 16, 30, 6),
    Placement("wizard_tower", 7, 16, 6),
    Placement("mortar", 16, 15, 6),
] + [Placement("wall", 12, y, 5) for y in range(16, 30)]
TH9_ARMY = {"pekka": 1, "valkyrie": 1, "golem": 1, "baby_dragon": 1, "witch": 1, "lava_hound": 1, "archer_queen": 1,
            "minion_prince": 1, "poison_spell": 1, "earthquake_spell": 1, "jump_spell": 1, "freeze_spell": 1,
            "haste_spell": 1, "skeleton_spell": 1}
TH9_PLAN = [(0.0, "golem", 4, 21), (0.1, "lava_hound", 4, 30), (14.0, "pekka", 4, 22), (14.1, "valkyrie", 4, 20),
            (14.2, "witch", 3, 21), (14.3, "baby_dragon", 4, 12), (14.4, "archer_queen", 4, 23),
            (14.5, "minion_prince", 4, 19), (15.0, "jump_spell", 12, 21), (15.5, "haste_spell", 8, 21),
            (17.0, "earthquake_spell", 15, 21), (18.0, "freeze_spell", 15, 21), (19.0, "poison_spell", 31, 31),
            (20.0, "skeleton_spell", 16, 21), (22.0, "ability", "archer_queen", None),
            (23.0, "ability", "minion_prince", None)]
TH9_SUMMONS = {("archer", "archer_queen"), ("golemite", "golem"), ("henchman", "minion_prince"),
               ("lava_pup", "lava_hound"), ("skeleton", "witch"), ("spell_skeleton", "skeleton_spell")}


@pytest.fixture(scope="module")
def th9_replay():
    levels = {name: stats.troop_level_at_th(name, 9) for name in TH9_ARMY}
    levels.update(golem=1, lava_hound=1)
    world = World(TH9_LAYOUT, TH9_ARMY, levels, seed=0)
    # The golem comes in worn down, so that it falls (and breaks up) within the attack.
    return drive(world, TH9_PLAN, seconds=60.0, hp={"golem": 400.0}).replay("th9 · scripted")


# A town hall 10 attack with what town hall 10 adds: an inferno tower in each
# mode, B.O.B's hut, miners (who burrow under the wall), bowlers, a clone spell
# on the balloons and a bat spell. Storages far out in three corners keep the
# attack going past the clones' time, so they run out on the field.
TH10_LAYOUT = [
    Placement("town_hall", 20, 20, 10),
    Placement("inferno_tower", 14, 21, 3, mode="single"),
    Placement("inferno_tower", 27, 21, 3, mode="multi"),
    Placement("bob_hut", 20, 16, 1),
    Placement("gold_storage", 20, 26, 11),
    Placement("elixir_storage", 16, 30, 11),
    Placement("cannon", 21, 31, 10),
    Placement("x_bow", 24, 25, 3),
    Placement("bomb", 9, 26, 3),
    Placement("gold_storage", 36, 4, 11),
    Placement("elixir_storage", 4, 4, 11),
    Placement("dark_elixir_storage", 36, 36, 6),
] + [Placement("wall", 11, y, 9) for y in range(16, 32)]
TH10_ARMY = {"golem": 1, "miner": 3, "bowler": 2, "balloon": 4, "clone_spell": 1, "bat_spell": 1}
TH10_PLAN = [(0.0, "golem", 4, 22), (1.0, "clone_spell", 38, 23), (1.0, "balloon", 38, 22), (1.1, "balloon", 38, 23),
             (1.2, "balloon", 38, 24), (1.3, "balloon", 38, 25), (3.0, "miner", 4, 27), (3.1, "miner", 4, 28),
             (3.2, "miner", 4, 29), (6.0, "bowler", 21, 39), (6.2, "bowler", 22, 39), (8.0, "bat_spell", 24, 11)]


@pytest.fixture(scope="module")
def th10_replay():
    levels = {name: stats.troop_level_at_th(name, 10) for name in TH10_ARMY}
    world = World(TH10_LAYOUT, TH10_ARMY, levels, seed=0)
    return drive(world, TH10_PLAN, seconds=60.0).replay("th10 · scripted")


# A town hall 11 attack with what town hall 11 adds: an eagle artillery (it
# wakes once 200 housing space is down), a crafting station, a tornado trap on
# the way in, three hero banners with the King, the Queen and the Warden at
# them and an ice golem in the castle; electro dragons, ice golems, sneaky
# goblins, super wall breakers, the Grand Warden in air mode (with his tome)
# and an invisibility spell. The golems and the dragons come in weak, so they
# fall (and freeze, and let loose their bolts) while the attack is on.
TH11_LAYOUT = [
    Placement("town_hall", 19, 19, 11),
    Placement("eagle_artillery", 27, 19, 1),
    Placement("crafting_station", 15, 15, 1),
    Placement("cannon", 15, 19, 10),
    Placement("archer_tower", 20, 24, 10),
    Placement("x_bow", 15, 23, 3),
    Placement("air_defense", 8, 31, 7),
    Placement("air_defense", 23, 14, 7),
    Placement("hero_hall", 31, 31, 5, troops=["barbarian_king", "archer_queen", "grand_warden"]),
    Placement("hero_banner", 34, 25, 1),
    Placement("hero_banner", 25, 35, 1),
    Placement("hero_banner", 37, 36, 1),
    Placement("clan_castle", 15, 28, 6, troops=["ice_golem"]),
    Placement("tornado_trap", 9, 21, 1),
    Placement("gold_storage", 37, 4, 12),
    Placement("elixir_storage", 4, 4, 12),
    Placement("gold_mine", 30, 12, 12),
    Placement("elixir_collector", 34, 12, 12),
] + [Placement("wall", 12, y, 10) for y in range(16, 33)]
TH11_ARMY = {"ice_golem": 2, "electro_dragon": 2, "super_wall_breaker": 2, "sneaky_goblin": 4, "barbarian": 60,
             "grand_warden": 1, "invisibility_spell": 1}
TH11_PLAN = [(0.0, "ice_golem", 4, 21), (0.2, "ice_golem", 4, 22), (0.5, "super_wall_breaker", 4, 24),
             (0.6, "super_wall_breaker", 4, 25), (1.0, "electro_dragon", 4, 19), (1.1, "electro_dragon", 4, 20),
             (2.0, "sneaky_goblin", 40, 9), (2.1, "sneaky_goblin", 40, 9), (2.2, "sneaky_goblin", 40, 10),
             (2.3, "sneaky_goblin", 40, 10), (3.0, "grand_warden", 4, 20)] + \
            [(4.0 + 0.05 * k, "barbarian", 4, 23) for k in range(60)] + \
            [(9.0, "invisibility_spell", 11, 22), (10.0, "ability", "grand_warden", None)]
TH11_HP = {"ice_golem": 400, "electro_dragon": 200}
# The Warden on foot, and super archers (a second kind of super troop would be a third boost).
TH11_ARCHER_ARMY = {"super_archer": 2, "grand_warden": 1}
TH11_ARCHER_PLAN = [(0.0, "super_archer", 4, 26), (0.1, "super_archer", 4, 27), (0.5, "grand_warden", 4, 24),
                    (3.0, "ability", "grand_warden", None)]


@pytest.fixture(scope="module")
def th11_replay():
    levels = {name: stats.troop_level_at_th(name, 11) for name in TH11_ARMY}
    world = World(TH11_LAYOUT, TH11_ARMY, levels, seed=0, hero_modes={"grand_warden": "air"})
    return drive(world, TH11_PLAN, seconds=60.0, hp=TH11_HP).replay("th11 · scripted")


@pytest.fixture(scope="module")
def th11_archer_replay():
    levels = {name: stats.troop_level_at_th(name, 11) for name in TH11_ARCHER_ARMY}
    world = World(TH11_LAYOUT, TH11_ARCHER_ARMY, levels, seed=0)
    return drive(world, TH11_ARCHER_PLAN, seconds=12.0).replay("th11 · super archers")


# A town hall 12 attack with what town hall 12 adds: the Giga Tesla in the
# town hall (asleep until the town hall is hit), a workshop, the three siege
# machines (the battle blimp, dropped first, carries the clan castle troops; it
# and the wall wrecker break apart at the town hall), yetis and their
# yetimites, headhunters going for the defending heroes, and an overgrowth
# spell over the wizard tower and the mortar.
TH12_LAYOUT = [
    Placement("town_hall", 20, 20, 12),
    Placement("workshop", 26, 14, 3),
    Placement("cannon", 15, 20, 12),
    Placement("archer_tower", 20, 25, 12),
    Placement("inferno_tower", 26, 21, 6, mode="multi"),
    Placement("air_defense", 14, 14, 9),
    Placement("mortar", 8, 30, 10),
    Placement("wizard_tower", 12, 33, 10),
    Placement("hero_hall", 31, 31, 6, troops=["barbarian_king", "archer_queen", "grand_warden"]),
    Placement("hero_banner", 30, 24, 1),
    Placement("hero_banner", 24, 33, 1),
    Placement("hero_banner", 36, 36, 1),
    Placement("gold_storage", 37, 4, 13),
    Placement("elixir_storage", 4, 4, 13),
] + [Placement("wall", 12, y, 12) for y in range(16, 30)]
TH12_ARMY = {"wall_wrecker": 1, "battle_blimp": 1, "stone_slammer": 1, "yeti": 2, "headhunter": 2, "overgrowth_spell": 1}
TH12_CASTLE = ["valkyrie", "valkyrie", "wizard", "wizard"]
TH12_PLAN = [(0.0, "battle_blimp", 21, 40), (0.2, "wall_wrecker", 4, 21), (1.0, "stone_slammer", 40, 21),
             (1.0, "headhunter", 40, 30), (1.1, "headhunter", 40, 31), (2.0, "yeti", 4, 23), (2.1, "yeti", 4, 24),
             (3.0, "overgrowth_spell", 11, 31)]
# Clan castle troops with no siege machine to carry them: dropped from the castle.
TH12_DROP_ARMY = {"yeti": 1}
TH12_DROP_PLAN = [(0.0, "yeti", 4, 23), (0.5, "clan_castle", 4, 25)]


def _th12_levels(army):
    return {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 12)) for n in army}


@pytest.fixture(scope="module")
def th12_replay():
    world = World(TH12_LAYOUT, TH12_ARMY, _th12_levels(TH12_ARMY), seed=0, castle_troops=TH12_CASTLE)
    return drive(world, TH12_PLAN, seconds=40.0).replay("th12 · scripted")


@pytest.fixture(scope="module")
def th12_drop_replay():
    world = World(TH12_LAYOUT, TH12_DROP_ARMY, _th12_levels(TH12_DROP_ARMY), seed=0, castle_troops=TH12_CASTLE)
    return drive(world, TH12_DROP_PLAN, seconds=6.0).replay("th12 · castle dropped")


TH13_LAYOUT = [
    Placement("town_hall", 20, 20, 13),
    Placement("scattershot", 14, 21, 2),
    Placement("scattershot", 26, 26, 1),
    Placement("cannon", 20, 15, 12),
    Placement("air_defense", 26, 15, 9),
    Placement("archer_tower", 15, 26, 12),
    Placement("hero_hall", 31, 31, 7, troops=["barbarian_king", "archer_queen"]),
    Placement("hero_banner", 30, 25, 1), Placement("hero_banner", 25, 33, 1),
    Placement("hero_banner", 36, 36, 1), Placement("hero_banner", 36, 27, 1),
    Placement("workshop", 8, 8, 6),
    Placement("gold_storage", 37, 4, 16), Placement("elixir_storage", 4, 37, 16),
] + [Placement("wall", 12, y, 13) for y in range(16, 30)]
TH13_ARMY = {"log_launcher": 1, "siege_barracks": 1, "dragon_rider": 2, "apprentice_warden": 1, "valkyrie": 4,
             "royal_champion": 1, "recall_spell": 1, "golem": 1}
TH13_CASTLE = ["wizard", "wizard", "valkyrie"]
# The log launcher carries the castle; the recall spell takes back the warden and four valkyries,
# dropped again later; the champion throws her shield; the golem is near the town hall when its
# Giga Inferno blows up (and is slowed by it).
TH13_PLAN = [(0.0, "log_launcher", 4, 22), (0.5, "siege_barracks", 4, 30), (1.0, "dragon_rider", 21, 40),
             (1.1, "dragon_rider", 22, 40), (1.5, "apprentice_warden", 4, 24), (1.6, "valkyrie", 4, 25),
             (1.7, "valkyrie", 4, 25), (1.8, "valkyrie", 4, 26), (1.9, "valkyrie", 4, 26), (2.0, "royal_champion", 40, 30),
             (2.2, "recall_spell", 5, 25.5), (6.0, "valkyrie", 4, 20), (6.0, "golem", 22, 4), (6.1, "valkyrie", 4, 20),
             (8.0, "ability", "royal_champion", None), (20.0, "valkyrie", 21, 4), (20.1, "valkyrie", 22, 4),
             (20.2, "apprentice_warden", 22, 3)]


@pytest.fixture(scope="module")
def th13_replay():
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 13)) for n in TH13_ARMY}
    world = World(TH13_LAYOUT, TH13_ARMY, levels, seed=0, castle_troops=TH13_CASTLE)
    return drive(world, TH13_PLAN, seconds=60.0).replay("th13 · scripted")


# Town hall 14: four heroes (each brings its pet), armed builder's huts (level 4
# and 2) with one unarmed (level 1), a pet house, an electro titan, two druids
# (one dropped alone by the cannon, so both turn into bears before the end), a
# flame flinger, and an ice block over the army as it crosses the wall; the
# town hall falls and its Giga Inferno leaves a poison cloud.
TH14_LAYOUT = [
    Placement("town_hall", 20, 20, 14),
    Placement("builder_hut", 17, 17, 4), Placement("builder_hut", 25, 25, 2), Placement("builder_hut", 30, 10, 1),
    Placement("pet_house", 26, 14, 4),
    Placement("cannon", 15, 20, 12), Placement("archer_tower", 20, 25, 12), Placement("air_defense", 14, 14, 9),
    Placement("mortar", 26, 20, 10),
    Placement("gold_storage", 37, 4, 16), Placement("elixir_storage", 4, 37, 16),
    Placement("gold_mine", 40, 40, 15), Placement("elixir_collector", 2, 2, 15), Placement("gold_mine", 40, 2, 15),
    Placement("dark_elixir_storage", 34, 34, 10), Placement("elixir_collector", 30, 36, 15),
] + [Placement("wall", 12, y, 14) for y in range(16, 30)]
TH14_ARMY = {"barbarian_king": 1, "archer_queen": 1, "grand_warden": 1, "royal_champion": 1, "electro_titan": 1,
             "druid": 2, "flame_flinger": 1, "ice_block_spell": 1, "valkyrie": 4}
TH14_PLAN = [(0.0, "druid", 10, 22), (0.0, "flame_flinger", 4, 22), (0.5, "electro_titan", 4, 21), (0.6, "druid", 4, 23),
             (1.0, "barbarian_king", 4, 20), (1.1, "archer_queen", 4, 25), (1.2, "grand_warden", 4, 19),
             (1.3, "royal_champion", 40, 22), (1.5, "valkyrie", 4, 26), (1.6, "valkyrie", 4, 26),
             (9.0, "ice_block_spell", 13, 21)]
TH14_KEYS = ("bu", "rp", "ff", "pc", "ea", "hc")


@pytest.fixture(scope="module")
def th14_replay():
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 14)) for n in TH14_ARMY}
    world = World(TH14_LAYOUT, TH14_ARMY, levels, seed=0)
    return drive(world, TH14_PLAN, seconds=90.0).replay("th14 · scripted")


# Town hall 15: a monolith, three spell towers (rage at level 1, poison at
# level 2, invisibility at level 3), a castle with defending troops for the
# poison lizard, a wall the root rider rides through. The attacker brings the
# four heroes with the four new pets (the king's phoenix, the queen's poison
# lizard, the warden's diggy, the Duke's frosty), a root rider, a furnace, a
# battle drill and a druid. The queen comes in alone with a few hit points and
# falls: a revive spell brings her back where she fell. The king falls and his
# phoenix brings him back for a while. The Duke breathes fire at once, and is
# brought down later (his fire heart goes off). An angry spell lands on the
# archers.
TH15_LAYOUT = [
    Placement("town_hall", 20, 20, 15),
    Placement("monolith", 14, 19, 2),
    Placement("spell_tower", 26, 20, 1, mode="rage"),
    Placement("spell_tower", 20, 15, 2, mode="poison"),
    Placement("spell_tower", 20, 25, 3, mode="invisibility"),
    Placement("cannon", 15, 25, 12), Placement("archer_tower", 25, 25, 12), Placement("air_defense", 15, 14, 9),
    Placement("mortar", 26, 15, 10), Placement("clan_castle", 30, 20, 10, troops=["wizard", "wizard", "valkyrie"]),
    Placement("gold_storage", 37, 4, 16), Placement("elixir_storage", 4, 37, 16),
    Placement("gold_mine", 40, 40, 15), Placement("elixir_collector", 2, 2, 15), Placement("gold_mine", 40, 2, 15),
    Placement("dark_elixir_storage", 34, 34, 10), Placement("elixir_collector", 30, 36, 15),
] + [Placement("wall", 12, y, 15) for y in range(8, 36)]
TH15_ARMY = {"barbarian_king": 1, "archer_queen": 1, "grand_warden": 1, "dragon_duke": 1, "root_rider": 1, "furnace": 1,
             "battle_drill": 1, "druid": 1, "archer": 8, "revive_spell": 1, "angry_spell": 1}
TH15_PETS = {"barbarian_king": "phoenix", "archer_queen": "poison_lizard", "grand_warden": "diggy", "dragon_duke": "frosty"}
TH15_PLAN = [(0.0, "root_rider", 4, 28), (0.0, "furnace", 7, 24),
             (0.5, "barbarian_king", 4, 22), (0.6, "archer_queen", 24, 4), (0.7, "grand_warden", 4, 19),
             (0.8, "dragon_duke", 22, 4), (1.0, "druid", 4, 23)] + [(1.2 + 0.05 * i, "archer", 5, 28) for i in range(8)] + \
            [(6.0, "battle_drill", 4, 16)]
TH15_KEYS = ("tc", "cl", "su", "fb", "fi")


@pytest.fixture(scope="module")
def th15_replay():
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 15)) for n in TH15_ARMY}
    world = World(TH15_LAYOUT, TH15_ARMY, levels, seed=0, castle_troops=["valkyrie"], pets=TH15_PETS)
    rec = Recorder(world)
    rec(world)
    todo, done = list(TH15_PLAN), set()
    hp = {"barbarian_king": 300, "archer_queen": 40, "dragon_duke": 150}
    while not world.done and world.time < 60.0:
        while todo and todo[0][0] <= world.time + 1e-9:
            _, name, x, y = todo.pop(0)
            assert world.deploy(name, x, y), name
            if name in hp:
                world._heroes[name].hp = hp[name]
        if "blower" not in done and world.time >= 2.0:
            assert world.use_ability("dragon_duke")
            done.add("blower")
        queen = world._heroes.get("archer_queen")
        if "revive" not in done and queen is not None and queen.hp <= 0 and world.time > 8.0:
            assert world.deploy("revive_spell", queen.x, queen.y)
            done.add("revive")
        archers = [t for t in world.troops if t.stats.name == "archer" and t.hp > 0]
        if "angry" not in done and world.time >= 7.0 and archers:
            assert world.deploy("angry_spell", archers[0].x, archers[0].y)
            done.add("angry")
        duke = world._heroes.get("dragon_duke")
        if duke is not None and abs(world.time - 12.0) < 1e-6:
            duke.hp = 30                      # brought down: his fire heart goes off
        world.step()
        rec(world)
    assert done == {"blower", "revive", "angry"}
    return rec.replay("th15 · scripted")


# Town hall 16: a ricochet cannon and a multi-archer tower by the town hall
# (its level 16 Giga Inferno), with the usual defenses, a castle and
# collectors round the edge for a ruin witch to clear. The attacker sends
# giants and P.E.K.K.As in (the cannon's balls bounce between them), a troop
# launcher that carries the castle troops in its barrels, the king with a
# spirit fox and the queen with an angry jelly, two throwers and a ruin
# witch; a totem lands among the air defense and the mortar.
TH16_LAYOUT = [
    Placement("town_hall", 20, 20, 16),
    Placement("ricochet_cannon", 13, 20, 2),
    Placement("multi_archer_tower", 26, 20, 2),
    Placement("cannon", 15, 25, 12), Placement("archer_tower", 25, 25, 12), Placement("air_defense", 15, 14, 9),
    Placement("mortar", 26, 15, 10), Placement("clan_castle", 30, 20, 10, troops=["wizard", "valkyrie"]),
    Placement("gold_storage", 37, 4, 16), Placement("elixir_storage", 4, 37, 16),
    Placement("gold_mine", 8, 30, 15), Placement("elixir_collector", 8, 12, 15), Placement("gold_mine", 40, 2, 15),
    Placement("dark_elixir_storage", 34, 34, 10), Placement("elixir_collector", 30, 36, 15),
] + [Placement("wall", 11, y, 15) for y in range(16, 30)]
TH16_ARMY = {"barbarian_king": 1, "archer_queen": 1, "thrower": 2, "ruin_witch": 1, "troop_launcher": 1, "giant": 4,
             "pekka": 2, "totem_spell": 1}
TH16_PETS = {"barbarian_king": "spirit_fox", "archer_queen": "angry_jelly"}
TH16_PLAN = [(0.0, "giant", 4, 21), (0.1, "giant", 4, 22), (0.2, "giant", 4, 20), (0.3, "giant", 4, 23),
             (0.5, "pekka", 4, 20), (0.6, "pekka", 4, 21), (1.0, "troop_launcher", 3, 3),
             (1.5, "barbarian_king", 4, 26), (1.6, "archer_queen", 24, 4), (2.0, "thrower", 4, 15),
             (2.1, "thrower", 4, 14), (3.0, "ruin_witch", 4, 30), (4.0, "totem_spell", 21, 13)]
TH16_KEYS = ("rc", "ma", "ru", "rx", "br", "fx")


@pytest.fixture(scope="module")
def th16_replay():
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 16)) for n in TH16_ARMY}
    world = World(TH16_LAYOUT, TH16_ARMY, levels, seed=0, castle_troops=["pekka", "archer"], pets=TH16_PETS,
                  attacker_th=16)
    return drive(world, TH16_PLAN, seconds=90.0).replay("th16 · scripted")


# Town hall 17: the level 17 town hall (its inferno artillery), a multi-gear
# tower in each mode, a firespitter turned to face the attack (west), a giga
# bomb on the way in and a wall in front. Giants and a meteor golem walk into
# the giga bomb; the king comes with Sneezy; a sky wagon carries the castle
# troops in its barrels; wizards follow, balloons come from the east, and a
# heroic spell lands on the giants by the wall (they walk over it).
TH17_LAYOUT = [
    Placement("town_hall", 20, 20, 17),
    Placement("multi_gear_tower", 14, 14, 2, mode="fast_attack"),
    Placement("multi_gear_tower", 26, 26, 2),
    Placement("firespitter", 14, 25, 2, facing=4),
    Placement("cannon", 15, 20, 12), Placement("air_defense", 26, 15, 9), Placement("archer_tower", 25, 21, 12),
    Placement("clan_castle", 30, 20, 10, troops=["wizard"]),
    Placement("gold_storage", 37, 4, 16), Placement("elixir_storage", 4, 37, 16),
    Placement("gold_mine", 8, 30, 15), Placement("elixir_collector", 8, 12, 15),
    Placement("giga_bomb", 6, 17, 2),
] + [Placement("wall", 12, y, 15) for y in range(12, 31)]
TH17_ARMY = {"barbarian_king": 1, "meteor_golem": 1, "sky_wagon": 1, "giant": 4, "wizard": 4, "heroic_spell": 1,
             "balloon": 2}
TH17_PETS = {"barbarian_king": "sneezy"}
TH17_PLAN = [(0.0, "giant", 4, 21), (0.1, "giant", 4, 22), (0.2, "giant", 4, 20), (0.3, "giant", 4, 23),
             (0.5, "meteor_golem", 4, 19), (1.0, "sky_wagon", 3, 3), (1.5, "barbarian_king", 4, 26),
             (2.0, "wizard", 4, 20), (2.1, "wizard", 4, 21), (2.2, "wizard", 4, 22), (2.3, "wizard", 4, 23),
             (3.0, "balloon", 40, 20), (3.1, "balloon", 40, 21)]
TH17_KEYS = ("av", "fp", "kb", "mh", "ms", "mj", "mw")


@pytest.fixture(scope="module")
def th17_replay():
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, 17)) for n in TH17_ARMY}
    world = World(TH17_LAYOUT, TH17_ARMY, levels, seed=0, castle_troops=["pekka", "archer"], pets=TH17_PETS,
                  attacker_th=17)
    rec = Recorder(world)
    rec(world)
    todo, heroic = list(TH17_PLAN), False
    while not world.done and world.time < 90.0:
        while todo and todo[0][0] <= world.time + 1e-9:
            _, name, x, y = todo.pop(0)
            assert world.deploy(name, x, y), name
        giants = [t for t in world.troops if t.stats.name == "giant" and t.hp > 0]
        if not heroic and world.time >= 8.0 and giants:
            assert world.deploy("heroic_spell", giants[0].x, giants[0].y)
            heroic = True
        world.step()
        rec(world)
    assert heroic
    return rec.replay("th17 · scripted")


# Town hall 18: the logger at the town hall, a revenge tower and a super wizard
# tower among plenty of huts to knock down; the king brings a greedy raven.
TH18_LAYOUT = [
    Placement("town_hall", 20, 20, 18, mode="logger"),
    Placement("revenge_tower", 14, 20, 1), Placement("super_wizard_tower", 26, 20, 1),
    Placement("cannon", 20, 14, 12), Placement("archer_tower", 20, 26, 12),
    Placement("gold_mine", 8, 8, 15), Placement("elixir_collector", 8, 32, 15), Placement("gold_mine", 32, 8, 15),
] + [Placement("builder_hut", x, y, 1) for x in (4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37) for y in (2, 39)]
TH18_ARMY = {"barbarian_king": 1, "giant": 6, "wizard": 10, "archer": 20, "balloon": 4}
TH18_PETS = {"barbarian_king": "greedy_raven"}
TH18_PLAN = sorted([(0.1 * i, "archer", 4 + 3 * i, 0) for i in range(10)] + [(0.1 * i, "archer", 4 + 3 * i, 42) for i in range(10)]
                   + [(6.0 + 0.1 * i, "giant", 3, 19 + i) for i in range(6)] + [(7.0 + 0.1 * i, "wizard", 3, 17 + i) for i in range(10)]
                   + [(8.0, "barbarian_king", 3, 8)] + [(9.0 + 0.1 * i, "balloon", 40, 20 + i) for i in range(4)])
TH18_KEYS = ("rg", "zp", "gl")
# Town hall 19: the town hall holds archers, the smasher stands on the guardian
# shrine, a spiky tower and a firecracker tower.
TH19_LAYOUT = [
    Placement("town_hall", 20, 20, 19, mode="archer"),
    Placement("guardian_shrine", 30, 30, 1, mode="smasher"),
    Placement("spiky_tower", 14, 20, 1), Placement("firecracker_tower", 26, 20, 1),
    Placement("cannon", 20, 14, 12), Placement("air_defense", 20, 26, 9),
    Placement("gold_mine", 8, 8, 15), Placement("elixir_collector", 8, 32, 15), Placement("gold_mine", 36, 36, 15),
    Placement("builder_hut", 40, 2, 1), Placement("builder_hut", 2, 40, 1),
]
TH19_ARMY = {"giant": 8, "wizard": 12, "balloon": 6, "pekka": 8, "barbarian_king": 1}
TH19_PLAN = sorted([(0.1 * i, "giant", 4, 18 + i) for i in range(8)] + [(1.0 + 0.1 * i, "wizard", 4, 16 + i) for i in range(12)]
                   + [(2.0 + 0.1 * i, "balloon", 4, 20 + i) for i in range(6)] + [(16.0 + 0.1 * i, "pekka", 40, 40 - i) for i in range(8)]
                   + [(21.0, "barbarian_king", 41, 33)])
TH19_KEYS = ("sk",)


def _scripted(layout, army, plan, th, pets=None, until=120.0):
    levels = {n: 1 if stats.is_spell(n) else max(1, stats.troop_level_at_th(n, th)) for n in army}
    world = World(layout, army, levels, seed=0, pets=pets or {}, attacker_th=th)
    rec = Recorder(world)
    rec(world)
    todo = list(plan)
    while not world.done and world.time < until:
        while todo and todo[0][0] <= world.time + 1e-9:
            _, name, x, y = todo.pop(0)
            assert world.deploy(name, x, y), name
        world.step()
        rec(world)
    return rec.replay(f"th{th} · scripted"), world


@pytest.fixture(scope="module")
def th18_run():
    return _scripted(TH18_LAYOUT, TH18_ARMY, TH18_PLAN, 18, TH18_PETS)


@pytest.fixture(scope="module")
def th18_replay(th18_run):
    return th18_run[0]


@pytest.fixture(scope="module")
def th19_run():
    return _scripted(TH19_LAYOUT, TH19_ARMY, TH19_PLAN, 19)


@pytest.fixture(scope="module")
def th19_replay(th19_run):
    return th19_run[0]


# ---------------------------------------------------------------- recorder

def test_replay_is_plain_json_with_the_expected_keys(replay):
    again = json.loads(json.dumps(replay))
    assert again == replay
    assert set(replay) >= {"label", "seed", "static", "frames", "deploys", "result"}
    assert set(replay["static"]) >= {"map_size", "tick", "troop_types", "buildings", "army"}
    assert set(replay["result"]) == {"destruction", "stars", "th_destroyed", "time"}
    for b in replay["static"]["buildings"]:
        assert set(b) >= {"id", "name", "category", "x", "y", "size", "level", "range", "min_range"}
    for f in replay["frames"]:
        assert set(f) >= {"t", "b", "tr", "sh", "fd", "ft", "d", "s"}
        assert set(f) <= {"t", "b", "tr", "sh", "fd", "ft", "d", "s", "tp", "dd", "bs", "pj"}
        assert all(f[k] for k in ("tp", "dd", "bs", "pj") if k in f)   # optional records are never empty
    for d in replay["deploys"]:
        assert set(d) >= {"frame", "t", "troop", "x", "y"}


def test_replay_frames_describe_the_attack(replay):
    frames, static = replay["frames"], replay["static"]
    n_buildings = len(static["buildings"])
    assert [b["id"] for b in static["buildings"]] == list(range(n_buildings))
    # Frame 0 is the untouched base: every building at full health, no troops.
    assert sorted(frames[0]["b"]) == [[i, 1.0] for i in range(n_buildings)]
    assert frames[0]["tr"] == [] and frames[0]["t"] == 0
    assert len(frames) > 10 and len(replay["deploys"]) > 0
    assert [f["t"] for f in frames] == sorted(f["t"] for f in frames)

    n_types = len(static["troop_types"])
    seen = set()
    for f in frames:
        for row in f["tr"]:
            tid, kind, x, y, hp, target, wall, flags = row
            assert flags == 0   # nothing flies at town hall 1
            assert 0 <= kind < n_types and 0 <= hp <= 1
            assert -1 <= target < n_buildings and -1 <= wall < n_buildings
            seen.add(tid)
        for bid, hp in f["b"]:
            assert 0 <= bid < n_buildings and 0 <= hp <= 1
    assert seen == {d["id"] for d in replay["deploys"]} == set(range(len(replay["deploys"])))
    assert {d["troop"] for d in replay["deploys"]} <= set(static["troop_types"])
    assert sum(static["army"].values()) >= len(replay["deploys"])

    last, result = frames[-1], replay["result"]
    assert last["d"] == pytest.approx(result["destruction"], abs=1e-3)
    assert last["s"] == result["stars"]


def test_recorder_copes_with_unknown_units_and_missing_optional_fields():
    """New sim features must not break recording: anything optional has a default."""
    defense = SimpleNamespace(name="tesla", category="defense", size=2, hp=100.0, is_defense=True, attack_speed=1.0)
    troop_stats = SimpleNamespace(name="dragon", hp=10.0, flying=True)  # no range, attack_speed, suicide...
    troop = SimpleNamespace(id=0, x=1.0, y=2.0, hp=5.0, stats=troop_stats, target=None, cooldown=0.0,
                            blocking_wall=None, alive=True)
    building = SimpleNamespace(id=0, x=3, y=4, hp=40.0, stats=defense, target=troop, cooldown=1.0, alive=True)
    troop.target = building
    world = SimpleNamespace(buildings=[building], troops=[troop], time=0.1, destruction=0.0, stars=0)

    rec = Recorder(world, ["barbarian"])
    rec(world)
    frame = rec.frames[0]
    assert rec.troop_types == ["barbarian", "dragon"]
    assert frame["tr"] == [[0, 1, 1.0, 2.0, 0.5, 0, -1, FLAG_FLYING]]
    assert frame["b"] == [[0, 0.4]]
    assert frame["sh"] == [[0, 0]] and frame["fd"] == [[0, 0, 1.0, 2.0]]
    assert rec.deploys[0]["troop"] == "dragon" and rec.deploys[0]["t"] == 0.1
    assert rec.troop_info["dragon"]["flying"] is True

    static = _static(world, rec.troop_types, rec.troop_info)
    assert static["army"] == {"dragon": 1}
    assert static["buildings"][0]["name"] == "tesla" and static["buildings"][0]["range"] == 0.0
    # A world with no traps, spells or projectiles records none, and says so.
    assert static["traps"] == [] and static["spell_info"] == {} and "projectiles" not in rec.replay("x")["static"]
    assert set(frame) == {"t", "b", "tr", "sh", "fd", "ft", "d", "s"} and rec.spells == []
    json.dumps([static, rec.frames, rec.deploys])


def test_recorder_works_on_a_world_driven_by_hand(tmp_path):
    world = World([Placement("town_hall", 20, 20), Placement("builder_hut", 30, 30)], {"barbarian": 3}, seed=0)
    rec = Recorder(world)
    rec(world)
    for i in range(3):
        assert world.deploy("barbarian", 16, 21 + i)
    while not world.done:
        world.step()
        rec(world)
    replay = rec.replay("by hand")
    assert replay["label"] == "by hand" and len(replay["deploys"]) == 3
    assert replay["frames"][-1]["s"] == replay["result"]["stars"] == world.stars
    assert replay["result"]["destruction"] == world.destruction
    assert "by hand" in write_viewer([replay], tmp_path / "r.html").read_text()


def test_th5_attack_records_traps_spells_and_flying(th5_replay):
    r = th5_replay
    assert json.loads(json.dumps(r)) == r   # plain JSON, no numpy scalars
    static, frames = r["static"], r["frames"]

    # Traps: listed up front, then only their changes.
    assert [(t["id"], t["name"], t["x"], t["y"], t["level"]) for t in static["traps"]] == [
        (BOMB, "bomb", 9, 21, 3), (SPRING, "spring_trap", 11, 21, 1), (AIR_BOMB, "air_bomb", 35, 21, 2)]
    for t in static["traps"]:
        assert set(t) >= {"trigger_radius", "splash", "delay", "speed", "air", "ground"} and t["trigger_radius"] > 0
    assert [t["air"] for t in static["traps"]] == [False, False, True]
    assert "tp" not in frames[0]   # all armed at the start: nothing to say
    history = {i: [] for i in range(3)}
    for k, f in enumerate(frames):
        for trap, state, px, py, at, troop in f.get("tp", []):
            history[trap].append((k, state, px, py, at, troop))
    for trap, rows in history.items():
        states = [row[1] for row in rows]
        assert states[0] == TRAP_TRIGGERED and states[-1] == TRAP_SPENT, (trap, states)
        assert TRAP_ARMED not in states
        k, _, _, _, at, troop = rows[0]
        # The trigger time is the sim's, and the frame it shows up in is the next tick.
        assert at == pytest.approx(frames[k]["t"] - static["tick"], abs=0.051) and troop >= 0
    # Ground traps stay put; the air bomb leaves its tile and chases the balloon.
    assert {(px, py) for _, _, px, py, _, _ in history[BOMB]} == {(9.5, 21.5)}
    flight = [(px, py) for _, state, px, py, _, _ in history[AIR_BOMB]]
    assert len(set(flight)) > 3 and flight[-1] != (35.5, 21.5)
    balloon = next(d["id"] for d in r["deploys"] if d["troop"] == "balloon")
    assert {row[5] for row in history[AIR_BOMB]} == {balloon}

    # The spell: in its own list and in the deploy list, in drop order.
    assert len(r["spells"]) == 1
    spell = r["spells"][0]
    assert spell["name"] == "lightning_spell" and (spell["x"], spell["y"]) == (15.5, 21.5)
    assert spell["t"] == 3.0 and spell["radius"] == stats.spell("lightning_spell").radius and spell["level"] >= 1
    assert spell["stunned"] == [CANNON] and spell["stun"] > 0   # hit, not destroyed: stunned
    cast = [d for d in r["deploys"] if d.get("spell")]
    assert cast == [{"frame": spell["frame"], "t": 3.0, "troop": "lightning_spell", "x": 15.5, "y": 21.5,
                     "spell": True, "level": spell["level"], "radius": spell["radius"]}]
    assert r["deploys"][-1] is cast[0] and [d["frame"] for d in r["deploys"]] == sorted(d["frame"] for d in r["deploys"])
    # The strike shows in the same frame: the cannon loses health there.
    assert any(bid == CANNON and hp < 1 for bid, hp in frames[spell["frame"]]["b"])
    assert static["spell_info"]["lightning_spell"]["radius"] == spell["radius"]
    assert static["army"]["lightning_spell"] == 1 and "lightning_spell" not in static["troop_types"]

    # Troops: ids still count the troops only; the balloon's rows carry the flying flag.
    troops = [d for d in r["deploys"] if not d.get("spell")]
    assert [d["id"] for d in troops] == list(range(5))
    kinds = {d["id"]: d["troop"] for d in troops}
    seen_flags = {}
    for f in frames:
        for row in f["tr"]:
            assert len(row) == 8
            seen_flags.setdefault(kinds[row[0]], set()).add(row[7])
    assert seen_flags["balloon"] == {FLAG_FLYING} and seen_flags["giant"] == {0} and seen_flags["barbarian"] == {0}
    assert static["troop_info"]["balloon"]["flying"] is True and static["troop_info"]["balloon"]["death_radius"] > 0
    assert static["troop_info"]["giant"]["death_radius"] == 0

    # Deaths, each exactly once; the spring trap's victim is marked as thrown out.
    deaths = [(k, *d) for k, f in enumerate(frames) for d in f.get("dd", [])]
    assert len({d[1] for d in deaths}) == len(deaths) >= 2
    thrown = [d for d in deaths if d[4] & DEATH_EJECTED]
    assert len(thrown) == 1
    k, tid, x, y, _ = thrown[0]
    assert history[SPRING][-1][0] == k and history[SPRING][-1][5] == tid   # the frame the spring went off, same troop
    assert abs(x - 11.5) <= 1 and abs(y - 21.5) <= 1
    assert all(tid not in {row[0] for row in f["tr"]} for f in frames[k:])
    assert balloon in {d[1] for d in deaths}


def test_th9_attack_records_the_new_units_spells_and_effects(th9_replay):
    r = th9_replay
    assert json.loads(json.dumps(r)) == r
    assert unpack_replay(json.loads(json.dumps(pack_replay(r)))) == r     # packed for the page, and back
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    assert r["result"]["stars"] >= 1

    # Only what was brought is a deploy, in plan order; everything else came out of something.
    assert [d["troop"] for d in r["deploys"]] == [step[1] for step in TH9_PLAN if step[1] != "ability"]
    assert {(m["troop"], m["by"]) for m in r["summons"]} == TH9_SUMMONS
    first_seen = {}
    for k, f in enumerate(frames):
        for row in f["tr"]:
            first_seen.setdefault(row[0], k)
    for m in r["summons"]:
        assert m["troop"] in types and m["n"] >= 1
        ids = range(m["id"], m["id"] + m["n"])
        assert all(first_seen[i] == m["frame"] for i in ids), m
        if m["from"] >= 0:      # who brought them is on the field by then, and is what "by" names
            assert first_seen[m["from"]] <= m["frame"] and types[r["frames"][first_seen[m["from"]]]["tr"][[row[0] for row in r["frames"][first_seen[m["from"]]]["tr"]].index(m["from"])][1]] == m["by"]
        else:
            assert m["by"] == "skeleton_spell"
    summoned = {m["id"] + k for m in r["summons"] for k in range(m["n"])}
    for f in frames:
        for row in f["tr"]:
            assert bool(row[7] & FLAG_SUMMONED) == (row[0] in summoned)
    assert [(a["hero"]) for a in r["abilities"]] == ["archer_queen", "minion_prince"]

    # Unit states, as flags on the rows.
    seen = {}
    for f in frames:
        for row in f["tr"]:
            seen[types[row[1]]] = seen.get(types[row[1]], 0) | row[7]
        for row in f.get("df", []):
            seen["base " + types[row[1]]] = seen.get("base " + types[row[1]], 0) | row[6]
    assert seen["baby_dragon"] & FLAG_TANTRUM and seen["baby_dragon"] & FLAG_FLYING
    assert seen["pekka"] & FLAG_HASTED and seen["archer"] & FLAG_HIDDEN      # the queen's archers come in unseen
    assert seen["base archer_queen"] & FLAG_POISONED and seen["base minion_prince"] & FLAG_POISONED
    # The freeze spell lands where no defending unit stands: none is frozen (nor unseen on the first frame,
    # where "until tick n" states were once read against tick -1; the town hall 11 test has a frozen one).
    assert not any(v & FLAG_FROZEN for k, v in seen.items() if k.startswith("base "))
    assert not any(row[6] & (FLAG_FROZEN | FLAG_HIDDEN) for row in frames[0].get("df", []))
    assert not any(v & FLAG_TANTRUM for k, v in seen.items() if k != "baby_dragon")
    assert "base trap_skeleton" in seen

    # Spells: every one lasting, the jump spell with the walls it opened.
    spells = {s["name"]: s for s in r["spells"]}
    assert set(spells) == {n for n in TH9_ARMY if n.endswith("_spell")}
    assert all(s["duration"] > 0 for s in spells.values())
    jump = spells["jump_spell"]
    walls = {b["id"]: b for b in static["buildings"] if b["category"] == "wall"}
    assert jump["walls"] and set(jump["walls"]) <= set(walls)
    for wid in jump["walls"]:
        w = walls[wid]
        assert (w["x"] + 0.5 - jump["x"]) ** 2 + (w["y"] + 0.5 - jump["y"]) ** 2 <= (jump["radius"] + 1) ** 2

    # The dark orb in flight, chilled buildings, X-Bow and bomb tower shots.
    orbs = [row for f in frames for row in f.get("ob", [])]
    assert orbs and all(len(row) == 4 for row in orbs)
    assert any(f.get("bc") for f in frames)
    assert {"x_bow", "bomb_tower"} <= {p[5] for f in frames for p in f.get("pj", [])}

    # What the static part says about the new buildings and traps.
    by_name = {}
    for b in static["buildings"]:
        by_name.setdefault(b["name"], b)
    assert by_name["x_bow"]["mode"] == "ground_and_air" and by_name["x_bow"]["air"] is True
    assert by_name["bomb_tower"]["death_radius"] > 0 and by_name["bomb_tower"]["death_delay"] > 0
    assert by_name["hero_hall"]["slots"] == 2
    assert "mode" not in by_name["cannon"] and "slots" not in by_name["cannon"]
    assert [(t["name"], t["mode"], t["spawned"] > 0) for t in static["traps"]] == [
        ("skeleton_trap", "air", True), ("skeleton_trap", "ground", True)]
    info = static["troop_info"]
    assert info["golem"]["splits_into"] == "golemite" and info["lava_hound"]["splits_into"] == "lava_pup"
    assert info["witch"]["summons"] == "skeleton" and info["baby_dragon"]["tantrum"] > 0


def test_th10_attack_records_infernos_miners_bowlers_clones_and_bats(th10_replay):
    r = th10_replay
    assert json.loads(json.dumps(r)) == r
    assert unpack_replay(json.loads(json.dumps(pack_replay(r)))) == r     # packed for the page, and back
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    buildings = static["buildings"]
    kind = {}
    for f in frames:
        for row in f["tr"]:
            kind[row[0]] = types[row[1]]

    # Only what was brought is a deploy; clones and bats are summons, by their spell.
    assert sorted(d["troop"] for d in r["deploys"]) == sorted(step[1] for step in TH10_PLAN)
    by = {(m["troop"], m["by"]) for m in r["summons"]}
    assert ("bat", "bat_spell") in by and ("balloon", "clone_spell") in by
    assert {b for t, b in by} <= {"bat_spell", "clone_spell", "golem"}
    summoned = {m["id"] + k for m in r["summons"] for k in range(m["n"])}
    clones = {m["id"] + k for m in r["summons"] if m["by"] == "clone_spell" for k in range(m["n"])}
    assert len(clones) >= 4
    for f in frames:
        for row in f["tr"]:
            assert bool(row[7] & FLAG_SUMMONED) == (row[0] in summoned)
            assert bool(row[7] & FLAG_CLONE) == (row[0] in clones)
            if row[7] & FLAG_UNDER:     # under the ground: a miner, and not drawn as merely invisible
                assert kind[row[0]] == "miner" and not row[7] & FLAG_HIDDEN
    under = [row[7] & FLAG_UNDER for f in frames for row in f["tr"] if kind[row[0]] == "miner"]
    assert any(under) and not all(under)      # they go under, and come up to dig at a building

    # A clone whose time is up vanishes, said so on its death; the others die the ordinary way.
    deaths = [d for f in frames for d in f.get("dd", [])]
    vanished = {d[0] for d in deaths if d[3] & DEATH_VANISHED}
    assert vanished and vanished <= clones
    assert all(not d[3] & DEATH_VANISHED for d in deaths if d[0] not in clones)

    # Infernos: a beam row per frame while they burn, single heating up through its steps, multi on several at once.
    mode = {b["id"]: b.get("mode") for b in buildings if b["name"] == "inferno_tower"}
    assert sorted(mode.values()) == ["multi", "single"]
    beams = [row for f in frames for row in f.get("ib", [])]
    single = [row for row in beams if mode[row[0]] == "single"]
    multi = [row for row in beams if mode[row[0]] == "multi"]
    # (heat 0: winding up; a multi tower does not heat up)
    assert {row[1] for row in single} == {0, 1, 2, 3} and {row[1] for row in multi} == {0, 1}
    assert max(len(row) - 2 for row in single) == 1 and max(len(row) - 2 for row in multi) > 1
    for k, f in enumerate(frames):
        alive = {row[0] for row in f["tr"]}
        for row in f.get("ib", []):
            assert set(row[2:]) <= alive, k
    # Shots counted by the cooldown rising: the X-Bow and the infernos fire again and again (a period
    # that is not a whole number of ticks no longer hides all but the first shot).
    shots = {}
    for f in frames:
        for row in f["fd"]:
            shots[buildings[row[0]]["name"]] = shots.get(buildings[row[0]]["name"], 0) + 1
    assert shots["x_bow"] > 10 and shots["inferno_tower"] > 10

    # The bowler hits, and what the static part says about the new things.
    info = static["troop_info"]
    assert info["bowler"]["bounce"] > 0 and info["miner"]["burrows"] is True
    assert info["bat"]["flying"] is True
    assert any(kind[h[0]] == "bowler" for f in frames for h in f["ft"])
    spells = {s["name"]: s for s in r["spells"]}
    assert set(spells) == {"clone_spell", "bat_spell"} and all(s["duration"] > 0 for s in spells.values())
    assert "bob_hut" in {b["name"] for b in buildings}
    single_tower, multi_tower = (b for b in buildings if b["name"] == "inferno_tower")
    assert single_tower["ramp_times"] and "max_targets" not in single_tower      # heats up; one target
    assert multi_tower["max_targets"] > 1 and multi_tower["range"] > single_tower["range"]


def test_th11_attack_records_eagle_tornado_bolts_golems_invisibility_and_the_warden(th11_replay):
    r = th11_replay
    assert json.loads(json.dumps(r)) == r
    assert unpack_replay(json.loads(json.dumps(pack_replay(r)))) == r     # packed for the page, and back
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    buildings, info, tick = static["buildings"], static["troop_info"], static["tick"]
    kind = {row[0]: types[row[1]] for f in frames for row in f["tr"]}
    by_name = {}
    for b in buildings:
        by_name.setdefault(b["name"], []).append(b)
    assert r["result"]["stars"] >= 1 and len(frames) > 200

    # Hero banners: listed apart (negative ids), each with the hero posted there, in layout order.
    assert static["banners"] == [
        {"id": -1, "name": "hero_banner", "x": 34, "y": 25, "size": 2, "hero": "barbarian_king"},
        {"id": -2, "name": "hero_banner", "x": 25, "y": 35, "size": 2, "hero": "archer_queen"},
        {"id": -3, "name": "hero_banner", "x": 37, "y": 36, "size": 2, "hero": "grand_warden"}]
    assert "hero_banner" not in by_name and static["hero_modes"] == {"grand_warden": "air"}
    # The defending heroes start at their banners, and nothing is frozen or unseen on the first frame.
    start = {types[d[1]]: (d[2], d[3], d[6]) for d in frames[0]["df"]}
    assert start == {"barbarian_king": (35.0, 26.0, 0), "archer_queen": (26.0, 36.0, 0), "grand_warden": (38.0, 37.0, 0)}

    # The eagle artillery: asleep until 200 housing space is down (a hero counts 25, a spell slot 5), then
    # bursts of three shells, each a shot in flight of its own kind.
    eagle = by_name["eagle_artillery"][0]
    assert (eagle["activation"], eagle["burst"]) == (200, 3) and eagle["shock_radius"] > 0
    woke = [k for k, f in enumerate(frames) if f.get("aw")]
    assert len(woke) == 1 and frames[woke[0]]["aw"] == [eagle["id"]]
    weight = lambda t: (25 if info.get(t, {}).get("hero") else info[t]["housing"]) if t in info else \
        5 * static["spell_info"][t]["housing"]
    down = lambda k: sum(weight(d["troop"]) for d in r["deploys"] if d["frame"] <= k)
    assert down(woke[0] - 1) < 200 <= down(woke[0])
    fired = [k for k, f in enumerate(frames) for row in f["fd"] if row[0] == eagle["id"]]
    assert fired and min(fired) >= woke[0] and len(fired) >= 3
    shells = {row[0] for f in frames for row in f.get("pj", []) if row[5] == "eagle_artillery"}
    assert len(shells) >= 3

    # The tornado trap: it turns for its duration, then it is spent.
    tornado = next(t for t in static["traps"] if t["name"] == "tornado_trap")
    assert tornado["duration"] > 0 and tornado["pull"] > 0
    states = [(k, row[1]) for k, f in enumerate(frames) for row in f.get("tp", []) if row[0] == tornado["id"]]
    assert [s for _, s in states] == [TRAP_TRIGGERED, TRAP_SPENT]
    assert abs((states[1][0] - states[0][0]) * tick - tornado["duration"]) <= 2 * tick

    # Electro dragon bolts: from its target on through buildings close to the one before, each hit that tick.
    assert info["electro_dragon"]["chain"] == 5 and info["electro_dragon"]["strikes"] > 0
    chains = [(k, row) for k, f in enumerate(frames) for row in f.get("ch", [])]
    assert chains and any(len(row) >= 4 for _, row in chains)
    for k, (tid, first, *rest) in chains:
        assert kind[tid] == "electro_dragon"
        assert [first] == [h[1] for h in frames[k]["ft"] if h[0] == tid]
        ids = [first, *rest]
        assert len(set(ids)) == len(ids) <= 5 and all(buildings[i]["category"] != "wall" for i in ids)
        assert set(ids) <= {b for b, _ in frames[k]["b"]}, (k, ids)      # every one lost hit points
    # No other troop's hits make bolts; both dragons fell, each letting loose its bolts on the way
    # down ("eb", the frame it fell), around where it fell.
    fell = {d[0]: (k, d[1], d[2]) for k, f in enumerate(frames) for d in f.get("dd", []) if kind[d[0]] == "electro_dragon"}
    assert set(fell) == {t for t, k in kind.items() if k == "electro_dragon"}
    bolts = [(k, row) for k, f in enumerate(frames) for row in f.get("eb", [])]
    assert {row[0] for _, row in bolts} == set(fell)
    for k, (tid, x, y) in bolts:
        assert sum(1 for _, row in bolts if row[0] == tid) == info["electro_dragon"]["strikes"]
        assert k == fell[tid][0] and math.hypot(x - fell[tid][1], y - fell[tid][2]) <= 6
    # The eagle's count ("wt"): it only goes up, and it reaches 200 at the frame the eagle wakes.
    counted = [(k, f["wt"]) for k, f in enumerate(frames) if "wt" in f]
    assert [n for _, n in counted] == sorted(n for _, n in counted)
    assert max(n for k, n in counted if k < woke[0]) < 200 <= max(n for k, n in counted if k <= woke[0])

    # Ice golems: the defenses they hit slow down ("bi", always within "bc"); one falls and freezes the
    # defenses around it; the castle's golem falls and freezes the attackers around it.
    assert info["ice_golem"]["slow"] > 0 and info["ice_golem"]["freeze_radius"] > 0
    iced = [(k, i) for k, f in enumerate(frames) for i in f.get("bi", [])]
    assert iced and all(i in frames[k]["bc"] for k, i in iced)
    golem_hits = {h[1] for f in frames for h in f["ft"] if kind[h[0]] == "ice_golem"}
    assert {i for _, i in iced} <= golem_hits
    fell = [(k, d) for k, f in enumerate(frames) for d in f.get("dd", []) if kind[d[0]] == "ice_golem"]
    assert fell and not fell[0][1][3] & DEATH_EJECTED
    k, (_, gx, gy, _) = fell[0]
    stunned = {row[0] for row in frames[k].get("bs", [])}
    reach = info["ice_golem"]["freeze_radius"]
    near = lambda b: math.hypot(max(b["x"] - gx, 0, gx - b["x"] - b["size"]), max(b["y"] - gy, 0, gy - b["y"] - b["size"])) <= reach
    assert stunned and all(near(buildings[i]) for i in stunned)
    castle = [(k, d) for k, f in enumerate(frames) for d in f.get("dk", []) if types[next(
        row[1] for row in frames[k - 1]["df"] if row[0] == d[0])] == "ice_golem"]
    assert castle
    k = castle[0][0]
    assert any(row[7] & FLAG_FROZEN for row in frames[k + 1]["tr"])
    assert not any(row[7] & FLAG_FROZEN for row in frames[k - 1]["tr"])

    # Sneaky goblins come in unseen; the invisibility spell hides what is in it.
    goblins = [row for f in frames[:40] for row in f["tr"] if kind[row[0]] == "sneaky_goblin"]
    assert goblins and goblins[0][7] & FLAG_HIDDEN and info["sneaky_goblin"]["cloak"] > 0
    assert info["sneaky_goblin"]["super_of"] == "goblin" and info["super_wall_breaker"]["super_of"] == "wall_breaker"
    spell = next(s for s in r["spells"] if s["name"] == "invisibility_spell")
    assert spell["duration"] > 0
    during = frames[spell["frame"] + 3]["tr"]
    assert any(row[7] & FLAG_HIDDEN and math.hypot(row[2] - spell["x"], row[3] - spell["y"]) <= spell["radius"]
               for row in during)
    # The super wall breakers blow up.
    assert {d[3] & DEATH_EXPLODED for f in frames for d in f.get("dd", []) if kind[d[0]] == "super_wall_breaker"} == {DEATH_EXPLODED}

    # The Grand Warden: flying in air mode, his aura gives life gem hit points, his tome makes those
    # in it immune for a while from the moment it is used.
    assert info["grand_warden"]["support"] is True and info["grand_warden"]["aura"] > 0
    warden = [row for f in frames for row in f["tr"] if kind[row[0]] == "grand_warden"]
    assert warden and all(row[7] & FLAG_FLYING for row in warden)
    assert any(row[7] & FLAG_SHIELDED for f in frames for row in f["tr"] if kind[row[0]] != "grand_warden")
    used = next(a for a in r["abilities"] if a["hero"] == "grand_warden")["frame"]
    immune = [k for k, f in enumerate(frames) if any(row[7] & FLAG_IMMUNE for row in f["tr"])]
    assert immune and min(immune) == used
    assert (max(immune) - used) * tick <= 3.2 + 1.0 + 2 * tick     # the tome lasts, then lingers a little


def test_th11_super_archers_and_the_warden_on_foot(th11_archer_replay):
    r = th11_archer_replay
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    kind = {row[0]: types[row[1]] for f in frames for row in f["tr"]}
    assert "hero_modes" not in static            # no hero in a mode of his own
    info = static["troop_info"]
    assert info["super_archer"]["pierce"] > info["super_archer"]["range"] and info["super_archer"]["super_of"] == "archer"
    assert any(kind[h[0]] == "super_archer" for f in frames for h in f["ft"])
    warden = [row for f in frames for row in f["tr"] if kind[row[0]] == "grand_warden"]
    assert warden and not any(row[7] & FLAG_FLYING for row in warden)
    assert not any(f.get("ch") or f.get("bi") for f in frames)


def test_th12_attack_records_the_giga_tesla_siege_machines_yetis_headhunters_and_overgrowth(th12_replay):
    r = th12_replay
    assert json.loads(json.dumps(r)) == r
    assert unpack_replay(json.loads(json.dumps(pack_replay(r)))) == r     # packed for the page, and back
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    buildings, info, tick = static["buildings"], static["troop_info"], static["tick"]
    kind = {row[0]: types[row[1]] for f in frames for row in f["tr"]}
    hall = next(b for b in buildings if b["name"] == "town_hall")
    assert any(b["name"] == "workshop" for b in buildings)
    assert static["castle_troops"] == [[n, stats.troop_level_at_th(n, 12)] for n in TH12_CASTLE]

    # The Giga Tesla: a town hall with a weapon; asleep (no beams) until it wakes, once ("aw"); then
    # beams ("ib") on up to max_targets attackers at a time, each a troop on the field that frame.
    assert hall["weapon"] is True and hall["max_targets"] == 4 and hall["death_radius"] > 0 and "wake_at" in hall
    woke = [k for k, f in enumerate(frames) if hall["id"] in f.get("aw", [])]
    assert len(woke) == 1
    beams = [(k, row) for k, f in enumerate(frames) for row in f.get("ib", []) if row[0] == hall["id"]]
    assert beams and min(k for k, _ in beams) >= woke[0]
    assert any(row[1] == 1 for _, row in beams)                       # wound up, then firing
    for k, (_, heat, *ids) in beams:
        assert heat in (0, 1) and 1 <= len(ids) <= 4
        assert set(ids) <= {row[0] for row in frames[k]["tr"]}
    # Its shots are not also listed as plain shots on a target of their own kind.
    assert all(row[0] != hall["id"] or row[1] in {t[0] for t in f["tr"]} for f in frames for row in f["fd"])

    # Siege machines: flagged as such, they break apart at the town hall (not killed), and the clan
    # castle troops come out of the first one dropped (the blimp), at the frame it broke.
    assert all(info[k]["siege"] for k in ("wall_wrecker", "battle_blimp", "stone_slammer"))
    assert info["wall_wrecker"]["goal"] == info["battle_blimp"]["goal"] == "town_hall"
    assert info["stone_slammer"]["slam"] > 0
    blimp = next(d["id"] for d in r["deploys"] if d["troop"] == "battle_blimp")
    broke = {d[0]: k for k, f in enumerate(frames) for d in f.get("dd", []) if d[3] & DEATH_BROKE}
    assert blimp in broke and {kind[i] for i in broke} <= {"wall_wrecker", "battle_blimp", "stone_slammer"}
    castle = [m for m in r["summons"] if m.get("castle")]
    assert sum(m["n"] for m in castle) == len(TH12_CASTLE)
    assert {(m["by"], m["from"], m["frame"]) for m in castle} == {("battle_blimp", blimp, broke[blimp])}
    assert sorted(m["troop"] for m in castle for _ in range(m["n"])) == sorted(TH12_CASTLE)
    # The blimp drops bombs on its way ("sb"), from where it is.
    drops = [(k, row) for k, f in enumerate(frames) for row in f.get("sb", [])]
    assert drops and all(row[0] == blimp for _, row in drops)
    for k, (tid, x, y) in drops:
        at = next(t for t in frames[k]["tr"] if t[0] == tid)
        assert math.hypot(at[2] - x, at[3] - y) < 1.0

    # Yetis let yetimites out (summons by the yeti that carried them); yetimites jump walls and blow up.
    assert info["yeti"]["summons"] == "yetimite" and info["yeti"]["mites"] > 0
    mites = [m for m in r["summons"] if m["troop"] == "yetimite"]
    yetis = {d["id"] for d in r["deploys"] if d["troop"] == "yeti"}
    assert mites and all(m["by"] == "yeti" and m["from"] in yetis and not m.get("castle") for m in mites)
    assert info["yetimite"]["suicide"] and info["yetimite"]["jumps"]

    # Headhunters go for the base's heroes and poison them: a defender carries the venom flag only
    # while a headhunter's poison is on it, and only defenders she hit carry it.
    assert info["headhunter"]["hunts"] is True and info["headhunter"]["poison"] > 0
    hit = {h[2] for f in frames for h in f.get("uh", []) if h[0] == 0 and kind.get(h[1]) == "headhunter"}
    venom = [(k, d) for k, f in enumerate(frames) for d in f.get("df", []) if d[6] & FLAG_VENOM]
    assert venom and all(d[6] & FLAG_POISONED for _, d in venom)
    assert {types[d[1]] for _, d in venom} <= {"barbarian_king", "archer_queen", "grand_warden"}
    assert hit and {d[0] for _, d in venom} <= hit
    first = min(k for k, f in enumerate(frames) for h in f.get("uh", []) if h[0] == 0 and kind.get(h[1]) == "headhunter")
    assert min(k for k, _ in venom) >= first

    # The overgrowth spell: it lasts its grow time, and the buildings it tangles ("og") are within its
    # reach and do not shoot while tangled.
    spell = next(s for s in r["spells"] if s["name"] == "overgrowth_spell")
    assert spell["effect"] == "overgrowth" and spell["duration"] > 0
    tangled = {}
    for k, f in enumerate(frames):
        for i, n in f.get("og", []):
            tangled[i] = (k, k + n)
    assert tangled and hall["id"] not in tangled
    for i, (a, b) in tangled.items():
        bd = buildings[i]
        near = math.hypot(max(bd["x"] - spell["x"], 0, spell["x"] - bd["x"] - bd["size"]),
                          max(bd["y"] - spell["y"], 0, spell["y"] - bd["y"] - bd["size"]))
        assert near <= spell["radius"] + 1e-6 and a >= spell["frame"]
        assert abs((b - a) * tick - spell["duration"]) <= 2 * tick
        assert not any(row[0] == i for f in frames[a:b] for row in f["fd"])


def test_th12_castle_troops_without_a_siege_machine(th12_drop_replay):
    r = th12_drop_replay
    castle = [m for m in r["summons"] if m.get("castle")]
    assert sum(m["n"] for m in castle) == len(TH12_CASTLE)
    assert all(m["by"] == "clan_castle" and m["from"] == -1 for m in castle)     # no siege machine: the castle
    assert [d["troop"] for d in r["deploys"]] == ["yeti"]
    assert {m["frame"] for m in castle} == {next(k for k, f in enumerate(r["frames"]) if len(f["tr"]) > 1)}


def test_th13_attack_records_inferno_scattershot_siege_barracks_logs_champion_and_recall(th13_replay):
    r = th13_replay
    assert json.loads(json.dumps(r)) == r
    assert unpack_replay(json.loads(json.dumps(pack_replay(r)))) == r     # packed for the page, and back
    static, frames, types = r["static"], r["frames"], r["static"]["troop_types"]
    buildings, info, tick = static["buildings"], static["troop_info"], static["tick"]
    kind = {row[0]: types[row[1]] for f in frames for row in f["tr"]}
    by_id = {b["id"]: b for b in buildings}
    hall = next(b for b in buildings if b["name"] == "town_hall")
    deploys = {d["id"]: d for d in r["deploys"] if "id" in d}
    first = {name: next(d["id"] for d in r["deploys"] if d["troop"] == name) for name in TH13_ARMY if not stats.is_spell(name)}

    # The Giga Inferno: the town hall's weapon at 13, beams on up to 4 attackers, and a blast as it
    # falls that slows what it reaches (flag "slowed" on attackers, only after the blast).
    assert hall["weapon"] is True and hall["max_targets"] == 4 and hall["level"] == 13
    assert hall["death_slow"] == stats.building("town_hall", 13).death_slow > 0 and hall["death_slow_time"] > 0
    beams = [(k, row) for k, f in enumerate(frames) for row in f.get("ib", []) if row[0] == hall["id"]]
    assert beams and all(1 <= len(row) - 2 <= 4 and set(row[2:]) <= {t[0] for t in frames[k]["tr"]} for k, row in beams)
    gone = next(k for k, f in enumerate(frames) if [hall["id"], 0] in f["b"] or [hall["id"], 0.0] in f["b"])
    slowed = [(k, t) for k, f in enumerate(frames) for t in f["tr"] if t[7] & FLAG_SLOWED]
    assert slowed and min(k for k, _ in slowed) > gone
    blast_at = gone + round(stats.building("town_hall", 13).death_delay / tick)
    for k, t in slowed:
        assert k - blast_at <= round(hall["death_slow_time"] / tick) + 1
    # Only units within the blast's reach when it went off are slowed.
    near = {t[0] for t in frames[blast_at]["tr"] if math.hypot(t[2] - hall["x"] - 2, t[3] - hall["y"] - 2) <= hall["death_radius"] + 0.5}
    assert {t[0] for _, t in slowed} <= near

    # Scattershots: the cone their rocks scatter in, and shots of their own kind.
    shot = next(b for b in buildings if b["name"] == "scattershot")
    st_ = stats.building("scattershot", shot["level"])
    assert shot["scatter"] == [st_.scatter_cone, st_.scatter_inner, st_.scatter_outer]
    assert any(p[5] == "scattershot" for f in frames for p in f.get("pj", []) if len(p) > 5)

    # Dragon riders fly; the apprentice warden's aura gives hit points (its own flag, not the Grand Warden's).
    assert info["dragon_rider"]["flying"] is True
    assert info["apprentice_warden"]["ward"] > 0 and info["apprentice_warden"]["aura"] > 0
    warded = [t for f in frames for t in f["tr"] if t[7] & FLAG_WARDED]
    assert warded and not any(t[7] & FLAG_SHIELDED for f in frames for t in f["tr"])
    assert all(kind[t[0]] != "apprentice_warden" for t in warded)

    # The siege barracks lets its units out where it stands, over its lifetime, then breaks (siege_breaks).
    barracks = first["siege_barracks"]
    assert info["siege_barracks"]["lifetime"] > 0 and info["siege_barracks"]["siege"]
    assert {n for n, _ in info["siege_barracks"]["spawns"]} == {"pekka", "wizard"}
    out = [m for m in r["summons"] if m.get("by") == "siege_barracks"]
    assert out and all(m["from"] == barracks and not m.get("castle") for m in out)
    assert {m["troop"] for m in out} == {"pekka", "wizard"}
    broke = [(k, d[0]) for k, f in enumerate(frames) for d in f.get("dd", []) if d[3] & DEATH_BROKE]
    assert (k_b := next(k for k, i in broke if i == barracks))
    assert abs((k_b - deploys[barracks]["frame"]) * tick - info["siege_barracks"]["lifetime"]) <= 2 * tick + 1e-9
    assert max(m["frame"] for m in out) <= k_b

    # The log launcher: it carries the castle ("carries", from World.castle_carrier), and its logs ("lg")
    # start where it is and hit buildings, the first ones on its way to the town hall.
    launcher = first["log_launcher"]
    assert deploys[launcher].get("carries") is True
    assert not any(d.get("carries") for i, d in deploys.items() if i != launcher)
    castle = [m for m in r["summons"] if m.get("castle")]
    assert sum(m["n"] for m in castle) == len(TH13_CASTLE)
    assert {(m["by"], m["from"]) for m in castle} == {("log_launcher", launcher)}
    logs = [(k, row) for k, f in enumerate(frames) for row in f.get("lg", [])]
    assert len(logs) >= 2 and info["log_launcher"]["logs"] > 0 and info["log_launcher"]["log_hits"] > 0
    for k, (tid, x, y, *ids) in logs:
        assert tid == launcher and ids and all(i in by_id for i in ids)
        at = next(t for t in frames[k]["tr"] if t[0] == tid)
        assert math.hypot(at[2] - x, at[3] - y) < 0.5
    assert all(b - a >= round(2.5 / tick) for (a, _), (b, _) in zip(logs, logs[1:]))

    # The royal champion fights the base's units, and her seeking shield ("rs") hits up to its
    # number of targets in one throw, buildings or units of the base.
    champ = first["royal_champion"]
    assert info["royal_champion"]["fights"] is True and info["royal_champion"]["shield"] >= 4
    throws = [(k, row) for k, f in enumerate(frames) for row in f.get("rs", [])]
    assert len(throws) == 1
    k, (cid, *hits) = throws[0]
    assert cid == champ and 1 <= len(hits) // 2 <= info["royal_champion"]["shield"] and len(hits) % 2 == 0
    for kind_, i in zip(hits[::2], hits[1::2]):
        assert kind_ in (SHIELD_BUILDING, SHIELD_UNIT)
        assert i in by_id if kind_ == SHIELD_BUILDING else any(d[0] == i for d in frames[k].get("df", []))
    assert any(a["id"] == champ and a["frame"] == k for a in r.get("abilities", [])) or k > 0
    assert any(h[0] == 0 and h[1] == champ for f in frames for h in f.get("uh", []))      # she hit a defender

    # The recall spell: what it took back leaves the field (death flag "recalled"), is in the army
    # again, and dropped again comes back as a new unit ("back").
    spell = next(s for s in r["spells"] if s["name"] == "recall_spell")
    took = spell["recalled"]
    assert sorted(kind[i] for i in took) == ["apprentice_warden"] + ["valkyrie"] * 4
    left = {d[0]: k for k, f in enumerate(frames) for d in f.get("dd", []) if d[3] & DEATH_RECALLED}
    assert set(left) == set(took) and set(left.values()) == {spell["frame"]}
    back = [d for d in r["deploys"] if d.get("back")]
    assert sorted(d["troop"] for d in back) == ["apprentice_warden"] + ["valkyrie"] * 4
    assert all(d["frame"] > spell["frame"] and 0 < d["hp"] <= 1 and d["id"] not in took for d in back)
    assert not any(d.get("back") for d in r["deploys"] if d["frame"] <= spell["frame"])
    # Recalled units are not counted as lost.
    assert r["result"]["destruction"] >= 0


def test_old_replays_keep_playing_without_the_town_hall_13_keys(th12_replay, th13_replay):
    """Nothing a town hall 13 replay adds is required: the keys are optional and old replays lack them."""
    for key in ("rs", "lg"):
        assert all(key not in f or f[key] for f in th13_replay["frames"])
        assert not any(key in f for f in th12_replay["frames"])
    assert not any(d.get("back") for d in th12_replay["deploys"])
    assert [d["troop"] for d in th12_replay["deploys"] if d.get("carries")] == ["battle_blimp"]     # the carrier, marked
    assert not any("recalled" in s for s in th12_replay["spells"])
    assert not any(t[7] & FLAG_WARDED for f in th12_replay["frames"] for t in f["tr"])
    assert not any("scatter" in b or "death_slow" in b for b in th12_replay["static"]["buildings"])


def test_th14_attack_records_pets_builders_titan_druids_flinger_ice_block_and_poison_cloud(th14_replay):
    r, S = th14_replay, th14_replay["static"]
    frames, info, tick = r["frames"], S["troop_info"], S["tick"]
    kinds = {d["id"]: d["troop"] for d in r["deploys"] if not d.get("spell")}
    kinds.update({m["id"]: m["troop"] for m in r["summons"]})
    buildings = {b["id"]: b for b in S["buildings"]}
    huts = [b for b in S["buildings"] if b["name"] == "builder_hut"]
    # Builder's huts: armed from level 2 (a defense with a range and repairs), level 1 is not.
    by_level = {b["level"]: b for b in huts}
    assert by_level[1]["category"] == "other" and "repair" not in by_level[1]
    for lv in (2, 4):
        st_ = stats.building("builder_hut", lv)
        assert by_level[lv]["category"] == "defense" and by_level[lv]["range"] == st_.range
        assert (by_level[lv]["repair"], by_level[lv]["repair_range"], by_level[lv]["repair_speed"]) == (st_.repair, st_.repair_range, st_.repair_speed)
    assert any(b["name"] == "pet_house" and b["level"] == 4 for b in S["buildings"])
    hall = next(b for b in S["buildings"] if b["name"] == "town_hall")
    assert hall["death_poison"] == stats.building("town_hall", 14).death_poison > 0
    # Pets: each hero brings his own, summoned "by" him and "from" him.
    pets = {m["troop"]: m for m in r["summons"] if info[m["troop"]].get("pet")}
    assert {k: m["by"] for k, m in pets.items()} == {v: k for k, v in stats.default_pets(14, [
        "barbarian_king", "archer_queen", "grand_warden", "royal_champion"]).items()}
    for m in pets.values():
        assert kinds[m["from"]] == m["by"]
    assert info["unicorn"]["pet"] == "heal_hero" and info["mighty_yak"]["rage"] > 0 and info["lassi"]["pet_radius"] > 0
    # Builders: written when they change; the level 4 hut's builder goes out and mends.
    rows = [row for f in frames for row in f.get("bu", [])]
    assert {row[0] for row in rows} == {by_level[4]["id"], by_level[2]["id"]}
    assert any(row[4] == 1 and row[3] >= 0 for row in rows)
    repairs = [row for f in frames for row in f.get("rp", [])]
    assert repairs and all(buildings[h]["name"] == "builder_hut" and amount > 0 for h, _, amount in repairs)
    # The electro titan: her aura (reach, hits, how often), and the ticks it went off.
    ti = info["electro_titan"]
    assert ti["aura"] > 0 and ti["aura_hits"] > 0 and ti["aura_every"] > 0
    pulses = [i for i, f in enumerate(frames) if f.get("ea")]
    assert len(pulses) > 10 and all(kinds[t] == "electro_titan" for i in pulses for t in frames[i]["ea"])
    gaps = {b - a for a, b in zip(pulses, pulses[1:])}
    assert min(gaps) >= round(ti["aura_every"] / tick)
    # Druids: heal chains, and both turn into bears (a death marked "turned", a bear summoned from the druid).
    chains = [row for f in frames for row in f.get("hc", [])]
    assert chains and all(kinds[row[0]] == "druid" and len(row) >= 2 for row in chains)
    assert any(len(row) >= 3 for row in chains)                       # it bounced on
    turned = [(i, d) for i, f in enumerate(frames) for d in f.get("dd", []) if d[3] & DEATH_TURNED]
    assert len(turned) == 2 and all(kinds[d[0]] == "druid" for _, d in turned)
    bears = [m for m in r["summons"] if m["troop"] == "bear"]
    assert sorted(m["from"] for m in bears) == sorted(d[0] for _, d in turned)
    assert all(m["by"] == "druid" for m in bears)
    assert info["druid"]["turns_into"] == "bear" and info["druid"]["heal_chain"] > 1
    # The flame flinger: its shots land ("ff"), each leaving a fire.
    fl = info["flame_flinger"]
    assert fl["burst"] == 3 and len(fl["fire"]) == 3 and fl["fire"][1] > 0
    flings = [(i, row) for i, f in enumerate(frames) for row in f.get("ff", [])]
    assert len(flings) % fl["burst"] == 0 and all(kinds[row[0]] == "flame_flinger" for _, row in flings)
    # The ice block: its spell, and the units it held flagged.
    ice = next(s for s in r["spells"] if s["name"] == "ice_block_spell")
    assert ice["effect"] == "ice_block" and ice["duration"] > 0
    iced = [(i, t) for i, f in enumerate(frames) for t in f["tr"] if t[7] & FLAG_ICED]
    assert iced and all(ice["frame"] <= i <= ice["frame"] + round(ice["duration"] / tick) + 1 for i, _ in iced)
    # The town hall's poison cloud, where it fell, for its time.
    clouds = [(i, row) for i, f in enumerate(frames) for row in f.get("pc", [])]
    assert len(clouds) == 1
    _, (x, y, radius, seconds) = clouds[0]
    assert (x, y) == (hall["x"] + hall["size"] / 2, hall["y"] + hall["size"] / 2) and radius == hall["death_radius"] and seconds > 0
    # Optional keys: only written when there is something to say; packing keeps them.
    for key in TH14_KEYS:
        assert all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames


def test_old_replays_keep_playing_without_the_town_hall_14_keys(th13_replay):
    """Nothing a town hall 14 replay adds is required: the keys are optional and old replays lack them."""
    for key in TH14_KEYS:
        assert not any(key in f for f in th13_replay["frames"])
    assert not any(t[7] & FLAG_ICED for f in th13_replay["frames"] for t in f["tr"])
    assert not any(d[3] & DEATH_TURNED for f in th13_replay["frames"] for d in f.get("dd", []))
    assert not any("repair" in b or "death_poison" in b for b in th13_replay["static"]["buildings"])


def test_th15_attack_records_towers_monolith_pets_furnace_drill_duke_revives_and_angry(th15_replay, th14_replay):
    r, S = th15_replay, th15_replay["static"]
    frames, info, tick = r["frames"], S["troop_info"], S["tick"]
    kinds = {d["id"]: d["troop"] for d in r["deploys"] if not d.get("spell")}
    for m in r["summons"]:
        kinds.update({m["id"] + k: m["troop"] for k in range(m["n"])})
    kinds.update({e["id"]: e["hero"] for e in r["revives"]})
    buildings = {b["id"]: b for b in S["buildings"]}
    # The monolith and the spell towers, each with what its mode and level hold.
    mono = next(b for b in S["buildings"] if b["name"] == "monolith")
    assert mono["bonus"] == stats.building("monolith", 2).bonus_percent > 0 and mono["air"] and mono["ground"]
    towers = {b["mode"]: b for b in S["buildings"] if b["name"] == "spell_tower"}
    assert {m: b["level"] for m, b in towers.items()} == {"rage": 1, "poison": 2, "invisibility": 3}
    for mode, b in towers.items():
        st_ = stats.building("spell_tower", b["level"], mode)
        assert b["tower"] and (b["range"], b["spell_radius"], b["spell_time"], b["recharge"]) == \
            (st_.range, st_.spell_radius, st_.duration, st_.recharge)
    assert towers["rage"]["boost"] > 0 and "poison_dps" not in towers["rage"]
    assert towers["poison"]["poison_dps"] > 0 and towers["poison"]["poison_slow"] > 0 and "boost" not in towers["poison"]
    assert "dwell" not in towers["invisibility"] and towers["rage"]["dwell"] > 0
    assert not any("tower" in b or "bonus" in b for b in S["buildings"] if b["name"] not in ("spell_tower", "monolith"))
    # Every tower cast once, centered on itself (rage, invisibility) or on a unit (poison, which leaves a cloud).
    casts = {buildings[row[0]]["mode"]: (i, row) for i, f in enumerate(frames) for row in f.get("tc", [])}
    assert set(casts) == {"rage", "poison", "invisibility"}
    for mode in ("rage", "invisibility"):
        b = towers[mode]
        assert casts[mode][1][1:] == [b["x"] + b["size"] / 2, b["y"] + b["size"] / 2]
    i, (_, x, y) = casts["poison"]
    assert [x, y, towers["poison"]["spell_radius"], towers["poison"]["spell_time"]] in frames[i].get("pc", [])
    # The invisibility tower hid the buildings round it (not walls) for its time.
    i, _ = casts["invisibility"]
    hid = [row for f in frames for row in f.get("cl", [])]
    assert hid and all(row in frames[i]["cl"] for row in hid)
    assert all(n == round(towers["invisibility"]["spell_time"] / tick) and buildings[b]["category"] != "wall" for b, n in hid)
    assert not any(f.get("rv") for f in frames)          # hidden by a tower is not a hidden tesla showing itself
    # Pets: each hero brings the pet he was given.
    pets = {m["troop"]: m for m in r["summons"] if info[m["troop"]].get("pet")}
    assert {k: m["by"] for k, m in pets.items()} == {v: k for k, v in TH15_PETS.items()}
    assert info["phoenix"]["revive"] > 0 and info["diggy"]["stun"] > 0 and info["diggy"]["stun_radius"] == 0
    assert info["poison_lizard"]["poison"] > 0 and info["frosty"]["pet"] == "near"
    # The phoenix rides as an egg with the king, brings him back once (unhurt for a while), then hatches.
    phoenix = pets["phoenix"]["id"]
    eggs = [i for i, f in enumerate(frames) for t in f["tr"] if t[0] == phoenix and t[7] & FLAG_EGG]
    hatched = [i for i, f in enumerate(frames) for t in f["tr"] if t[0] == phoenix and not t[7] & FLAG_EGG]
    assert eggs and hatched and max(eggs) < min(hatched)
    assert not any(t[7] & FLAG_UNDER for f in frames for t in f["tr"] if t[0] == phoenix)
    back = [e for e in r["revives"] if e["how"] == "phoenix"]
    assert len(back) == 1 and back[0]["hero"] == "barbarian_king" and back[0]["id"] == back[0]["was"] == pets["phoenix"]["from"]
    king = back[0]["id"]
    immune = [i for i, f in enumerate(frames) for t in f["tr"] if t[0] == king and t[7] & FLAG_IMMUNE]
    assert immune and min(immune) >= back[0]["frame"] and max(immune) - min(immune) <= round(info["phoenix"]["revive"] / tick) + 1
    assert max(immune) <= min(hatched) <= max(immune) + 2
    # The revive spell: the queen is back where she fell, as a new unit that is the army's hero again.
    spell = next(e for e in r["revives"] if e["how"] == "spell")
    rv = next(s for s in r["spells"] if s["name"] == "revive_spell")
    assert spell["hero"] == "archer_queen" and spell["frame"] == rv["frame"] and rv["effect"] == "revive"
    assert kinds[spell["was"]] == "archer_queen" and spell["id"] != spell["was"]
    assert spell["id"] not in kinds or kinds[spell["id"]] == "archer_queen"
    assert not any(m["id"] <= spell["id"] < m["id"] + m["n"] for m in r["summons"])
    assert not any(d.get("id") == spell["id"] for d in r["deploys"])
    assert S["spell_info"]["revive_spell"]["share"] > 0
    row = next(t for t in frames[spell["frame"]]["tr"] if t[0] == spell["id"])
    assert not row[7] & FLAG_SUMMONED and row[4] == pytest.approx(S["spell_info"]["revive_spell"]["share"], abs=0.01)
    # The angry spell: the units in it are angry for a while.
    angry = next(s for s in r["spells"] if s["name"] == "angry_spell")
    assert angry["effect"] == "angry" and angry["duration"] > 0 and S["spell_info"]["angry_spell"]["anger"] > 0
    raged = [i for i, f in enumerate(frames) for t in f["tr"] if t[7] & FLAG_ANGRY]
    assert raged and min(raged) >= angry["frame"]
    assert max(raged) <= angry["frame"] + round((angry["duration"] + S["spell_info"]["angry_spell"]["anger"]) / tick) + 1
    # The Dragon Duke: his rampage, flame blower and fire heart.
    duke = info["dragon_duke"]
    assert duke["tantrum"] > 0 and len(duke["cone"]) == 3 and len(duke["heart"]) == 2 and duke["mend"] > 0
    blows = [row for f in frames for row in f.get("fb", [])]
    assert len(blows) == 1 and kinds[blows[0][0]] == "dragon_duke"
    assert any(kinds.get(d[0]) == "dragon_duke" for f in frames for d in f.get("dd", []))
    # The root rider; the furnace lets out its firemites and burns out; each firemite leaves a fire.
    assert info["root_rider"]["wall_hit"] > 0 and info["root_rider"]["wall_speed"] > 0
    assert any(kinds.get(h[0]) == "root_rider" and buildings[h[1]]["category"] == "wall" for f in frames for h in f["ft"])
    assert info["furnace"]["spawns"][0][0] == "firemite" and info["furnace"]["lifetime"] > 0 and "siege" not in info["furnace"]
    mites = [m for m in r["summons"] if m["troop"] == "firemite"]
    assert mites and all(m["by"] == "furnace" and kinds[m["from"]] == "furnace" for m in mites)
    spent = [(i, d) for i, f in enumerate(frames) for d in f.get("dd", []) if d[3] & DEATH_SPENT]
    assert len(spent) == 1 and kinds[spent[0][1][0]] == "furnace"
    assert spent[0][0] == next(d["frame"] for d in r["deploys"] if d.get("troop") == "furnace") + round(info["furnace"]["lifetime"] / tick) - 1
    fires = [row for f in frames for row in f.get("fi", [])]
    burst = [d for f in frames for d in f.get("dd", []) if kinds.get(d[0]) == "firemite" and d[3] & DEATH_EXPLODED]
    assert fires and len(fires) == len(burst) and all(row[2:] == info["firemite"]["fire"][:2] for row in fires)
    # The battle drill and diggy stun what they come up at (the drill all round it).
    stuns = [row for f in frames for row in f.get("su", [])]
    assert {kinds[row[0]] for row in stuns} == {"battle_drill", "diggy"}
    assert all(len(row) <= 2 for row in stuns if kinds[row[0]] == "diggy")
    assert all(buildings[b]["category"] in ("defense", "town_hall") for row in stuns for b in row[1:])   # (its Giga weapon)
    assert info["battle_drill"]["stun_radius"] > 0 and info["battle_drill"]["wall_break"] > 0
    # Druid heal chains are the sim's own now: every unit in one was healed.
    chains = [row for f in frames for row in f.get("hc", [])]
    assert chains and all(kinds[row[0]] == "druid" and len(set(row[1:])) == len(row) - 1 for row in chains)
    # Optional keys: only written when there is something to say; packing keeps them.
    for key in TH15_KEYS:
        assert any(key in f for f in frames) and all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames
    # A town hall 14 replay has none of it.
    for key in TH15_KEYS:
        assert not any(key in f for f in th14_replay["frames"])
    assert "revives" not in th14_replay
    assert not any(t[7] & (FLAG_EGG | FLAG_ANGRY) for f in th14_replay["frames"] for t in f["tr"])
    assert not any(d[3] & DEATH_SPENT for f in th14_replay["frames"] for d in f.get("dd", []))


def test_th16_attack_records_ricochets_archers_witch_launcher_totem_fox_and_jelly(th16_replay, th15_replay):
    r, S = th16_replay, th16_replay["static"]
    frames, info, tick = r["frames"], S["troop_info"], S["tick"]
    kinds = {d["id"]: d["troop"] for d in r["deploys"] if not d.get("spell")}
    for m in r["summons"]:
        kinds.update({m["id"] + k: m["troop"] for k in range(m["n"])})
    buildings = {b["id"]: b for b in S["buildings"]}
    # The two new defenses and the level 16 town hall with its Giga Inferno.
    rc = next(b for b in S["buildings"] if b["name"] == "ricochet_cannon")
    ma = next(b for b in S["buildings"] if b["name"] == "multi_archer_tower")
    st_ = stats.building("ricochet_cannon", 2)
    assert rc["ricochet"] == [st_.chain_targets, st_.chain_distance, pytest.approx(st_.chain_decay)] and rc["size"] == 3
    assert ma["archers"] == stats.building("multi_archer_tower", 2).archers == 3 and ma["air"] and ma["ground"]
    assert not any("ricochet" in b or "archers" in b for b in S["buildings"] if b["id"] not in (rc["id"], ma["id"]))
    hall = next(b for b in S["buildings"] if b["name"] == "town_hall")
    assert hall["level"] == 16 and hall["weapon"] and hall["death_slow"] > 0 and hall["death_poison"] > 0
    # Ricochets: from the unit the ball hit to a second ground unit near it.
    bounces = [(i, row) for i, f in enumerate(frames) for row in f.get("rc", [])]
    assert len(bounces) > 3 and all(row[0] == rc["id"] and row[1] != row[2] for _, row in bounces)
    assert all(not info[kinds[row[2]]]["flying"] for _, row in bounces)
    # The multi-archer tower: its targets when they change, a volley row for each unit an arrow went to.
    aims = [row for f in frames for row in f.get("ma", [])]
    assert aims and all(row[0] == ma["id"] and len(row) <= 4 for row in aims) and max(len(row) for row in aims) == 4
    assert aims[-1] == [ma["id"]]                        # it fell (or ran out of targets) at the end
    volleys = [len({row[1] for row in f["fd"] if row[0] == ma["id"]}) for f in frames]
    assert max(volleys) == 3
    # Throwers hit from afar.
    assert any(kinds.get(h[0]) == "thrower" and math.hypot(h[2] - buildings[h[1]]["x"], h[3] - buildings[h[1]]["y"]) > 3
               for f in frames for h in f["ft"])
    # The ruin witch: walks to rubble, clears it, a knight comes out of it (a summons by her).
    witch = next(d["id"] for d in r["deploys"] if d.get("troop") == "ruin_witch")
    assert info["ruin_witch"]["rubble"] == "ruin_knight" and info["ruin_witch"]["clear"] > 0 and info["ruin_witch"]["knights"] > 0
    rubble = [(i, row) for i, f in enumerate(frames) for row in f.get("ru", [])]
    cleared = [(i, row) for i, f in enumerate(frames) for row in f.get("rx", [])]
    knights = [m for m in r["summons"] if m["troop"] == "ruin_knight"]
    assert rubble and all(row[0] == witch for _, row in rubble)
    assert knights and all(m["by"] == "ruin_witch" and m["from"] == witch for m in knights)
    # A knight for every rubble cleared (but one cleared too late for its knight to come before the end).
    rise = round(info["ruin_witch"]["rise"] / tick)
    assert len(knights) == sum(1 for i, _ in cleared if i + rise < len(frames))
    for (i, (_, b)), m in zip(cleared, knights):
        assert buildings[b]["category"] != "wall" and any(f.get("b") and [b, 0.0] in f["b"] for f in frames[:i])
        # She was at it (clearing) before, and the knight comes out where it stood, its "rise" seconds later.
        assert any(row[1:] == [b, 1] for j, row in rubble if j < i)
        assert m["frame"] - i == rise
        size = buildings[b]["size"]
        assert abs(m["x"] - (buildings[b]["x"] + size / 2)) < 1 and abs(m["y"] - (buildings[b]["y"] + size / 2)) < 1
    # The troop launcher: barrels at the biggest group; their troops are summons by it, the castle troops among them.
    launcher = next(d for d in r["deploys"] if d.get("troop") == "troop_launcher")
    assert launcher.get("carries") and info["troop_launcher"]["siege"] and info["troop_launcher"]["barrels"] > 0
    assert info["troop_launcher"]["barrel"][0] == ["giant", 1] and info["troop_launcher"]["lifetime"] > 0
    barrels = [(i, row) for i, f in enumerate(frames) for row in f.get("br", [])]
    assert len(barrels) >= 3 and all(row[0] == launcher["id"] for _, row in barrels)
    out = [m for m in r["summons"] if m.get("by") == "troop_launcher"]
    assert {m["frame"] for m in out} == {i for i, _ in barrels} and all(m["from"] == launcher["id"] for m in out)
    per = {name: n for name, n in info["troop_launcher"]["barrel"]}
    for i, row in barrels:
        came = [m for m in out if m["frame"] == i and not m.get("castle")]
        assert {m["troop"]: sum(x["n"] for x in came if x["troop"] == m["troop"]) for m in came} == per
        assert all(math.hypot(m["x"] - row[1], m["y"] - row[2]) <= 0.6 for m in came)
    assert sorted(m["troop"] for m in out if m.get("castle")) == ["archer", "pekka"]
    assert not any(d.get("troop") in per for d in r["deploys"] if d["frame"] in {i for i, _ in barrels} and d.get("troop") != "giant")
    # The totem: a summons by its spell, the defenses it lands among stunned, then defenses shoot it.
    spell = next(s for s in r["spells"] if s["name"] == "totem_spell")
    totem = spell["totem"]
    assert spell["effect"] == "totem" and spell["stun"] == S["spell_info"]["totem_spell"]["landing_stun"] > 0
    assert spell["stunned"] and all(buildings[b]["category"] == "defense" for b in spell["stunned"])
    assert all(b in {row[0] for row in frames[spell["frame"]].get("bs", [])} for b in spell["stunned"])
    assert kinds[totem] == "totem" and info["totem"]["decoy"]
    assert next(m for m in r["summons"] if m["id"] == totem)["by"] == "totem_spell"
    assert {row[0] for f in frames for row in f["sh"] if row[1] == totem} & set(spell["stunned"])
    assert any(d[0] == totem for f in frames for d in f.get("dd", []))
    # The pets: the spirit fox hides itself and the king again and again; the jelly hides and sends the queen after defenses.
    pets = {m["troop"]: m for m in r["summons"] if info[m["troop"]].get("pet")}
    assert {k: m["by"] for k, m in pets.items()} == {v: k for k, v in TH16_PETS.items()}
    fox, king = pets["spirit_fox"]["id"], pets["spirit_fox"]["from"]
    hides = [(i, row) for i, f in enumerate(frames) for row in f.get("fx", [])]
    assert len(hides) >= 3 and all(row == [fox, king] for _, row in hides)
    gaps = {j - i for (i, _), (j, _) in zip(hides, hides[1:])}
    assert gaps == {round(info["spirit_fox"]["hides"][1] / tick)}
    for i, _ in hides:
        assert all(t[7] & FLAG_HIDDEN for t in frames[i]["tr"] if t[0] in (fox, king))
    jelly, queen = pets["angry_jelly"]["id"], pets["angry_jelly"]["from"]
    washed = [i for i, f in enumerate(frames) for t in f["tr"] if t[0] == queen and t[7] & FLAG_WASHED]
    assert washed and max(washed) - min(washed) <= round(info["angry_jelly"]["wash"] / tick)
    assert all(t[7] & FLAG_HIDDEN for i in washed for t in frames[i]["tr"] if t[0] == jelly)
    assert not any(t[7] & FLAG_WASHED for f in frames for t in f["tr"] if t[0] != queen)
    # Optional keys: only written when there is something to say; packing keeps them.
    for key in TH16_KEYS:
        assert any(key in f for f in frames) and all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames
    # A town hall 15 replay has none of it.
    for key in TH16_KEYS:
        assert not any(key in f for f in th15_replay["frames"])
    assert not any(t[7] & FLAG_WASHED for f in th15_replay["frames"] for t in f["tr"])
    assert not any("totem" in s for s in th15_replay["spells"])


def test_th17_attack_records_artillery_gear_tower_firespitter_giga_bomb_golem_wagon_sneezy_and_heroic(th17_replay, th16_replay):
    r, S = th17_replay, th17_replay["static"]
    frames, info, tick = r["frames"], S["troop_info"], S["tick"]
    kinds = {d["id"]: d["troop"] for d in r["deploys"] if not d.get("spell")}
    for m in r["summons"]:
        kinds.update({m["id"] + k: m["troop"] for k in range(m["n"])})
    rows = lambda i: {t[0]: t for t in frames[i]["tr"]}
    # The town hall's inferno artillery: a weapon awake from the first frame, volleys of four fireballs.
    hall = next(b for b in S["buildings"] if b["name"] == "town_hall")
    weapon = stats.building("town_hall", 17)
    assert hall["level"] == 17 and hall["weapon"] and hall["artillery"] and hall["max_targets"] == 4
    assert hall["fire"] == [weapon.fire_radius, weapon.fire_time, weapon.fire_dps, weapon.fire_ramp]
    assert "death_radius" not in hall and "death_slow" not in hall          # no blast: that is the giga bomb now
    assert hall["id"] in frames[0].get("aw", [])
    volleys = [(i, row) for i, f in enumerate(frames) for row in f.get("av", [])]
    assert len(volleys) >= 3 and all(row[0] == hall["id"] and 2 <= len(row) <= 5 for _, row in volleys)
    assert sum(len(row) == 5 for _, row in volleys) >= 3
    gap = round(weapon.attack_speed / tick)
    assert all(j - i == gap for (i, _), (j, _) in zip(volleys, volleys[1:]))
    for i, row in volleys:
        assert all(u in rows(i) or any(d[0] == u for d in frames[i].get("dd", [])) for u in row[1:])
        assert {d[1] for d in frames[i]["fd"] if d[0] == hall["id"]} == set(row[1:])
        assert any(p[5] == "town_hall" for p in frames[i + 1].get("pj", []))      # the fireballs fly
    # Each fireball leaves a fire pool; units in one burn.
    pools = [(i, row) for i, f in enumerate(frames) for row in f.get("fp", [])]
    assert len(pools) >= len(volleys) and all(row[2:] == [weapon.fire_radius, weapon.fire_time] for _, row in pools)
    assert pools[0][0] > volleys[0][0]
    burning = [(i, t) for i, f in enumerate(frames) for t in f["tr"] if t[7] & FLAG_BURNING]
    assert burning and all(not (t[7] & FLAG_FLYING) for _, t in burning)
    assert min(i for i, _ in burning) >= pools[0][0]
    # The multi-gear towers by their mode; the firespitter's arc and its line.
    gears = {b["mode"]: b for b in S["buildings"] if b["name"] == "multi_gear_tower"}
    fast = stats.building("multi_gear_tower", 2, "fast_attack")
    assert set(gears) == {"long_range", "fast_attack"} and gears["long_range"]["range"] == 12 and gears["fast_attack"]["range"] == 8
    assert gears["fast_attack"]["bursts"] == [fast.burst_shots, fast.attack_speed, fast.burst_pause]
    assert "bursts" not in gears["long_range"]
    assert any(p[5] == "multi_gear_tower" for f in frames for p in f.get("pj", []))
    spitter = next(b for b in S["buildings"] if b["name"] == "firespitter")
    assert spitter["facing"] == pytest.approx(math.pi, abs=1e-3) and spitter["arc"] == 150
    assert spitter["line"] == [2, 0.5] and spitter["bursts"][0] == 20
    shots = [row for f in frames for row in f["fd"] if row[0] == spitter["id"]]
    assert len(shots) > 20
    cx, cy = spitter["x"] + 1.5, spitter["y"] + 1.5
    for row in shots:
        a = math.atan2(row[3] - cy, row[2] - cx)
        assert abs((a - spitter["facing"] + math.pi) % (2 * math.pi) - math.pi) <= math.radians(75) + 0.15
    assert not any("arc" in b or "artillery" in b for b in S["buildings"] if b["name"] not in ("firespitter", "town_hall"))
    # The giga bomb: seen from the start, set off by the crowd, goes off a second later and knocks them back.
    bomb_i, bomb = next((i, t) for i, t in enumerate(S["traps"]) if t["name"] == "giga_bomb")
    assert bomb["visible"] and bomb["size"] == 2 and bomb["group_housing"] == 18 and bomb["knockback"] == 1.0
    assert not any("visible" in t for t in S["traps"] if t["name"] != "giga_bomb")
    states = [(i, row) for i, f in enumerate(frames) for row in f.get("tp", []) if row[0] == bomb_i]
    assert [row[1] for _, row in states] == [TRAP_TRIGGERED, TRAP_SPENT]
    knocks = [(i, row) for i, f in enumerate(frames) for row in f.get("kb", [])]
    assert len(knocks) == 1 and knocks[0][0] == states[1][0] and knocks[0][1][0] == bomb_i
    assert states[1][0] - states[0][0] in (round(bomb["delay"] / tick) - 1, round(bomb["delay"] / tick))
    k, row = knocks[0]
    assert {kinds[u] for u in row[1:]} >= {"giant", "meteor_golem"}
    bx, by = bomb["x"] + 1, bomb["y"] + 1
    for u in row[1:]:
        a, b = rows(k - 1)[u], rows(k)[u]
        assert math.hypot(b[2] - bx, b[3] - by) > math.hypot(a[2] - bx, a[3] - by) + 0.5     # pushed away
    # The meteor golem: each throw, it comes apart into two meteormites (summons by it), which join again.
    golem = next(d["id"] for d in r["deploys"] if d.get("troop") == "meteor_golem")
    assert info["meteor_golem"]["hurls"] == "meteormite" and len(info["meteor_golem"]["rejoin"]) == 2
    hurls = [(i, row) for i, f in enumerate(frames) for row in f.get("mh", [])]
    splits = [(i, row) for i, f in enumerate(frames) for row in f.get("ms", [])]
    joins = [(i, row) for i, f in enumerate(frames) for row in f.get("mj", [])]
    assert hurls[0][1][0] == golem and len(hurls) >= 3 and len(splits) == len(hurls) and len(joins) >= len(splits) - 1
    for (i, h), (j, s) in zip(hurls, splits):
        assert i == j and h[0] == s[0]
        died = {d[0]: d[3] for d in frames[i]["dd"]}
        assert died[s[0]] & DEATH_SPLIT
        thrown, stayed = rows(i)[s[1]], rows(i)[s[2]]
        assert math.hypot(thrown[2] - h[1], thrown[3] - h[2]) < 1.0
        assert {m["from"] for m in r["summons"] if m["frame"] == i and m["troop"] == "meteormite"} == {s[0]}
    for i, (g, a, b) in joins:
        died = {d[0]: d[3] for d in frames[i]["dd"]}
        assert died[a] & DEATH_JOINED and died[b] & DEATH_JOINED and kinds[g] == "meteor_golem"
        m = next(m for m in r["summons"] if m["id"] == g)
        assert m["by"] == "meteormite" and m["from"] == b
    walking = {row[0] for f in frames for row in f.get("mw", [])}
    assert walking and walking <= {s[2] for _, s in splits}
    assert not any(d[3] & (DEATH_SPLIT | DEATH_JOINED) for f in frames for d in f.get("dd", [])
                   if kinds.get(d[0]) not in ("meteor_golem", "meteormite"))
    # The sky wagon: barrels at defenses, minions, a balloon and a baby dragon out of each, the castle troops among them.
    wagon = next(d for d in r["deploys"] if d.get("troop") == "sky_wagon")
    assert wagon.get("carries") and info["sky_wagon"]["siege"] and info["sky_wagon"]["throws"] == 4
    assert [w[0] for w in info["sky_wagon"]["wagon"]] == ["minion", "balloon", "baby_dragon"]
    barrels = [(i, row) for i, f in enumerate(frames) for row in f.get("br", [])]
    assert len(barrels) >= 2 and all(row[0] == wagon["id"] for _, row in barrels)
    per = {name: n for name, n, _ in info["sky_wagon"]["wagon"]}
    for i, row in barrels:
        came = [m for m in r["summons"] if m["frame"] == i and m.get("by") == "sky_wagon" and not m.get("castle")]
        assert {m["troop"]: m["n"] for m in came} == per
    castle = sorted(m["troop"] for m in r["summons"] if m.get("castle"))
    assert castle == ["archer", "pekka"] and all(m["by"] == "sky_wagon" for m in r["summons"] if m.get("castle"))
    # Sneezy: comes down with the king and sneezes boogers (summons by her).
    sneezy = next(m for m in r["summons"] if m["troop"] == "sneezy")
    assert sneezy["by"] == "barbarian_king" and info["sneezy"]["pet"] == "sneezy" and info["sneezy"]["boogers"] == "booger"
    boogers = [m for m in r["summons"] if m["troop"] == "booger"]
    assert boogers and all(m["by"] == "sneezy" and m["from"] == sneezy["id"] for m in boogers)
    assert boogers[0]["frame"] - sneezy["frame"] == round(info["sneezy"]["booger_every"] / tick)
    # The heroic spell: the giants in it are heroic (not iced) for its time, and walk over standing walls.
    spell = next(s for s in r["spells"] if s["name"] == "heroic_spell")
    sp = S["spell_info"]["heroic_spell"]
    assert spell["effect"] == "heroic" and spell["duration"] == sp["duration"] > 0 and sp["reduction"] > 0 and sp["speed"] > 0
    heroic = [(i, t) for i, f in enumerate(frames) for t in f["tr"] if t[7] & FLAG_HEROIC]
    assert heroic and not any(t[7] & FLAG_ICED for f in frames for t in f["tr"])
    assert min(i for i, _ in heroic) == spell["frame"]
    assert max(i for i, _ in heroic) - spell["frame"] <= round(sp["duration"] / tick)
    walls, hp, over = {(b["x"], b["y"]): b["id"] for b in S["buildings"] if b["name"] == "wall"}, {}, 0
    for f in frames:
        hp.update(dict(f["b"]))
        over += sum(1 for t in f["tr"] if t[7] & FLAG_HEROIC and not t[7] & FLAG_FLYING
                    and hp.get(walls.get((int(t[2]), int(t[3])), -1), 0) > 0)
    assert over > 0
    # Optional keys: only written when there is something to say; packing keeps them.
    for key in TH17_KEYS:
        assert any(key in f for f in frames) and all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames
    # A town hall 16 replay has none of it.
    for key in TH17_KEYS:
        assert not any(key in f for f in th16_replay["frames"])
    assert not any(t[7] & (FLAG_BURNING | FLAG_HEROIC) for f in th16_replay["frames"] for t in f["tr"])
    assert not any(d[3] & (DEATH_SPLIT | DEATH_JOINED) for f in th16_replay["frames"] for d in f.get("dd", []))
    assert not any("artillery" in b or "bursts" in b for b in th16_replay["static"]["buildings"])

def test_th18_attack_records_the_logger_revenge_tower_super_wizard_tower_and_greedy_raven(th18_run, th17_replay):
    r, world = th18_run
    S, frames, info = r["static"], r["frames"], r["static"]["troop_info"]
    by_name = lambda name: [b for b in S["buildings"] if b["name"] == name]
    # The town hall is no defense at 18: the logger stands at it from the first frame.
    hall = by_name("town_hall")[0]
    assert hall["level"] == 18 and hall["guardian"] == "logger" and "weapon" not in hall and "artillery" not in hall
    logger = r["defenders"][0]
    assert logger["troop"] == "logger" and logger["frame"] == 0 and logger["home"] == hall["id"]
    lg = stats.troop("logger", stats.guardian_level_at_th("logger", 18))
    assert info["logger"]["guardian"] and info["logger"]["patrol"] == lg.patrol_radius
    assert info["logger"]["log"] == [lg.log_roll, lg.pushback] and info["logger"]["poison_share"] == 0.3
    assert not any("guardian" in b for b in S["buildings"] if b["name"] != "town_hall")
    # Every log the logger threw: where it landed, where it stopped (log_roll on, away from him), who it hit.
    logs = [(i, row) for i, f in enumerate(frames) for row in f.get("gl", [])]
    assert len(logs) == len(world.guardian_logs) >= 3
    for (i, row), item in zip(logs, world.guardian_logs):
        gid, x, y, ex, ey, *ids = row
        assert gid == logger["id"] and ids == list(item[2]) and ids
        assert math.hypot(ex - x, ey - y) == pytest.approx(lg.log_roll, abs=0.02)
        g = next(d for d in frames[i]["df"] if d[0] == gid)
        assert math.hypot(ex - g[2], ey - g[3]) > math.hypot(x - g[2], y - g[3])      # it rolls away from him
    # The revenge tower: no mode, its stages from the data, moves to a stage as buildings fall.
    rt = by_name("revenge_tower")[0]
    assert "mode" not in rt and "ricochet" not in rt and rt["stage_at"] == [5, 25, 50]
    s2 = stats.building("revenge_tower", 1, "stage_2")
    assert rt["stages"][1] == [s2.range, s2.attack_speed, s2.damage_per_hit, 2, s2.chain_distance, round(s2.chain_decay, 3)]
    assert rt["range"] == rt["stages"][0][0] > 0 and [s[3] for s in rt["stages"]] == [1, 2, 3]
    staged = [(i, row) for i, f in enumerate(frames) for row in f.get("rg", [])]
    assert [row for _, row in staged] == [[rt["id"], 1], [rt["id"], 2]]
    down, walls = [], {b["id"] for b in S["buildings"] if b["name"] == "wall"}
    hp = {}
    for i, f in enumerate(frames):
        hp.update(dict(f["b"]))
        down.append(sum(1 for k, h in hp.items() if h <= 0 and k not in walls))
    for (i, (_, k)) in staged:
        assert down[i - 1] < rt["stage_at"][k - 1] <= down[i]
    first = staged[0][0]
    assert not any(row[0] == rt["id"] for f in frames[:first] for row in f["fd"])        # asleep before its first stage
    assert any(row[0] == rt["id"] for f in frames[first:] for row in f["fd"])
    bounces = [(i, row) for i, f in enumerate(frames) for row in f.get("rc", []) if row[0] == rt["id"]]
    assert bounces and min(i for i, _ in bounces) >= staged[1][0]                          # bounces from stage 2
    # The super wizard tower: a bolt that chains, its target first, up to 15 more, all recorded.
    sw = by_name("super_wizard_tower")[0]
    assert sw["zap"] == [16, 4.0, 0.6] and "ricochet" not in sw
    zaps = [(i, row) for i, f in enumerate(frames) for row in f.get("zp", [])]
    assert len(zaps) == len(world.zaps) >= 3 and max(len(row) for _, row in zaps) > 2
    for (i, row), item in zip(zaps, world.zaps):
        assert row == [sw["id"], *item[2]] and len(row) <= 17
        assert all(d[1] == row[1] for d in frames[i]["fd"] if d[0] == sw["id"])               # its target first
    # The greedy raven: the king's pet; it goes for resource buildings near him.
    raven = next(m for m in r["summons"] if m["troop"] == "greedy_raven")
    assert raven["by"] == "barbarian_king" and info["greedy_raven"]["pet"] == "resources_near"
    assert info["greedy_raven"]["pet_radius"] == 7.0 and info["greedy_raven"]["flying"]
    for key in TH18_KEYS:
        assert any(key in f for f in frames) and all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames
    # A town hall 17 replay has none of it.
    for key in TH18_KEYS + TH19_KEYS:
        assert not any(key in f for f in th17_replay["frames"])
    assert not any(k in b for b in th17_replay["static"]["buildings"]
                   for k in ("guardian", "stage_at", "zap", "hall_troops", "spikes", "scatter_both"))


def test_th19_attack_records_town_hall_troops_the_smasher_on_his_shrine_spikes_and_the_firecracker(th19_run):
    r, world = th19_run
    S, frames, info, tick = r["static"], r["frames"], r["static"]["troop_info"], r["static"]["tick"]
    by_name = lambda name: next(b for b in S["buildings"] if b["name"] == name)
    hall, shrine = by_name("town_hall"), by_name("guardian_shrine")
    # The town hall's own troops: archers that come out four at a time, like clan castle troops.
    assert hall["level"] == 19 and "guardian" not in hall and hall["hall_troops"] == ["archer", 15, 4]
    assert [g[0] for g in hall["garrison"]] == ["archer"] * 15
    out = [d for d in r["defenders"] if d["home"] == hall["id"]]
    assert out and {d["troop"] for d in out} == {"archer"} and all(d["frame"] > 0 for d in out)
    by_frame = {}
    for d in out:
        by_frame[d["frame"]] = by_frame.get(d["frame"], 0) + 1
    assert max(by_frame.values()) == 4 and len(by_frame) >= 2
    # The smasher on the guardian shrine: enraged when the town hall falls, his rage left where he falls.
    assert shrine["guardian"] == "smasher" and shrine["category"] == "other"
    smasher = next(d for d in r["defenders"] if d["troop"] == "smasher")
    assert smasher["frame"] == 0 and smasher["home"] == shrine["id"]
    sm = stats.troop("smasher", stats.guardian_level_at_th("smasher", 19))
    assert info["smasher"]["both"] and info["smasher"]["hall_rage"] == [round(sm.hall_rage_speed, 3), round(sm.hall_rage_mult, 3)]
    assert info["smasher"]["death_rage"] == [sm.death_rage_radius, sm.death_rage_time, round(sm.death_rage_boost, 3)]
    fell = next(i for i, f in enumerate(frames) for b in f["b"] if b[0] == hall["id"] and b[1] == 0)
    rows = [(i, d) for i, f in enumerate(frames) for d in f.get("df", []) if d[0] == smasher["id"]]
    assert all(not d[6] & (FLAG_HASTED | 2) for i, d in rows if i < fell)
    assert all(d[6] & FLAG_HASTED and d[6] & 2 for i, d in rows if i >= fell)
    died = next(i for i, f in enumerate(frames) for d in f.get("dk", []) if d[0] == smasher["id"])
    assert died > fell
    # The spiky tower: never shoots, wakes when an attacker comes in range, answers hits with spikes.
    spiky = by_name("spiky_tower")
    st19 = stats.building("spiky_tower", 1)
    assert spiky["spikes"] == [round(st19.retaliate, 3), st19.spin_up]
    woke = next(i for i, f in enumerate(frames) if spiky["id"] in f.get("aw", []))
    spikes = [(i, row) for i, f in enumerate(frames) for row in f.get("sk", [])]
    assert len(spikes) == len(world.spikes) >= 3 and min(i for i, _ in spikes) >= woke
    for (i, row), item in zip(spikes, world.spikes):
        assert row == [spiky["id"], item[2], round(item[3], 1)]
        hit = [h for h in frames[i]["ft"] if h[0] == row[1]]
        assert hit and hit[0][1] == spiky["id"]                         # the unit's own hit on the tower
    assert not any(row[0] == spiky["id"] for f in frames for row in f["fd"])
    # The firecracker tower: a scattershot cone that reaches both layers.
    fc = by_name("firecracker_tower")
    assert fc["scatter"] == [90.0, 1.0, 5.0] and fc["scatter_both"] is True
    assert any(p[5] == "firecracker_tower" for f in frames for p in f.get("pj", []) if len(p) > 5)
    for key in TH19_KEYS:
        assert any(key in f for f in frames) and all(key not in f or f[key] for f in frames)
    assert unpack_replay(json.loads(json.dumps(pack_replay(r))))["frames"] == frames


def test_barrels_name_the_siege_machine_that_threw_them(th17_replay, th16_replay):
    for replay, siege in ((th17_replay, "sky_wagon"), (th16_replay, "troop_launcher")):
        rows = [row for f in replay["frames"] for row in f.get("br", [])]
        assert rows and all(len(row) == 4 and row[3] == siege for row in rows)


def test_old_replays_keep_playing_without_the_town_hall_12_keys(th11_replay, th12_replay):
    """Nothing a town hall 12 replay adds is required: the keys are optional."""
    for key in ("aw", "eb", "wt", "og", "sb"):
        assert all(key not in f or f[key] for f in th12_replay["frames"])   # written only when there is something
    assert "castle_troops" not in th11_replay["static"]
    assert not any("castle" in m for m in th11_replay.get("summons", []))


def test_recorder_counts_every_shot_of_a_period_that_is_not_a_whole_number_of_ticks():
    """The sim carries the part of a tick left over into the next cooldown, so
    the cooldown after a shot is not always the attack period: a shot is when
    the cooldown goes up."""
    st = SimpleNamespace(name="x_bow", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=0.25)
    troop = SimpleNamespace(id=0, x=10.0, y=10.0, hp=5.0, stats=SimpleNamespace(name="barbarian", hp=5.0),
                            target=None, cooldown=0.0, blocking_wall=None, alive=True)
    xbow = SimpleNamespace(id=0, x=20, y=20, hp=100.0, stats=st, target=troop, cooldown=0.25, alive=True)
    world = SimpleNamespace(buildings=[xbow], troops=[troop], time=0.1, destruction=0.0, stars=0)
    rec = Recorder(world, ["barbarian"])
    for k, cd in enumerate([0.25, 0.15, 0.05, 0.20, 0.10, 0.25, 0.15, 0.05, 0.20]):
        world.time, xbow.cooldown = 0.1 * (k + 1), cd
        rec(world)
    assert [k for k, f in enumerate(rec.frames) if f["fd"]] == [0, 3, 5, 8]


def test_recorder_reads_projectiles_when_the_world_has_them():
    """world.projectiles is optional: recorded per frame when present, absent otherwise."""
    stats_ = SimpleNamespace(name="mortar", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=5.0,
                             splash_radius=1.5)
    troop = SimpleNamespace(id=0, x=10.0, y=10.0, hp=5.0, stats=SimpleNamespace(name="barbarian", hp=5.0),
                            target=None, cooldown=0.0, blocking_wall=None, alive=True)
    mortar = SimpleNamespace(id=0, x=20, y=20, hp=100.0, stats=stats_, target=troop, cooldown=5.0, alive=True)
    shell = SimpleNamespace(x=20.5, y=20.5, target_x=10.0, target_y=10.0, kind="mortar", splash=1.5)
    world = SimpleNamespace(buildings=[mortar], troops=[troop], time=0.1, destruction=0.0, stars=0, projectiles=[shell])

    rec = Recorder(world, ["barbarian"])
    rec(world)
    assert rec.frames[0]["pj"] == [[0, 20.5, 20.5, 10.0, 10.0, "mortar", 1.5]]
    assert rec.frames[0]["fd"] == [[0, 0, 10.0, 10.0]]   # the "fired this tick" event is still there
    # The same shot a tick later keeps its id; a new one gets the next id, with its start when the sim gives it.
    shell.x, shell.y, world.time, mortar.cooldown = 19.0, 19.0, 0.2, 4.9
    arrow = SimpleNamespace(x=5.0, y=5.5, target_x=10.0, target_y=10.0, kind="archer_tower", splash=0, sx=4.0, sy=5.0)
    world.projectiles = [shell, arrow]
    rec(world)
    assert rec.frames[1]["pj"] == [[0, 19.0, 19.0, 10.0, 10.0, "mortar", 1.5],
                                   [1, 5.0, 5.5, 10.0, 10.0, "archer_tower", 0.0, 4.0, 5.0]]
    # Landed: gone from the list, and an empty list leaves no key behind.
    world.projectiles, world.time = [], 0.3
    rec(world)
    assert "pj" not in rec.frames[2]
    replay = rec.replay("shots")
    assert replay["static"]["projectiles"] is True
    assert json.loads(json.dumps(replay)) == replay

    # A world without the attribute: no "pj" anywhere, and the replay does not claim to have them.
    del world.projectiles
    plain = Recorder(world, ["barbarian"])
    plain(world)
    assert "pj" not in plain.frames[0] and "projectiles" not in plain.replay("none")["static"]


def test_recorder_notes_a_stun_it_can_see():
    st = SimpleNamespace(name="cannon", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=1.0)
    cannon = SimpleNamespace(id=0, x=3, y=4, hp=100.0, stats=st, target=None, cooldown=0.0, alive=True, stun=1.26)
    world = SimpleNamespace(buildings=[cannon], troops=[], time=0.0, destruction=0.0, stars=0)
    rec = Recorder(world, [])
    rec(world)
    cannon.stun = 0.0
    rec(world)
    assert rec.frames[0]["bs"] == [[0, 1.26]] and "bs" not in rec.frames[1]


# ---------------------------------------------------------------- viewer

def test_write_viewer_embeds_the_data_and_the_shared_code(replay, tmp_path):
    out = write_viewer([replay], tmp_path / "sub" / "replay.html")
    html = out.read_text()
    assert DATA_PLACEHOLDER not in html
    assert "__INLINE" not in html and "__REPLAY_DATA__" not in html
    # The page carries the replay packed; unpacked it is the replay, to the last number.
    (embedded,) = _embedded(html, "REPLAYS")
    assert embedded["packed"] == 1 and unpack_replay(embedded) == json.loads(json.dumps(replay))
    # The drawing code is inlined, not referenced: one file, no network.
    assert "function drawBuilding(" in html and "function genericBuilding(" in html
    assert not re.search(r"<script[^>]*\bsrc=", html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html)


def test_viewer_data_cannot_close_the_script_element(replay, tmp_path):
    nasty = dict(replay, label="</script><script>alert(1)</script>")
    html = write_viewer([nasty], tmp_path / "r.html").read_text()
    assert html.count("</script>") == 3  # shared drawing code, replay logic, the page script
    assert _embedded(html, "REPLAYS")[0]["label"] == nasty["label"]


# ---------------------------------------------------------------- editor

def _catalog_names() -> list[str]:
    return list(stats._load("buildings.toml").keys()) if hasattr(stats, "_load") else web._building_names()


def test_editor_build_contains_every_building_in_the_catalog(tmp_path):
    out = _script_module("editor").main(["--out", str(tmp_path / "editor.html"), "--no-open"])
    html = out.read_text()
    assert "__INLINE" not in html and "__EDITOR_DATA__" not in html
    data = _embedded(html, "DATA")
    by_name = {b["name"]: b for b in data["catalog"]}
    names = _catalog_names()
    assert names and set(by_name) == set(names)
    for name in names:
        st = stats.building(name)
        assert by_name[name] == {"name": name, "size": st.size, "category": st.category,
                                 "max_level": stats.max_level("building", name)}
    assert data["map_size"] == 44 and data["layout"] is None
    # Self-contained: shared drawing + logic code inlined, nothing fetched.
    assert "function drawBuilding(" in html and "function validateLayout(" in html
    assert not re.search(r"<script[^>]*\bsrc=", html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html)


def test_editor_embeds_the_layout_passed_on_the_command_line(tmp_path):
    layout = [{"name": "town_hall", "x": 20, "y": 20, "level": 3},
              {"name": "cannon", "x": 10, "y": 12, "level": 2},
              {"name": "wall", "x": 5, "y": 5}]
    src = tmp_path / "my_base.json"
    src.write_text(json.dumps(layout))
    out = _script_module("editor").main(["--layout", str(src), "--out", str(tmp_path / "e.html"), "--no-open"])
    data = _embedded(out.read_text(), "DATA")
    assert data["layout"] == [*layout[:2], {"name": "wall", "x": 5, "y": 5, "level": 1}]
    assert data["layout_name"] == "my_base.json" and data["build"]

    # A screenshot label works too: its layout is what gets embedded.
    label = tmp_path / "shot.json"
    label.write_text(json.dumps({"image": "shot.png", "corners": {}, "layout": layout[:1]}))
    out = _script_module("editor").main(["--layout", str(label), "--out", str(tmp_path / "e2.html"), "--no-open"])
    assert _embedded(out.read_text(), "DATA")["layout"] == layout[:1]


# A layout that uses the two optional keys every way the simulator reads them.
OPTIONS_LAYOUT = [
    {"name": "town_hall", "x": 20, "y": 20, "level": 7},
    {"name": "air_sweeper", "x": 26, "y": 20, "level": 2, "facing": 6},
    {"name": "clan_castle", "x": 14, "y": 20, "level": 3,
     "troops": ["archer", ["wizard", 3], {"name": "giant", "level": 2}]},
    {"name": "hero_hall", "x": 20, "y": 26, "level": 1, "troops": []},     # no defending heroes
    {"name": "giant_bomb", "x": 30, "y": 30, "level": 2},
]


def test_editor_keeps_facing_and_troops_of_an_embedded_layout(tmp_path):
    editor = _script_module("editor")
    src = tmp_path / "options.json"
    src.write_text(json.dumps(OPTIONS_LAYOUT))
    out = editor.main(["--layout", str(src), "--out", str(tmp_path / "e.html"), "--no-open"])
    assert _embedded(out.read_text(), "DATA")["layout"] == OPTIONS_LAYOUT
    # Placements go through the same way; unset options leave no key behind,
    # an empty hero hall list (no heroes) is not the same as an unset one.
    placements = [Placement("air_sweeper", 1, 2, 2, facing=3), Placement("air_sweeper", 5, 2, 2),
                  Placement("clan_castle", 9, 2, 3, troops=[("archer", 4)]), Placement("hero_hall", 14, 2, 1, troops=[])]
    assert web.editor_data(placements)["layout"] == [
        {"name": "air_sweeper", "x": 1, "y": 2, "level": 2, "facing": 3},
        {"name": "air_sweeper", "x": 5, "y": 2, "level": 2},
        {"name": "clan_castle", "x": 9, "y": 2, "level": 3, "troops": [["archer", 4]]},
        {"name": "hero_hall", "x": 14, "y": 2, "level": 1, "troops": []}]
    # The simulator reads the embedded layout the way it reads the file.
    World([Placement(**d) for d in web.editor_data(OPTIONS_LAYOUT)["layout"]], {})

    for bad, message in (({"facing": "east"}, "facing"), ({"facing": 1.5}, "facing"), ({"troops": "archer"}, "troops")):
        src.write_text(json.dumps([dict(OPTIONS_LAYOUT[1], **bad)]))
        with pytest.raises(SystemExit, match=message):
            editor.main(["--layout", str(src), "--out", str(tmp_path / "bad.html"), "--no-open"])


@pytest.mark.parametrize("base", ["th6_spread", "th7_compartment", "th7_funnel", "th8_compartment", "th9_compartment",
                                  "th9_funnel", *sorted(p.stem for p in (ROOT / "bases").glob("th1[0-3]_*.json"))])
def test_editor_script_embeds_the_town_hall_6_to_13_bases(base, tmp_path):
    path = ROOT / "bases" / f"{base}.json"
    out = _script_module("editor").main(["--layout", str(path), "--out", str(tmp_path / "e.html"), "--no-open"])
    data = _embedded(out.read_text(), "DATA")
    assert data["layout"] == json.loads(path.read_text()) and data["layout_name"] == f"{base}.json"
    sizes = {b["name"]: b["size"] for b in data["catalog"]}
    assert {d["name"] for d in data["layout"]} <= set(sizes) and sizes["giant_bomb"] == 2


def test_editor_uses_building_caps_when_the_layouts_module_has_them(monkeypatch):
    fake = types.ModuleType("clashrl.layouts")
    fake.building_caps = lambda th: {"town_hall": 1, "cannon": th + 1}
    monkeypatch.setitem(sys.modules, "clashrl.layouts", fake)
    caps = web.editor_data()["caps"]
    assert caps["1"] == {"town_hall": 1, "cannon": 2}
    assert caps["3"]["cannon"] == 4

    broken = types.ModuleType("clashrl.layouts")  # no building_caps: the editor works without caps
    monkeypatch.setitem(sys.modules, "clashrl.layouts", broken)
    assert web.editor_data()["caps"] is None


def test_editor_data_comes_from_the_real_layouts_module():
    data = web.editor_data()
    assert data["ths"] == layouts.supported_ths()
    for th in data["ths"]:
        assert data["caps"][str(th)] == layouts.building_caps(th)
        for name in _catalog_names():
            assert data["levels"][str(th)][name] == layouts.max_building_level(name, th)
    # Traps are ordinary catalog entries: category "trap", capped per town hall,
    # with the size the sim gives them (the giant bomb is 2x2, the rest one tile).
    traps = {b["name"]: b for b in data["catalog"] if b["category"] == "trap"}
    assert set(traps) == set(stats.trap_names())
    assert all(b["size"] == stats.building(n).size for n, b in traps.items())
    assert data["caps"]["5"]["air_bomb"] == stats.trap_counts(5)["air_bomb"] and data["caps"]["2"]["bomb"] == 0
    assert not set(data["real_sizes"]) & set(_catalog_names())
    json.dumps(data)


def test_editor_offers_what_town_hall_6_and_7_add():
    data = web.editor_data()
    # Every level bases can be built for, read from the layouts module (nothing is listed in the page).
    assert data["ths"] == layouts.supported_ths() and {6, 7} <= set(data["ths"])
    assert "range(1, 6)" not in Path(web.__file__).read_text()
    template = web.EDITOR_TEMPLATE.read_text()
    assert not re.search(r"TH[1-9]\b|\[1, 2, 3", template)
    sizes = {b["name"]: b["size"] for b in data["catalog"]}
    for name in ("air_sweeper", "hidden_tesla", "dark_elixir_drill", "dark_elixir_storage", "dark_barracks",
                 "giant_bomb", "seeking_air_mine"):
        assert sizes[name] == stats.building(name).size
        first = next(th for th in data["ths"] if data["caps"][str(th)].get(name, 0) > 0)
        assert first >= 6 and data["levels"][str(first)][name] >= 1 and data["caps"][str(first - 1)].get(name, 0) == 0
    assert sizes["giant_bomb"] == 2

    # What the facing and troops controls need, all from the stats tables.
    opts = data["options"]
    sweeper = stats.building("air_sweeper")
    assert opts["sweepers"]["air_sweeper"] == {"range": sweeper.range, "min_range": sweeper.min_range, "cone": sweeper.cone}
    assert set(opts["sweepers"]) <= {"air_sweeper", "firespitter"}        # a firespitter has a facing too (town hall 17)
    assert opts["holders"] == {"clan_castle": "troops", "hero_hall": "heroes"}
    assert opts["capacity"]["clan_castle"] == [stats.building("clan_castle", lv).capacity
                                               for lv in range(1, stats.max_level("building", "clan_castle") + 1)]
    assert list(opts["units"]) == stats.troop_names()
    for name, unit in opts["units"].items():
        st = stats.troop(name)
        assert unit == {"housing": st.housing, "max_level": stats.max_level("troop", name), "hero": st.hero,
                        "defends": not st.suicide and st.dps > 0}
    assert opts["units"]["barbarian_king"]["hero"] and not opts["units"]["wall_breaker"]["defends"]
    for th in data["caps"]:
        assert opts["guards"][th] == [n for n in stats.hero_names() if stats.hero_defends(n, int(th))]
    assert opts["guards"]["7"] == ["barbarian_king"] and opts["guards"]["5"] == []


def test_editor_offers_what_town_hall_8_and_9_add():
    data = web.editor_data()
    assert {8, 9} <= set(data["ths"])
    for th in (8, 9):
        assert data["caps"][str(th)] == layouts.building_caps(th)
    assert data["caps"]["9"]["x_bow"] >= 1 and data["caps"]["8"].get("x_bow", 0) == 0
    sizes = {b["name"]: b["size"] for b in data["catalog"]}
    for name in ("x_bow", "bomb_tower", "helper_hut", "dark_spell_factory", "skeleton_trap"):
        assert sizes[name] == stats.building(name).size
    assert data["levels"]["9"]["hero_hall"] == 3
    opts = data["options"]
    xbow = stats.building("x_bow")
    assert opts["modes"]["x_bow"] == {
        "modes": list(xbow.modes), "default": xbow.mode,
        "ranges": {m: stats.building("x_bow", 1, m).range for m in xbow.modes},
        "air": {m: stats.building("x_bow", 1, m).hits_air for m in xbow.modes}}
    assert opts["modes"]["skeleton_trap"]["modes"] == ["ground", "air"]
    # Every building with modes in the simulator is offered (more come with later town halls).
    assert {"x_bow", "skeleton_trap"} <= set(opts["modes"])
    assert opts["slots"] == {"hero_hall": [stats.building("hero_hall", lv).slots
                                           for lv in range(1, stats.max_level("building", "hero_hall") + 1)]}
    assert opts["slots"]["hero_hall"][2] == 2
    # The heroes that may defend a town hall 9 base (the hall picks up to its slots of them).
    assert opts["guards"]["9"] == [n for n in stats.hero_names() if stats.hero_defends(n, 9)]
    assert {"archer_queen", "minion_prince"} <= set(opts["guards"]["9"])
    # The page names the heroes an empty hero hall gets: as many of those as the hall has slots at the town hall.
    for th in data["ths"]:
        top = data["levels"][str(th)].get("hero_hall", 0)
        if top and hasattr(stats, "default_guards"):
            assert opts["guards"][str(th)][:max(1, opts["slots"]["hero_hall"][top - 1])] == stats.default_guards(th), th
    assert opts["units"]["minion_prince"]["hero"] and opts["units"]["archer_queen"]["hero"]


def test_editor_offers_what_town_hall_10_adds():
    data = web.editor_data()
    assert 10 in data["ths"] and data["caps"]["10"] == layouts.building_caps(10)
    assert data["caps"]["10"]["inferno_tower"] >= 1 and data["caps"]["9"].get("inferno_tower", 0) == 0
    assert data["caps"]["10"]["bob_hut"] >= 1
    sizes = {b["name"]: b["size"] for b in data["catalog"]}
    for name in ("inferno_tower", "bob_hut"):
        assert sizes[name] == stats.building(name).size
        assert data["levels"]["10"][name] == layouts.max_building_level(name, 10) >= 1
    inferno = stats.building("inferno_tower")
    assert data["options"]["modes"]["inferno_tower"] == {
        "modes": list(inferno.modes), "default": inferno.mode,
        "ranges": {m: stats.building("inferno_tower", 1, m).range for m in inferno.modes},
        "air": {m: stats.building("inferno_tower", 1, m).hits_air for m in inferno.modes}}
    assert set(data["options"]["modes"]["inferno_tower"]["modes"]) == {"single", "multi"}
    # The page has art for both (it does not fall back to a plain box).
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  inferno_tower\(b, ctx\) \{", art, re.M) and re.search(r"^  bob_hut\(b\) \{", art, re.M)


def test_editor_offers_what_town_hall_11_adds():
    data = web.editor_data()
    caps = layouts.building_caps(11)
    assert 11 in data["ths"] and data["caps"]["11"] == caps
    assert caps["hero_banner"] == 3 and caps["eagle_artillery"] == caps["crafting_station"] == caps["tornado_trap"] == 1
    assert all(data["caps"]["10"].get(n, 0) == 0 for n in ("eagle_artillery", "crafting_station", "tornado_trap"))
    catalog = {b["name"]: b for b in data["catalog"]}
    for name in ("eagle_artillery", "crafting_station", "tornado_trap", "hero_banner"):
        assert catalog[name]["size"] == stats.building(name).size
        assert catalog[name]["category"] == stats.building(name).category
        assert data["levels"]["11"][name] == layouts.max_building_level(name, 11) >= 1
    assert catalog["hero_banner"]["category"] == "banner" and catalog["tornado_trap"]["category"] == "trap"
    # The Warden can stand in a hero hall at town hall 11.
    assert "grand_warden" in data["options"]["guards"]["11"]
    # The page has art for all four, and puts the banners with the other groups of the palette.
    art = (web.WEB_DIR / "iso.js").read_text()
    for name in ("eagle_artillery", "crafting_station", "tornado_trap", "hero_banner"):
        assert re.search(rf"^  {name}\(b(, ctx)?\) \{{", art, re.M), name
    page = (ROOT / "src" / "clashrl" / "editor.html").read_text()
    assert re.search(r'^const CATEGORY_ORDER = \[.*"banner".*\];$', page, re.M)
    assert "function bannerHeroes(" in page


def test_editor_offers_what_town_hall_12_adds():
    data = web.editor_data()
    caps = layouts.building_caps(12)
    assert 12 in data["ths"] and data["caps"]["12"] == caps     # read from clashrl.layouts when the page is built
    assert caps["workshop"] == 1 and caps["hero_banner"] == 3 and data["caps"]["11"].get("workshop", 0) == 0
    catalog = {b["name"]: b for b in data["catalog"]}
    assert catalog["workshop"]["size"] == stats.building("workshop").size
    assert catalog["workshop"]["category"] == stats.building("workshop").category
    assert data["levels"]["12"]["workshop"] == layouts.max_building_level("workshop", 12) >= 1
    assert catalog["town_hall"]["max_level"] >= 12
    assert "minion_prince" in data["options"]["guards"]["12"]
    # Art for the workshop, and the town hall at 12 with its weapon (the palette's icon follows the level).
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  workshop\(b(, ctx)?\) \{", art, re.M)
    assert re.search(r"^  town_hall\(b, ctx\) \{\n(    if .*\n)*    if \(hasWeapon\(b\)\)", art, re.M)
    assert re.search(r"^const hasWeapon = \(b\) => .*b\.level >= 12", art, re.M)
    page = (ROOT / "src" / "clashrl" / "editor.html").read_text()
    assert "function refreshHallIcon(" in page and "level: it.level" in page


def test_editor_offers_what_town_hall_13_adds():
    data = web.editor_data()
    caps = layouts.building_caps(13)
    assert 13 in data["ths"] and data["caps"]["13"] == caps     # read from clashrl.layouts when the page is built
    assert caps["scattershot"] >= 1 and caps["hero_banner"] == 4 and data["caps"]["12"].get("scattershot", 0) == 0
    catalog = {b["name"]: b for b in data["catalog"]}
    assert catalog["scattershot"]["size"] == stats.building("scattershot").size == 3
    assert catalog["scattershot"]["category"] == "defense"
    assert data["levels"]["13"]["scattershot"] == layouts.max_building_level("scattershot", 13) >= 1
    assert data["levels"]["13"]["town_hall"] == 13 and catalog["town_hall"]["max_level"] >= 13
    assert "royal_champion" in data["options"]["guards"]["13"]
    # Art for the scattershot, and the town hall at 13 with the Giga Inferno (the palette's icon follows the level).
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  scattershot\(b, ctx\) \{", art, re.M)
    assert re.search(r"^  town_hall\(b, ctx\) \{\n(    if .*\n)*    if \(hasInferno\(b\)\) \{ gigaInfernoHall", art, re.M)
    assert re.search(r"^const hasInferno = \(b\) => hasWeapon\(b\) && \(b\.level >= 13", art, re.M)
    for name in ("dragon_rider", "apprentice_warden", "royal_champion", "siege_barracks", "log_launcher", "recall_spell"):
        assert re.search(rf"^  {name}\(px, py, u\) \{{", art, re.M), name


def test_editor_offers_what_town_hall_14_adds():
    data = web.editor_data()
    caps = layouts.building_caps(14)
    assert 14 in data["ths"] and data["caps"]["14"] == caps
    assert caps["pet_house"] == 1 and data["caps"]["13"].get("pet_house", 0) == 0 and caps["builder_hut"] == 5
    catalog = {b["name"]: b for b in data["catalog"]}
    assert catalog["pet_house"]["size"] == stats.building("pet_house").size == 3
    assert data["levels"]["14"]["builder_hut"] == layouts.max_building_level("builder_hut", 14) == 4
    assert data["levels"]["13"]["builder_hut"] == 1 and data["levels"]["14"]["pet_house"] >= 1
    assert data["levels"]["14"]["town_hall"] == 14 and catalog["town_hall"]["max_level"] >= 14
    # Art: the pet house, the armed builder's hut (from level 2: the palette's icon follows the level),
    # the new units and pets, and the ice block spell.
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  pet_house\(b\) \{", art, re.M)
    assert re.search(r"^  builder_hut\(b, ctx\) \{[^}]*if \(!\(b\.level >= 2\)\)", art, re.M)
    for name in ("electro_titan", "druid", "bear", "flame_flinger", "mighty_yak", "unicorn", "electro_owl", "lassi",
                 "ice_block_spell"):
        assert re.search(rf"^  {name}\(px, py, u\) \{{", art, re.M), name
    editor = (web.WEB_DIR.parent / "editor.html").read_text()
    assert 'const LEVEL_ICONS = ["town_hall", "builder_hut"];' in editor


def test_editor_offers_what_town_hall_15_adds():
    data = web.editor_data()
    caps = layouts.building_caps(15)
    assert 15 in data["ths"] and data["caps"]["15"] == caps
    assert caps["monolith"] == 1 and caps["spell_tower"] == 2
    assert data["caps"]["14"].get("monolith", 0) == data["caps"]["14"].get("spell_tower", 0) == 0
    catalog = {b["name"]: b for b in data["catalog"]}
    for name in ("monolith", "spell_tower"):
        assert catalog[name]["size"] == stats.building(name).size
        assert data["levels"]["15"][name] == layouts.max_building_level(name, 15) >= 2
    assert data["levels"]["15"]["town_hall"] == 15
    # A spell tower's mode picker: its three spells, the level each needs, ranges at that level; the
    # simulator refuses a spell below its level the way the page does.
    tower = data["options"]["modes"]["spell_tower"]
    assert tower["modes"] == list(stats.building("spell_tower").modes) == ["rage", "poison", "invisibility"]
    assert tower["default"] == "rage" and tower["from"] == {"rage": 1, "poison": 2, "invisibility": 3}
    for mode, lv in tower["from"].items():
        assert tower["ranges"][mode] == stats.building("spell_tower", lv, mode).range
        if lv > 1:
            with pytest.raises(ValueError):
                stats.building("spell_tower", lv - 1, mode)
    # Buildings whose modes all come at level 1 have no "from".
    assert all("from" not in data["options"]["modes"][n] for n in ("x_bow", "inferno_tower", "skeleton_trap"))
    # Art: the monolith, the spell tower (its orb takes its spell), the new units, pets and spells.
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  monolith\(b, ctx\) \{", art, re.M) and re.search(r"^  spell_tower\(b, ctx\) \{", art, re.M)
    assert set(re.search(r"const SPELL_TOWER_ORBS = \{([^}]*)\}", art).group(1).split()) >= {"rage:", "poison:", "invisibility:"}
    for name in ("root_rider", "furnace", "firemite", "battle_drill", "dragon_duke", "frosty", "diggy", "poison_lizard",
                 "phoenix", "phoenix_egg", "revive_spell", "angry_spell"):
        assert re.search(rf"^  {name}\(px, py, u\) \{{", art, re.M), name
    # The help names every building with a mode (from the options) and the mode picker greys out a spell the level lacks.
    editor = (web.WEB_DIR.parent / "editor.html").read_text()
    assert 'id="help-modes"' in editor and "a spell tower" in editor and "modes.from" in editor


def test_editor_offers_what_town_hall_16_adds():
    data = web.editor_data()
    caps = layouts.building_caps(16)
    assert 16 in data["ths"] and data["caps"]["16"] == caps
    assert caps["ricochet_cannon"] == caps["multi_archer_tower"] == 2
    assert data["caps"]["15"].get("ricochet_cannon", 0) == data["caps"]["15"].get("multi_archer_tower", 0) == 0
    # Cannons and archer towers merge into them: fewer of each at 16.
    assert caps["cannon"] < data["caps"]["15"]["cannon"] and caps["archer_tower"] < data["caps"]["15"]["archer_tower"]
    catalog = {b["name"]: b for b in data["catalog"]}
    for name in ("ricochet_cannon", "multi_archer_tower"):
        assert catalog[name]["size"] == stats.building(name).size == 3 and catalog[name]["category"] == "defense"
        assert data["levels"]["16"][name] == layouts.max_building_level(name, 16) >= 1
        assert name not in data["options"]["modes"]          # neither has modes
    assert data["levels"]["16"]["town_hall"] == 16
    # Art: both defenses (the tower's archers take their targets), the level 16 hall, the new units, pets and spell.
    art = (web.WEB_DIR / "iso.js").read_text()
    assert re.search(r"^  ricochet_cannon\(b, ctx\) \{", art, re.M) and re.search(r"^  multi_archer_tower\(b, ctx\) \{", art, re.M)
    assert "ctx.aims" in art and "v16 = (b.level || 0) >= 16" in art
    for name in ("thrower", "ruin_witch", "ruin_knight", "troop_launcher", "totem", "spirit_fox", "angry_jelly", "totem_spell"):
        assert re.search(rf"^  {name}\(px, py, u\) \{{", art, re.M), name
    for name in ("ricochet_cannon", "multi_archer_tower"):
        assert re.search(rf"\b{name}: [0-9.]+", art.split("const TOPZ")[1].split("};")[0]), name
        assert re.search(rf"\b{name}: [0-9.]+", art.split("const MUZZLE_Z")[1].split("};")[0]), name

def test_editor_offers_what_town_hall_17_adds():
    data = web.editor_data()
    caps = layouts.building_caps(17)
    assert 17 in data["ths"] and data["caps"]["17"] == caps
    assert caps["multi_gear_tower"] == 1 and caps["firespitter"] == 2 and caps["giga_bomb"] == 1
    for name in ("multi_gear_tower", "firespitter", "giga_bomb"):
        assert data["caps"]["16"].get(name, 0) == 0
        assert data["levels"]["17"][name] == layouts.max_building_level(name, 17) >= 1
    catalog = {b["name"]: b for b in data["catalog"]}
    assert catalog["multi_gear_tower"]["size"] == catalog["firespitter"]["size"] == 3 and catalog["giga_bomb"]["size"] == 2
    assert catalog["giga_bomb"]["category"] == "trap"
    assert data["levels"]["17"]["town_hall"] == 17
    # The multi-gear tower's mode picker, the firespitter's facing (90 degree steps, its arc as the cone).
    gear = data["options"]["modes"]["multi_gear_tower"]
    assert gear["modes"] == ["long_range", "fast_attack"] and gear["default"] == "long_range"
    assert gear["ranges"] == {m: stats.building("multi_gear_tower", 1, m).range for m in gear["modes"]}
    spit = data["options"]["sweepers"]["firespitter"]
    assert spit == {"range": stats.building("firespitter").range, "min_range": stats.building("firespitter").min_range,
                    "cone": stats.building("firespitter").arc, "step": 2, "fire": True}
    assert "firespitter" not in data["options"]["modes"] and "giga_bomb" not in data["options"]["modes"]
    assert "facingStep" in (web.WEB_DIR.parent / "editor.html").read_text()
    # Art: the level 17 hall, the new defenses and trap, the new units, pet and spell.
    art = (web.WEB_DIR / "iso.js").read_text()
    for name in ("multi_gear_tower", "firespitter", "giga_bomb"):
        assert re.search(rf"^  {name}\(b, ctx\) \{{", art, re.M), name
    assert "function infernoArtilleryHall(b, ctx)" in art and "if (hasArtillery(b)) { infernoArtilleryHall" in art
    for name in ("meteor_golem", "meteormite", "sky_wagon", "sneezy", "booger", "heroic_spell"):
        assert re.search(rf"^  {name}\(px, py, u\) \{{", art, re.M), name
    for name in ("multi_gear_tower", "firespitter"):
        assert re.search(rf"\b{name}: [0-9.]+", art.split("const TOPZ")[1].split("};")[0]), name
        assert re.search(rf"\b{name}: [0-9.]+", art.split("const MUZZLE_Z")[1].split("};")[0]), name


def test_simulator_refuses_every_banner_overlap():
    """A hero banner on a building, on a trap or on another banner is refused
    by both validators. The World refuses one that lands on a building placed
    before it; these it builds (World._add_banner / _add_trap)."""
    base = [Placement("town_hall", 20, 20, 11), Placement("cannon", 10, 10, 10)]
    banner = lambda x, y: Placement("hero_banner", x, y, 1)
    with pytest.raises(ValueError):
        World([*base, banner(10, 10)], {})                                  # after the cannon: refused
    for layout in ([banner(10, 10), *base],                                 # before the cannon
                   [*base, banner(30, 30), banner(31, 31)],                 # two banners on each other
                   [*base, banner(30, 30), Placement("bomb", 30, 30, 1)]):  # a trap on a banner
        names = [{"name": p.name, "x": p.x, "y": p.y, "level": p.level} for p in layout]
        assert any("overlaps" in m for m in layouts.validate_layout(names, None))
        with pytest.raises(ValueError):
            World(layout, {})


def test_editor_options_survive_a_simulator_without_them(monkeypatch):
    """The option tables are read defensively: a stats module that lacks a
    feature leaves that table empty instead of breaking the build."""
    monkeypatch.delattr(stats, "hero_defends")
    monkeypatch.delattr(stats, "troop_names")
    opts = web.placement_options()
    assert opts["guards"] == {} and opts["units"] == {}
    assert opts["sweepers"] and opts["holders"]


# ---------------------------------------------------------------- the pages' JavaScript

LOGIC_CHECK = r"""
const L = require(process.argv[2]);
const assert = require("node:assert");
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, a + " vs " + b);
// The corner example from PLAN.md: tile corners (0,0), (44,0), (44,44), (0,44).
const corners = { top: [960, 80], right: [1790, 540], bottom: [960, 1000], left: [130, 540] };
const H = L.mapHomography(corners, 44), Hi = L.invertH(H);
[[0, 0, "top"], [44, 0, "right"], [44, 44, "bottom"], [0, 44, "left"]].forEach(([x, y, k]) => {
  const p = L.applyH(H, x, y); close(p[0], corners[k][0]); close(p[1], corners[k][1]);
});
let p = L.applyH(H, 22, 22); close(p[0], 960); close(p[1], 540);
p = L.applyH(Hi, 960, 540); close(p[0], 22); close(p[1], 22);
const H2 = L.mapHomography({ top: [900, 100], right: [1700, 500], bottom: [1000, 1050], left: [100, 600] }, 44);
const q = L.applyH(L.invertH(H2), ...L.applyH(H2, 7.5, 31.25)); close(q[0], 7.5); close(q[1], 31.25);
assert.strictEqual(L.mapHomography({ top: [0, 0], right: [1, 1], bottom: [2, 2], left: [3, 3] }, 44), null);

const cat = { town_hall: { size: 4, category: "town_hall", max_level: 5 }, cannon: { size: 3, category: "defense", max_level: 5 },
  bomb: { size: 1, category: "trap", max_level: 3 }, giant_bomb: { size: 2, category: "trap", max_level: 2 },
  air_sweeper: { size: 2, category: "defense", max_level: 3 }, clan_castle: { size: 3, category: "other", max_level: 3 },
  hero_hall: { size: 4, category: "other", max_level: 1 }, wall: { size: 1, category: "wall", max_level: 7 } };
const rules = { caps: { 3: { town_hall: 1, cannon: 2, bomb: 2, x_bow: 0, giant_bomb: 2, air_sweeper: 2, clan_castle: 2, hero_hall: 1, wall: 50 } },
  levels: { 3: { cannon: 4, bomb: 2 } }, sizes: { x_bow: 3 } };
const kinds = (items, extra) => L.validateLayout(items, cat, 44, Object.assign({}, rules, extra)).issues.map((i) => i.kind).sort().join(",");
const th = { name: "town_hall", x: 20, y: 20, level: 3 };
const cannon = (x, y, level = 1) => ({ name: "cannon", x, y, level });
assert.strictEqual(kinds([th, cannon(24, 20)]), "");
assert.strictEqual(kinds([th, cannon(23, 20)]), "overlap");
assert.strictEqual(kinds([th, cannon(42, 0)]), "bounds");
assert.strictEqual(kinds([th, cannon(0, 0, 5)]), "level_th");
assert.strictEqual(kinds([th, cannon(0, 0, 6)]), "level_sim,level_th");
assert.strictEqual(kinds([th, cannon(0, 0, 0)]), "level_low");
assert.strictEqual(kinds([th, { name: "tesla", x: 0, y: 0, level: 1 }]), "unknown");
assert.strictEqual(kinds([th, { name: "x_bow", x: 19, y: 19, level: 1 }]), "cap,overlap,unknown");   // real size known: still checked
assert.strictEqual(kinds([cannon(0, 0)]), "town_hall");
assert.strictEqual(kinds([th, Object.assign({}, th, { x: 0, y: 0 })]), "town_hall");
const three = [th, cannon(0, 0), cannon(5, 0), cannon(10, 0)];
assert.strictEqual(kinds(three), "cap");
assert.strictEqual(kinds(three, { noCaps: true }), "");
assert.strictEqual(kinds(three, { caps: null }), "");
assert.strictEqual(kinds([Object.assign({}, th, { level: 4 }), cannon(0, 0)]), "th_range");
assert.strictEqual(kinds([Object.assign({}, th, { level: 4 }), cannon(0, 0)], { th: 3 }), "th_mismatch");
// Traps: one tile each; fine right next to a building, never on one or on each other.
const bomb = (x, y) => ({ name: "bomb", x, y, level: 1 });
assert.strictEqual(kinds([th, cannon(10, 10), bomb(13, 10), bomb(9, 12)]), "");
assert.strictEqual(kinds([th, cannon(10, 10), bomb(12, 12)]), "overlap");
assert.strictEqual(kinds([th, bomb(5, 5), bomb(5, 5)]), "overlap");
const flagged = L.validateLayout([th, cannon(10, 10), bomb(12, 12)], cat, 44, rules);
assert.deepStrictEqual([...flagged.bad.keys()].sort(), [1, 2]);
assert.strictEqual(flagged.th, 3);
assert.strictEqual(L.inferTownHall([cannon(0, 0)]), null);

// A giant bomb takes 2x2 tiles: its whole footprint counts for bounds and overlaps.
const giant = (x, y) => ({ name: "giant_bomb", x, y, level: 1 });
assert.strictEqual(kinds([th, cannon(10, 10), giant(13, 10), giant(8, 11)]), "");          // touching the cannon on two sides
assert.strictEqual(kinds([th, cannon(10, 10), giant(12, 12)]), "overlap");                // one of its four tiles on the cannon
assert.strictEqual(kinds([th, giant(5, 5), bomb(6, 6)]), "overlap");                      // a trap on its far corner
assert.strictEqual(kinds([th, giant(5, 5), bomb(7, 5), bomb(5, 7), giant(7, 6)]), "");
assert.strictEqual(kinds([th, giant(5, 5), giant(6, 6)]), "overlap");
assert.strictEqual(kinds([th, giant(43, 5)]), "bounds");                                  // half off the map
assert.strictEqual(kinds([th, giant(42, 42)]), "");
assert.strictEqual(kinds([th, giant(0, 0), giant(3, 0), giant(6, 0)]), "cap");
assert.strictEqual(L.sizeOf(giant(0, 0), cat), 2);

// facing and troops: kept exactly as written, and written out only when set.
const fancy = [th, { name: "air_sweeper", x: 0, y: 0, level: 1, facing: 6 }, { name: "air_sweeper", x: 4, y: 0, level: 1 },
  { name: "clan_castle", x: 8, y: 0, level: 3, troops: ["archer", ["wizard", 3], { name: "giant", level: 2 }] },
  { name: "hero_hall", x: 12, y: 0, level: 1, troops: [] },                               // no heroes: not the same as unset
  { name: "clan_castle", x: 30, y: 0, level: 1, troops: [] }];                            // an empty castle: the same as unset
const copy = (v) => JSON.parse(JSON.stringify(v));
const parsed = L.parseLayoutJSON(copy(fancy)).layout;
assert.deepStrictEqual(parsed, fancy);
const written = L.serializeLayout(parsed);
assert.deepStrictEqual(written, [...fancy.slice(0, 5), { name: "clan_castle", x: 30, y: 0, level: 1 }]);
assert.deepStrictEqual(Object.keys(written[0]), ["name", "x", "y", "level"]);              // nothing added where nothing is set
assert.deepStrictEqual(Object.keys(written[2]), ["name", "x", "y", "level"]);
written[3].troops[1][1] = 99; assert.strictEqual(parsed[3].troops[1][1], 3);               // a copy, not the item's own list
const fancyLabel = L.makeLabel("th7.png", corners, parsed);
assert.deepStrictEqual(fancyLabel.layout, L.serializeLayout(parsed));
assert.deepStrictEqual(L.parseLayoutJSON(copy(fancyLabel)).layout, L.serializeLayout(parsed));
assert.deepStrictEqual(L.serializeLayout(L.parseLayoutJSON(copy(L.serializeLayout(parsed))).layout), L.serializeLayout(parsed));
assert.deepStrictEqual(L.parseLayoutJSON([{ name: "air_sweeper", x: 0, y: 0, level: 1, facing: null, troops: null }]).layout,
  [{ name: "air_sweeper", x: 0, y: 0, level: 1 }]);
assert.throws(() => L.parseLayoutJSON([{ name: "air_sweeper", x: 0, y: 0, facing: "east" }]), /facing/);
assert.throws(() => L.parseLayoutJSON([{ name: "clan_castle", x: 0, y: 0, troops: "archer" }]), /troops/);
// They change nothing validate_layout checks.
assert.strictEqual(kinds(parsed.slice(0, 5)), "");

// The troops field: text <-> list.
assert.deepStrictEqual(L.parseTroops("3x archer:5, wizard, Hog Rider:2"),
  { troops: [["archer", 5], ["archer", 5], ["archer", 5], "wizard", ["hog_rider", 2]] });
assert.strictEqual(L.formatTroops(L.parseTroops("3x archer:5, wizard, Hog Rider:2").troops), "3x archer:5, wizard, hog_rider:2");
assert.strictEqual(L.formatTroops(fancy[3].troops), "archer, wizard:3, giant:2");
assert.deepStrictEqual(L.parseTroops(L.formatTroops(fancy[3].troops)).troops, ["archer", ["wizard", 3], ["giant", 2]]);
assert.deepStrictEqual(L.parseTroops("  "), { troops: null });                            // nothing written: the key is left out
assert.deepStrictEqual(L.parseTroops("none"), { troops: [] }); assert.strictEqual(L.formatTroops([]), "none");
assert.strictEqual(L.formatTroops(undefined), "");
assert.ok(L.parseTroops("archer:five").error && L.parseTroops("0x archer").error && L.parseTroops("12").error);
assert.deepStrictEqual([L.readTroop("archer"), L.readTroop(["archer", 2]), L.readTroop({ name: "archer" }), L.readTroop(7), L.readTroop(["archer"])],
  [["archer", null], ["archer", 2], ["archer", null], null, null]);

// Checks on the two keys (kind "option"): only with the option tables, and apart from the rest.
const options = { sweepers: { air_sweeper: { range: 15, min_range: 1, cone: 90 } }, holders: { clan_castle: "troops", hero_hall: "heroes" },
  capacity: { clan_castle: [10, 15, 20] },
  units: { archer: { housing: 1, max_level: 4, hero: false, defends: true }, giant: { housing: 5, max_level: 4, hero: false, defends: true },
    wizard: { housing: 4, max_level: 4, hero: false, defends: true }, wall_breaker: { housing: 2, max_level: 4, hero: false, defends: false },
    barbarian_king: { housing: 0, max_level: 10, hero: true, defends: true } } };
const opt = (item) => L.optionIssues([item], cat, options).map((q) => q.severity).join(",");
const castle = (troops, level = 1) => ({ name: "clan_castle", x: 0, y: 0, level, troops });
assert.strictEqual(L.optionIssues(fancy, cat, options).length, 0);
assert.strictEqual(L.optionIssues(fancy, cat, undefined).length, 0);
assert.strictEqual(opt(castle(["giant", "giant"])), "");                                  // 10 of 10
assert.strictEqual(opt(castle(["giant", "giant", "archer"])), "error");                   // 11 of 10
assert.strictEqual(opt(castle(["giant", "giant", "archer"], 2)), "");                     // a level 2 castle holds 15
assert.strictEqual(opt(castle(["barbarian_king"])), "error");                             // a hero is not a castle troop
assert.strictEqual(opt(castle(["wall_breaker"])), "error");                               // not modeled as a defender
assert.strictEqual(opt(castle(["dragon_rider"])), "error");
assert.strictEqual(opt(castle([42])), "error");
assert.strictEqual(opt(castle([["archer", 9]])), "warning");                              // the simulator clamps the level
assert.strictEqual(opt({ name: "hero_hall", x: 0, y: 0, level: 1, troops: ["barbarian_king", ["barbarian_king", 5]] }), "");
assert.strictEqual(opt({ name: "hero_hall", x: 0, y: 0, level: 1, troops: ["archer"] }), "error");
assert.strictEqual(opt(Object.assign(cannon(0, 0), { troops: ["archer"] })), "error");    // only a castle holds troops
assert.strictEqual(opt(Object.assign(cannon(0, 0), { troops: [] })), "");
assert.strictEqual(opt(Object.assign(bomb(0, 0), { troops: ["archer"] })), "warning");    // ignored on a trap
assert.strictEqual(opt(Object.assign(cannon(0, 0), { facing: 2 })), "warning");           // ignored on anything but a sweeper
assert.strictEqual(opt({ name: "air_sweeper", x: 0, y: 0, level: 1, facing: 7 }), "");
assert.strictEqual(opt({ name: "air_sweeper", x: 0, y: 0, level: 1, facing: 9 }), "warning");
const withOptions = L.validateLayout([th, castle(["giant", "giant", "archer"]), Object.assign(cannon(30, 30), { facing: 1 })], cat, 44,
  Object.assign({ options }, rules));
assert.deepStrictEqual(withOptions.issues.map((q) => [q.kind, q.severity, q.idx]), [["option", "error", [1]], ["option", "warning", [2]]]);
assert.deepStrictEqual([...withOptions.bad], [[1, "error"], [2, "warning"]]);
assert.strictEqual(kinds([th, castle(["giant", "giant", "archer"])]), "");                // without the tables: not checked

// Where a sweeper points: its own facing, or away from the middle of the base (walls and traps do not count).
assert.strictEqual(L.facingAngle(2), Math.PI / 2); assert.strictEqual(L.facingAngle(-1), (7 * Math.PI) / 4); assert.strictEqual(L.facingAngle(8), 0);
const sweep = (x, y) => ({ name: "air_sweeper", x, y, level: 1 });
const around = (x, y) => L.autoFacing([th, sweep(x, y), { name: "wall", x: 0, y: 0, level: 1 }, bomb(43, 0)], cat, 1);
assert.deepStrictEqual([around(40, 21), around(40, 40), around(21, 40), around(2, 40), around(2, 21), around(2, 2), around(21, 2), around(40, 2)],
  [0, 1, 2, 3, 4, 5, 6, 7]);
assert.strictEqual(L.autoFacing([sweep(5, 5)], cat, 0), 0);                               // alone: straight along +x, like atan2(0, 0)

const label = L.makeLabel("th3_001.png", corners, [th]);
assert.deepStrictEqual(JSON.parse(JSON.stringify(label)),
  { image: "th3_001.png", corners, layout: [{ name: "town_hall", x: 20, y: 20, level: 3 }] });
assert.deepStrictEqual(L.parseLayoutJSON(label), { layout: [th], image: "th3_001.png", corners });
assert.deepStrictEqual(L.lineTiles(0, 0, 2, 1).length, 4);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_editor_logic_runs_under_node(tmp_path):
    check = tmp_path / "check.cjs"
    check.write_text(LOGIC_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "logic.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# A replay exactly as the first recorder wrote it: no troop ids in the deploys,
# no troop_info, 7-number troop rows, none of the optional records.
OLD_FORMAT_REPLAY = {
    "label": "old", "seed": 1, "result": {"destruction": 0.5, "stars": 1, "th_destroyed": False, "time": 0.3},
    "static": {"map_size": 44, "tick": 0.1, "troop_types": ["barbarian", "archer"], "army": {"barbarian": 2, "archer": 1},
               "buildings": [{"id": 0, "name": "town_hall", "category": "town_hall", "x": 20, "y": 20, "size": 4,
                              "level": 1, "range": 0.0, "min_range": 0.0, "splash": 0.0},
                             {"id": 1, "name": "cannon", "category": "defense", "x": 10, "y": 10, "size": 3,
                              "level": 1, "range": 9.0, "min_range": 0.0, "splash": 0.0}]},
    "deploys": [{"frame": 1, "t": 0.0, "troop": "barbarian", "x": 5.5, "y": 5.5},
                {"frame": 1, "t": 0.0, "troop": "barbarian", "x": 5.6, "y": 6.4},
                {"frame": 2, "t": 0.1, "troop": "archer", "x": 30.5, "y": 30.5}],
    "frames": [
        {"t": 0.0, "b": [[0, 1.0], [1, 1.0]], "tr": [], "sh": [], "fd": [], "ft": [], "d": 0.0, "s": 0},
        {"t": 0.1, "b": [], "tr": [[0, 0, 5.5, 5.5, 1.0, 1, -1], [1, 0, 5.6, 6.4, 1.0, 1, -1]],
         "sh": [[1, 0]], "fd": [[1, 0, 5.5, 5.5]], "ft": [], "d": 0.0, "s": 0},
        {"t": 0.2, "b": [[1, 0.0]], "tr": [[1, 0, 5.8, 6.6, 0.5, 0, -1], [2, 1, 30.5, 30.5, 1.0, 0, -1]],
         "sh": [], "fd": [], "ft": [[1, 1, 5.8, 6.6, 0]], "d": 0.5, "s": 1},
    ],
}

VIEWER_LOGIC_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));

// ---- a replay from before any of the optional records existed
const old = load("old");
assert.strictEqual(V.prepareReplay(old), old);                     // preparing twice is harmless
assert.deepStrictEqual(old._kind, { 0: "barbarian", 1: "barbarian", 2: "archer" });   // ids = deploy order
assert.strictEqual(old._traps.length, 0); assert.strictEqual(old._trapEvents.length, 0);
assert.strictEqual(old._spells.length, 0); assert.strictEqual(old._hasProj, false);
assert.strictEqual(V.hpAt(old, 1, 1), 1); assert.strictEqual(V.hpAt(old, 2, 1), 0);
assert.strictEqual(old._destroyedAt[1], 2); assert.strictEqual(old._destroyedAt[0], -1);
assert.deepStrictEqual(Array.from(old._nDown), [0, 0, 1]);
assert.strictEqual(V.isFlying(old, old.frames[1].tr[0]), false);
assert.strictEqual(V.stunnedAt(old, 2, 1), false);
// Troop 0 is in frame 1 and not in frame 2: that is a death, worked out from the rows.
assert.deepStrictEqual(old._deaths[2].map((d) => [d.id, d.x, d.y, d.flags, d.kind, d.flying]), [[0, 5.5, 5.5, 0, "barbarian", false]]);
assert.strictEqual(old._deaths[1], undefined);
assert.deepStrictEqual(old._groups.map((g) => [g.troop, g.n, g.frame, g.spell]), [["barbarian", 2, 1, false], ["archer", 1, 2, false]]);
assert.deepStrictEqual(V.armyAt(old, 2), { barbarian: { alive: 1, deployed: 2, army: 2, spell: false }, archer: { alive: 1, deployed: 1, army: 1, spell: false } });
assert.deepStrictEqual(V.armyAt(old, 0).barbarian, { alive: 0, deployed: 0, army: 2, spell: false });

// ---- the town hall 5 attack: traps, a spell, a balloon
const r = load("th5"), F = r.frames.length;
const [BOMB, SPRING, AIR_BOMB, CANNON] = [0, 1, 2, 1];
assert.strictEqual(r._traps.length, 3);
for (const id of [BOMB, SPRING, AIR_BOMB]) assert.strictEqual(V.trapStateAt(r, 0, id), V.TRAP_ARMED);
assert.strictEqual(r._trapEvents.length, 3);
for (const e of r._trapEvents) {
  assert.ok(e.trigger > 0 && e.spent >= e.trigger && e.rearmed === -1, JSON.stringify(e));
  assert.strictEqual(V.trapStateAt(r, e.trigger - 1, e.trap), V.TRAP_ARMED);
  assert.strictEqual(V.trapStateAt(r, e.trigger, e.trap), e.spent === e.trigger ? V.TRAP_SPENT : V.TRAP_TRIGGERED);
  assert.strictEqual(V.trapStateAt(r, F - 1, e.trap), V.TRAP_SPENT);
  assert.strictEqual(V.trapEventAt(r, e.trigger, e.trap), e);
  assert.strictEqual(V.trapEventAt(r, e.trigger - 1, e.trap), null);
  assert.ok(r._trapBooms[e.spent].includes(e));
}
const air = r._trapEvents.find((e) => e.trap === AIR_BOMB), ground = r._trapEvents.find((e) => e.trap === BOMB);
assert.deepStrictEqual(V.trapPosAt(r, 0, AIR_BOMB), [35.5, 21.5]);
assert.notDeepStrictEqual(V.trapPosAt(r, air.spent, AIR_BOMB), [35.5, 21.5]);     // it flew
assert.deepStrictEqual(V.trapPosAt(r, ground.spent, BOMB), [9.5, 21.5]);          // this one did not
// The spell: a group in the log, a count in the army, a stun on the cannon.
assert.strictEqual(r._spells.length, 1);
const sp = r._spells[0];
assert.strictEqual(V.isSpell(r, "lightning_spell"), true); assert.strictEqual(V.isSpell(r, "giant"), false);
const last = r._groups[r._groups.length - 1];
assert.deepStrictEqual([last.troop, last.spell, last.frame, last.radius, last.n], ["lightning_spell", true, sp.frame, sp.radius, 1]);
assert.deepStrictEqual(V.armyAt(r, sp.frame - 1).lightning_spell, { alive: 0, deployed: 0, army: 1, spell: true });
assert.deepStrictEqual(V.armyAt(r, sp.frame).lightning_spell, { alive: 0, deployed: 1, army: 1, spell: true });
assert.strictEqual(V.stunnedAt(r, sp.frame - 1, CANNON), false);
assert.strictEqual(V.stunnedAt(r, sp.frame, CANNON), true);
assert.strictEqual(V.stunnedAt(r, sp.frame + 40, CANNON), false);
assert.strictEqual(V.stunnedAt(r, sp.frame, 0), false);                            // the town hall was not hit
assert.ok(!("undefined" in r._kind) && Object.keys(r._kind).length === 5);          // the spell took no troop id
// Flying comes from the row flags; the thrown-out troop is known as such.
const balloon = Object.keys(r._kind).find((id) => r._kind[id] === "balloon");
assert.strictEqual(r._flies[balloon], true); assert.strictEqual(r._flies[0], false);
const deaths = r._deaths.flat();
assert.strictEqual(deaths.filter((d) => d.flags & V.DEATH_EJECTED).length, 1);
assert.strictEqual(deaths.find((d) => String(d.id) === balloon).flying, true);
assert.strictEqual(deaths.find((d) => d.flags & V.DEATH_EJECTED).flying, false);

// ---- shots in flight
const p = load("shots");
assert.strictEqual(p._hasProj, true);
assert.deepStrictEqual([...p._projKinds].sort(), ["archer_tower", "mortar"]);
assert.deepStrictEqual(p._projStart.get(0), [21.5, 21.5]);    // no start recorded: the mortar it came from
assert.deepStrictEqual(p._projStart.get(1), [4, 5]);          // recorded start wins
const q0 = V.shotProgress(p, p.frames[0].pj[0]), q1 = V.shotProgress(p, p.frames[1].pj[0]);
assert.ok(q0 >= 0 && q0 < q1 && q1 < 1, q0 + " " + q1);
assert.deepStrictEqual(p._impacts[2].map((h) => [h.kind, h.x, h.y, h.splash]).sort(), [["archer_tower", 10, 10, 0], ["mortar", 10, 10, 1.5]]);
assert.strictEqual(p._impacts[1], undefined);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_old_and_new_replays(th5_replay, tmp_path):
    # A replay with shots in flight, from a stand-in world (the sim has none of its own yet).
    st = SimpleNamespace(name="mortar", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=5.0)
    mortar = SimpleNamespace(id=0, x=20, y=20, hp=100.0, stats=st, target=None, cooldown=0.0, alive=True)
    shell = SimpleNamespace(x=20.0, y=20.0, target_x=10.0, target_y=10.0, kind="mortar", splash=1.5)
    arrow = SimpleNamespace(x=5.0, y=5.5, target_x=10.0, target_y=10.0, kind="archer_tower", splash=0, sx=4.0, sy=5.0)
    world = SimpleNamespace(buildings=[mortar], troops=[], time=0.0, destruction=0.0, stars=0, projectiles=[shell, arrow])
    rec = Recorder(world, [])
    rec(world)
    shell.x = shell.y = 15.0
    arrow.x, arrow.y = 8.0, 8.2
    rec(world)
    world.projectiles = []
    rec(world)

    for name, data in (("old", OLD_FORMAT_REPLAY), ("th5", th5_replay), ("shots", rec.replay("shots"))):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    check = tmp_path / "check.cjs"
    check.write_text(VIEWER_LOGIC_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH9_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const read = (name) => JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8"));
const r = V.prepareReplay(read("th9")), F = r.frames.length, S = r.static;

// Summoned units are listed under what brought them (or on their own row when that was not brought).
for (const m of r.summons) {
  const army = V.armyAt(r, m.frame), owner = army[m.by];
  if (m.by in S.army) assert.ok(owner.brought[m.troop] >= 1, JSON.stringify(m));
  else assert.ok(army[m.troop].summoned >= 1 && army[m.troop].by === m.by, JSON.stringify(m));
  // The tables name the summoner, except for a hero's ability (the queen's archers are ordinary archers).
  assert.ok(V.summonerOf(r, m.troop) === m.by || r.abilities.some((a) => a.hero === m.by && a.frame === m.frame), JSON.stringify(m));
}
for (let f = 0; f < F; f += 7) {
  const army = V.armyAt(r, f);
  for (const [k, n] of Object.entries(army)) {
    assert.ok(n.deployed <= n.army, k);
    assert.ok(!["golemite", "lava_pup", "henchman", "spell_skeleton"].includes(k) || !n.army, k);
  }
}
assert.deepStrictEqual(Object.keys(V.armyAt(r, F - 1)).filter((k) => !V.armyAt(r, F - 1)[k].army).sort(), []);
assert.deepStrictEqual(r._groups.filter((g) => !g.spell).map((g) => g.troop),
  ["golem", "lava_hound", "pekka", "valkyrie", "witch", "baby_dragon", "archer_queen", "minion_prince"]);
const heroes = r._log.filter((e) => e.kind === "ability").map((e) => e.troop);
assert.deepStrictEqual(heroes, ["archer_queen", "minion_prince"]);
assert.strictEqual(V.armyAt(r, F - 1).archer_queen.ability, "used");

// Unit states, read from the flags.
const any = (pred) => r.frames.some((f) => f.tr.some(pred));
assert.ok(any((t) => r._kind[t[0]] === "baby_dragon" && V.troopFlag(t, V.FLAG_TANTRUM)));
assert.ok(any((t) => V.troopFlag(t, V.FLAG_HASTED)));
assert.ok(r.frames.some((f) => (f.df || []).some((d) => V.defenderFlag(d, V.FLAG_POISONED))));

// The jump spell opens its walls while it lasts, and only then.
assert.strictEqual(r._jumps.length, 1);
const jump = r._jumps[0], wall = jump.walls[0];
assert.strictEqual(V.jumpedAt(r, jump.frame - 1, wall), false);
assert.strictEqual(V.jumpedAt(r, jump.frame, wall), true);
assert.strictEqual(V.jumpedAt(r, jump.until + 1, wall), false);
// The freeze: some defense in it is frozen while it lasts, none after.
assert.strictEqual(r._freezes.length, 1);
const fz = r._freezes[0];
assert.ok(S.buildings.some((b) => V.frozenAt(r, fz.frame + 2, b)));
assert.ok(!S.buildings.some((b) => V.frozenAt(r, fz.until + 2, b)));
// The bomb tower goes off a second after it falls; the orb is there.
const tower = S.buildings.find((b) => b.name === "bomb_tower");
assert.ok(r._destroyedAt[tower.id] > 0);
assert.deepStrictEqual(r._blasts.map((b) => [b.frame, b.radius]), [[r._destroyedAt[tower.id] + Math.round(tower.death_delay / S.tick), tower.death_radius]]);
assert.strictEqual(r._hasOrbs, true);

// A replay whose summons do not say who brought them (an older recorder) groups them the same way.
const bare = read("th9");
for (const m of bare.summons) { delete m.by; delete m.from; }
const b = V.prepareReplay(bare);
for (const f of [0, Math.floor(F / 3), Math.floor(F / 2), F - 1]) assert.deepStrictEqual(V.armyAt(b, f), V.armyAt(r, f));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_groups_summons_and_reads_town_hall_9_effects(th9_replay, tmp_path):
    (tmp_path / "th9.json").write_text(json.dumps(th9_replay))
    check = tmp_path / "check.cjs"
    check.write_text(TH9_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH10_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const r = V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/th10.json", "utf8"))), F = r.frames.length, S = r.static;

// Rows found by id, the way the page reads them for beams and furrows.
for (let f = 0; f < F; f += 13) for (const t of r.frames[f].tr) assert.strictEqual(V.rowAt(r, f, t[0]), t);
assert.strictEqual(V.rowAt(r, 0, 99999), null);

// Inferno beams: per tower its heat and what it burns.
assert.strictEqual(r._hasBeams, true);
const mode = {};
for (const b of S.buildings) if (b.name === "inferno_tower") mode[b.id] = b.mode;
let hot = 0, wide = 0;
for (let f = 0; f < F; f++) for (const [id, beam] of V.beamsAt(r, f)) {
  for (const t of beam.ids) assert.ok(V.rowAt(r, f, t), `beam on a troop not there, frame ${f}`);
  if (mode[id] === "single" && beam.heat === 3) hot++;
  if (mode[id] === "multi" && beam.ids.length > 1) wide++;
}
assert.ok(hot > 0 && wide > 0, `${hot} ${wide}`);
assert.strictEqual(V.beamsAt(r, 0).size, 0);

// Miners going under and coming up, one event each time.
const miners = new Set(r.frames.flatMap((f) => f.tr.filter((t) => V.troopFlag(t, V.FLAG_UNDER)).map((t) => t[0])));
assert.ok(miners.size > 0 && [...miners].every((id) => r._kind[id] === "miner"));
assert.ok(r._burrows.some((e) => e.down) && r._burrows.some((e) => !e.down));
for (const e of r._burrows) {
  const t = V.rowAt(r, e.frame, e.id);
  assert.strictEqual(V.troopFlag(t, V.FLAG_UNDER), e.down);
  assert.ok(r._burrowAt[e.frame].includes(e));
}

// Clones and bats are listed under the spell that made them, never as troops of the army.
for (const m of r.summons) {
  const army = V.armyAt(r, m.frame);
  if (m.by === "bat_spell" || m.by === "clone_spell") assert.ok(army[m.by].brought[m.troop] >= 1, JSON.stringify(m));
}
for (let f = 0; f < F; f += 11) {
  const army = V.armyAt(r, f);
  assert.ok(!army.bat || !army.bat.alive, f);
  const clones = r.frames[f].tr.filter((t) => V.troopFlag(t, V.FLAG_CLONE)).length;
  const listed = (army.clone_spell.brought || {}).balloon || 0;
  assert.strictEqual(listed, clones, f);
}
assert.strictEqual(V.summonerOf(r, "bat"), "bat_spell");
// A clone whose time ran out vanishes: its death says so.
const deaths = r.frames.flatMap((f) => f.dd || []);
assert.ok(deaths.some((d) => d[3] & V.DEATH_VANISHED));
"""


TH11_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const r = V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/th11.json", "utf8"))), F = r.frames.length, S = r.static;

// Banners: drawn like buildings, with the hero who stands there.
assert.strictEqual(r._banners.length, 3);
assert.deepStrictEqual(r._bannerArt.map((b) => [b.id, b.category, b.size, b.hero]),
  [[-1, "banner", 2, "barbarian_king"], [-2, "banner", 2, "archer_queen"], [-3, "banner", 2, "grand_warden"]]);
assert.strictEqual(V.bannerHero(r, -3), "grand_warden");
assert.strictEqual(V.bannerHero(r, -9), "");
assert.deepStrictEqual(r._heroModes, { grand_warden: "air" });

// The eagle artillery sleeps until the frame it wakes; every other building is always "awake".
const eagle = S.buildings.find((b) => b.name === "eagle_artillery");
assert.deepStrictEqual(r._eagles.map((b) => b.id), [eagle.id]);
const woke = r._wakeAt.get(eagle.id);
assert.ok(woke > 0 && r.frames[woke].aw.includes(eagle.id));
assert.strictEqual(V.awakeAt(r, woke - 1, eagle.id), false);
assert.strictEqual(V.awakeAt(r, woke, eagle.id), true);
assert.strictEqual(V.awakeAt(r, 0, S.buildings.find((b) => b.name === "cannon").id), true);
assert.strictEqual(r._eagleShock, eagle.shock_radius);
// Its shells are shots in flight; each lands somewhere.
assert.ok(r._projKinds.has("eagle_artillery"));
assert.ok(r._impacts.some((hits) => hits && hits.some((h) => h.kind === "eagle_artillery")));

// Electro dragon bolts, by frame.
assert.strictEqual(r._hasChains, true);
let bolts = 0;
for (let f = 0; f < F; f++) for (const row of r.frames[f].ch || []) {
  const e = r._chainAt[f].find((c) => c.id === row[0]);
  assert.deepStrictEqual(e.ids, row.slice(1)); bolts++;
}
assert.ok(bolts > 0);

// Ice golems: the attacker's freezes defenses like a freeze spell (an ice block while they are stunned),
// the defender's freezes the attackers.
const att = r._iceBursts.filter((e) => !e.defender), def = r._iceBursts.filter((e) => e.defender);
assert.ok(att.length >= 1 && def.length >= 1, JSON.stringify(r._iceBursts));
assert.ok(att.every((e) => e.radius === S.troop_info.ice_golem.freeze_radius && e.until > e.frame));
assert.ok(def.every((e) => e.radius === S.troop_info.ice_golem.freeze_radius_defense));
assert.ok(r._freezes.some((s) => s.golem));
const held = S.buildings.filter((b) => V.frozenAt(r, att[0].frame + 2, b));
assert.ok(held.length >= 1 && held.every((b) => b.category === "defense"));
assert.ok(r.frames[def[0].frame + 1].tr.some((t) => V.troopFlag(t, V.FLAG_FROZEN)));

// The Warden: his aura by troop type, his ability ready once he is down and used after.
const wi = S.troop_types.indexOf("grand_warden");
assert.strictEqual(r._auraTypes.get(wi), S.troop_info.grand_warden.aura);
assert.strictEqual(r._auraTypes.size, 1);
const down = r.deploys.find((d) => d.troop === "grand_warden").frame, used = r.abilities.find((a) => a.hero === "grand_warden").frame;
assert.strictEqual(V.armyAt(r, down - 1).grand_warden.ability, null);
assert.strictEqual(V.armyAt(r, down).grand_warden.ability, "ready");
assert.strictEqual(V.armyAt(r, used).grand_warden.ability, "used");
assert.ok(r.frames[used].tr.some((t) => V.troopFlag(t, V.FLAG_IMMUNE)));
// Super troops are counted under their own names.
const army = V.armyAt(r, F - 1);
for (const k of ["sneaky_goblin", "super_wall_breaker", "electro_dragon", "ice_golem"]) assert.strictEqual(army[k].army, S.army[k], k);
assert.strictEqual(V.FLAG_SHIELDED, 2048); assert.strictEqual(V.FLAG_IMMUNE, 4096);

// A replay from before town hall 11 prepares with all of that empty.
const old = V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/old.json", "utf8")));
assert.deepStrictEqual([old._banners.length, old._bannerArt.length, old._eagles.length, old._iceBursts.length, old._hasChains,
  old._auraTypes.size, old._wakeAt.size], [0, 0, 0, 0, false, 0, 0]);
assert.deepStrictEqual(old._heroModes, {});
assert.strictEqual(V.awakeAt(old, 0, 1), true);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_11_eagle_bolts_golems_banners_and_the_warden(th11_replay, tmp_path):
    (tmp_path / "th11.json").write_text(json.dumps(th11_replay))
    (tmp_path / "old.json").write_text(json.dumps(OLD_FORMAT_REPLAY))
    check = tmp_path / "check.cjs"
    check.write_text(TH11_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_10_beams_burrows_clones_and_bats(th10_replay, tmp_path):
    (tmp_path / "th10.json").write_text(json.dumps(th10_replay))
    check = tmp_path / "check.cjs"
    check.write_text(TH10_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH12_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
const r = load("th12"), F = r.frames.length, S = r.static;
const hall = S.buildings.find((b) => b.name === "town_hall");

// The Giga Tesla: asleep until the frame it wakes; its beams are told apart from the infernos'.
assert.deepStrictEqual(r._teslas.map((b) => b.id), [hall.id]);
const woke = r._wakeAt.get(hall.id);
assert.ok(woke > 0 && r.frames[woke].aw.includes(hall.id));
assert.strictEqual(V.awakeAt(r, woke - 1, hall.id), false);
assert.strictEqual(V.awakeAt(r, woke, hall.id), true);
assert.ok(r._beamIds.has(hall.id));
const lit = r.frames.findIndex((f) => (f.ib || []).some((row) => row[0] === hall.id && row[1] === 1));
assert.ok(lit >= woke && V.beamsAt(r, lit).get(hall.id).ids.length >= 1);

// Siege machines: the blimp broke apart at the town hall and the castle troops came out of it.
const blimp = r.deploys.find((d) => d.troop === "battle_blimp");
const broke = r._breaks.find((b) => b.id === blimp.id);
assert.ok(broke && broke.kind === "battle_blimp" && broke.castle === 4);
assert.strictEqual(r._carrierId, blimp.id);
assert.deepStrictEqual(r._castleTroops.map((t) => t[0]), ["valkyrie", "valkyrie", "wizard", "wizard"]);
// Before it broke the blimp carries all four; then they are on the field, under it in the army.
let a = V.armyAt(r, broke.frame - 1);
assert.strictEqual(a.battle_blimp.carries, 4);
assert.strictEqual(a.clan_castle, undefined);
a = V.armyAt(r, broke.frame);
assert.strictEqual(a.battle_blimp.carries, undefined);
assert.deepStrictEqual(a.battle_blimp.brought, { valkyrie: 2, wizard: 2 });
assert.strictEqual(r._castleOut[broke.frame - 1], 0); assert.strictEqual(r._castleOut[broke.frame], 4);
for (const m of r._summons.filter((m) => m.castle)) for (let k = 0; k < m.n; k++) {
  assert.strictEqual(r._summonedBy[m.id + k], "battle_blimp"); assert.ok(r._castleIds.has(m.id + k));
}
// A log line for them; the blimp's bombs, each a frame it dropped one.
const line = r._log.find((e) => e.kind === "castle");
assert.ok(line && line.by === "battle_blimp" && line.n === 4 && line.frame === broke.frame);
assert.deepStrictEqual(line.units, { valkyrie: 2, wizard: 2 });
assert.ok(r._dropAt.some((d) => d && d.every((e) => e.id === blimp.id)));
// Deaths flagged as broken apart are not counted as killed.
assert.ok(r._deaths[broke.frame].some((d) => d.id === blimp.id && (d.flags & V.DEATH_BROKE)));

// Yetimites come from a yeti.
assert.strictEqual(V.summonerOf(r, "yetimite"), "yeti");
const mite = r._summons.find((m) => m.troop === "yetimite");
assert.strictEqual(r._summonedBy[mite.id], "yeti");

// The headhunter's poison is a flag of its own on the defenders.
assert.ok(r.frames.some((f) => (f.df || []).some((d) => d[6] & V.FLAG_VENOM)));

// Overgrowth: tangled spans per building, the town hall not among them.
assert.ok(r._tangles.size >= 1 && !r._tangles.has(hall.id));
for (const [id, spans] of r._tangles) for (const [from, to] of spans) {
  assert.strictEqual(V.tangledAt(r, from - 1, id), false);
  assert.strictEqual(V.tangledAt(r, from, id), true);
  assert.strictEqual(V.tangledAt(r, to - 1, id), true);
  assert.strictEqual(V.tangledAt(r, to, id), false);
  assert.ok(r._nTangled[from] >= 1);
}
assert.strictEqual(V.tangledAt(r, 10, hall.id), false);
// No eagle in this base: no count, and nothing about bolts.
assert.strictEqual(r._hasWeight, false); assert.strictEqual(V.weightAt(r, F - 1), 0);
assert.strictEqual(r._hasDeathBolts, false);

// Castle troops dropped without a siege machine: grouped under the castle.
const d = load("drop");
assert.strictEqual(d._carrierId, -1);
const out = d._summons.find((m) => m.castle).frame;
let b = V.armyAt(d, out - 1);
assert.strictEqual(b.clan_castle.carries, 4); assert.strictEqual(b.clan_castle.castle, true);
b = V.armyAt(d, out);
assert.deepStrictEqual(b.clan_castle.brought, { valkyrie: 2, wizard: 2 });
assert.strictEqual(b.clan_castle.carries, undefined);
assert.ok(d._log.some((e) => e.kind === "castle" && e.by === "clan_castle"));

// The town hall 11 replay: death bolts and the eagle's count from the simulator.
const t11 = load("th11");
assert.strictEqual(t11._hasDeathBolts, true); assert.strictEqual(t11._hasWeight, true);
const eagle = t11.static.buildings.find((x) => x.name === "eagle_artillery");
const w = t11._wakeAt.get(eagle.id);
assert.ok(V.weightAt(t11, w - 1) < 200 && V.weightAt(t11, w) >= 200);
assert.strictEqual(t11._teslas.length, 0); assert.strictEqual(t11._tangles.size, 0); assert.strictEqual(t11._carrierId, -1);

// A replay from before town hall 12: none of it, and nothing breaks.
const old = load("old");
assert.deepStrictEqual([old._teslas.length, old._tangles.size, old._breaks.length, old._castleTroops.length, old._hasWeight,
  old._hasDeathBolts, old._carrierId], [0, 0, 0, 0, false, false, -1]);
assert.strictEqual(V.tangledAt(old, 1, 0), false); assert.strictEqual(V.weightAt(old, 1), 0);
assert.strictEqual(V.armyAt(old, 2).clan_castle, undefined);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_12_tesla_siege_castle_troops_and_overgrowth(th12_replay, th12_drop_replay,
                                                                                  th11_replay, tmp_path):
    for name, r in [("th12", th12_replay), ("drop", th12_drop_replay), ("th11", th11_replay),
                    ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH12_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH13_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
const r = load("th13"), S = r.static;
const hall = S.buildings.find((b) => b.name === "town_hall");
const first = (name) => r.deploys.find((d) => d.troop === name);

// The Giga Inferno is the town hall's weapon; its blast slows for its slow time.
assert.deepStrictEqual(r._teslas.map((b) => b.id), [hall.id]);
const blast = r._blasts.find((b) => b.id === hall.id);
assert.ok(blast && blast.slow === hall.death_slow && blast.until - blast.frame === Math.round(hall.death_slow_time / S.tick));

// The log launcher carries the castle (marked by the recorder, not guessed).
const launcher = first("log_launcher");
assert.strictEqual(r._carrierId, launcher.id);
assert.strictEqual(V.armyAt(r, launcher.frame).log_launcher.carries, 3);
const out = r._summons.find((m) => m.castle);
assert.strictEqual(out.by, "log_launcher");
assert.deepStrictEqual(V.armyAt(r, out.frame).log_launcher.brought, { wizard: 2, valkyrie: 1 });
// Logs, each from the launcher, with the buildings it hit.
assert.ok(r._logs.length >= 2 && r._logs.every((e) => e.id === launcher.id && e.ids.length >= 1));
assert.ok(r._logAt[r._logs[0].frame].length === 1);

// The siege barracks: its units are grouped under it in the army; it breaks at the end of its lifetime.
const barracks = first("siege_barracks");
const pekka = r._summons.find((m) => m.troop === "pekka");
assert.strictEqual(pekka.by, "siege_barracks"); assert.strictEqual(r._summonedBy[pekka.id], "siege_barracks");
assert.ok(V.armyAt(r, pekka.frame).siege_barracks.brought.pekka === 1);
assert.ok(r._breaks.some((b) => b.id === barracks.id && b.kind === "siege_barracks" && b.castle === 0));
assert.strictEqual(r._bornAt.get(barracks.id), barracks.frame);

// The royal champion's seeking shield: one throw, its hits in order.
assert.strictEqual(r._shields.length, 1);
const throwOf = r._shields[0];
assert.strictEqual(throwOf.id, first("royal_champion").id);
assert.ok(throwOf.hits.length >= 1 && throwOf.hits.length <= 4 && throwOf.hits.every(([k]) => k === V.SHIELD_BUILDING || k === V.SHIELD_UNIT));
assert.strictEqual(r._shieldAt[throwOf.frame][0], throwOf);
assert.strictEqual(V.armyAt(r, throwOf.frame - 1).royal_champion.ability, "ready");

// Recall: the units it took leave the field (not killed), are back in the army, and are dropped again.
const spell = r._spells.find((s) => s.effect === "recall");
assert.strictEqual(r._recalls.length, 5);
assert.ok(r._recalls.every((e) => e.frame === spell.frame && r._recalledIds.has(e.id)));
assert.ok(r._deaths[spell.frame].every((d) => !r._recalledIds.has(d.id) || (d.flags & V.DEATH_RECALLED)));
let a = V.armyAt(r, spell.frame - 1);
assert.strictEqual(a.valkyrie.deployed, 4); assert.strictEqual(a.valkyrie.recalled, undefined);
a = V.armyAt(r, spell.frame);
assert.strictEqual(a.valkyrie.recalled, 4); assert.strictEqual(a.valkyrie.deployed, 0);
assert.strictEqual(a.apprentice_warden.recalled, 1);
const back = r.deploys.filter((d) => d.back);
const last = Math.max(...back.map((d) => d.frame));
a = V.armyAt(r, last);
assert.strictEqual(a.valkyrie.recalled, undefined); assert.strictEqual(a.valkyrie.deployed, 4);
assert.strictEqual(a.apprentice_warden.recalled, undefined);
const line = r._log.find((e) => e.kind === "spell" && e.troop === "recall_spell");
assert.deepStrictEqual(line.recalled, { apprentice_warden: 1, valkyrie: 4 });
assert.ok(r._log.some((e) => e.kind === "deploy" && e.back && e.troop === "valkyrie"));

// The apprentice warden's aura is drawn as an aura; its flag is its own.
assert.ok(r._auraTypes.size === 1 && r.frames.some((f) => f.tr.some((t) => t[7] & V.FLAG_WARDED)));

// Older replays: none of it, and nothing breaks.
for (const name of ["th12", "old"]) {
  const o = load(name);
  assert.deepStrictEqual([o._shields.length, o._logs.length, o._recalls.length, o._recalledIds.size], [0, 0, 0, 0]);
  assert.ok(Object.values(V.armyAt(o, o.frames.length - 1)).every((n) => n.recalled === undefined));
}
assert.strictEqual(load("th12")._carrierId, load("th12").deploys.find((d) => d.troop === "battle_blimp").id);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_13_inferno_logs_barracks_shield_and_recall(th13_replay, th12_replay, tmp_path):
    for name, r in [("th13", th13_replay), ("th12", th12_replay), ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH13_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH14_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
const r = load("th14"), S = r.static, last = r.frames.length - 1;

// Pets are counted under their heroes, bears under the druids, and none of
// them is something a hero's ability brought.
const pets = { barbarian_king: "mighty_yak", archer_queen: "unicorn", grand_warden: "electro_owl", royal_champion: "lassi" };
const atPets = Math.max(...r._summons.filter((m) => r._info[m.troop].pet).map((m) => m.frame));
const army = V.armyAt(r, atPets);
for (const [hero, pet] of Object.entries(pets)) assert.deepStrictEqual(army[hero].brought, { [pet]: 1 }, hero);
for (const m of r._summons) assert.strictEqual(V.isPetOrBear(r, m), !!r._info[m.troop].pet || m.troop === "bear");
assert.deepStrictEqual(V.armyAt(r, last).druid.brought, { bear: 2 });
assert.strictEqual(V.armyAt(r, last).druid.alive, 0);
// The log: each hero's line names his pet; each druid that turned has a line.
for (const [hero, pet] of Object.entries(pets)) assert.strictEqual(r._log.find((e) => e.kind === "deploy" && e.troop === hero).pet, pet);
const turns = r._log.filter((e) => e.kind === "turn");
assert.deepStrictEqual(turns.map((e) => [e.from, e.troop]), [["druid", "bear"], ["druid", "bear"]]);
assert.ok(r._log.filter((e) => e.kind === "ability").every((e) => !Object.values(pets).includes(e.summons)));
// Turns: where each druid was, and the bear that came out of it.
assert.strictEqual(r._turns.length, 2);
for (const e of r._turns) { assert.ok(e.bear >= 0 && r._bearOf.get(e.bear) === e.id); assert.strictEqual(r._kind[e.bear], "bear"); }
// Builders carried from the frames that wrote them; gone with their hut.
const huts = new Set(S.buildings.filter((b) => b.name === "builder_hut" && b.repair > 0).map((b) => b.id));
assert.ok(r._hasBuilders && V.buildersAt(r, 0).length === huts.size);
for (let f = 0; f <= last; f++) for (const row of V.buildersAt(r, f)) assert.ok(huts.has(row[0]) && V.hpAt(r, f, row[0]) > 0);
assert.strictEqual(V.buildersAt(r, last).length, 0);
assert.ok(r._repairs.length > 0 && r._repairs.every((e) => huts.has(e.hut)));
// Fires burn for the flinger's fire time; the cloud for its time; aura pulses and heal chains by frame.
const fire = r._info.flame_flinger.fire;
assert.ok(r._fires.length >= 3 && r._fires.every((e) => e.until - e.frame === Math.round(fire[1] / S.tick) && e.radius === fire[0]));
assert.ok(V.firesAt(r, r._fires[0].frame).length >= 1 && V.firesAt(r, r._fires[0].frame - 1).length === 0);
assert.strictEqual(r._clouds.length, 1);
assert.strictEqual(V.cloudsAt(r, r._clouds[0].frame).length, 1);
assert.strictEqual(V.cloudsAt(r, r._clouds[0].until).length, 0);
assert.ok(r._pulseAt.some(Boolean) && r._hasHealChains && r._titanTypes.size === 1);
assert.ok(r.frames.some((f) => f.tr.some((t) => t[7] & V.FLAG_ICED)));
assert.ok(r._spells.find((s) => s.name === "ice_block_spell").effect === "ice_block");

// Older replays: none of it, and nothing breaks.
for (const name of ["th13", "old"]) {
  const o = load(name);
  assert.deepStrictEqual([o._turns.length, o._fires.length, o._clouds.length, o._repairs.length, o._hasBuilders, o._hasHealChains],
    [0, 0, 0, 0, false, false]);
  assert.deepStrictEqual(V.buildersAt(o, 0), []);
  assert.ok(o._log.every((e) => e.kind !== "turn" && !e.pet));
}
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_14_pets_builders_druids_fires_and_clouds(th14_replay, th13_replay, tmp_path):
    for name, r in [("th14", th14_replay), ("th13", th13_replay), ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH14_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH15_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
const r = load("th15"), S = r.static, last = r.frames.length - 1, B = S.buildings, tick = S.tick;

// Spell tower casts, one per tower, each in its tower's mode and lasting its spell time.
const towers = B.filter((b) => b.tower);
assert.deepStrictEqual(r._casts.map((e) => e.mode).sort(), towers.map((b) => b.mode).sort());
for (const e of r._casts) assert.strictEqual(e.until - e.frame, Math.round(B[e.id].spell_time / tick));
// Rage and invisibility act like spells on the tower's area; poison is its cloud.
assert.deepStrictEqual(r._towerSpells.map((e) => e.effect).sort(), ["invisibility", "rage"]);
const poison = r._casts.find((e) => e.mode === "poison");
assert.ok(r._clouds.some((e) => e.frame === poison.frame));
assert.ok(V.castsAt(r, poison.frame).some((e) => e.id === poison.id) && !V.castsAt(r, poison.frame - 1).length);
assert.ok(V.rechargingAt(r, poison.frame + 1, poison.id) && !V.rechargingAt(r, poison.frame - 1, poison.id));
// The log has a line per cast, the base's side.
assert.deepStrictEqual(r._log.filter((e) => e.kind === "tower").map((e) => e.mode).sort(), r._casts.map((e) => e.mode).sort());
// Buildings an invisibility tower hid: hidden for their span only, the tower among them.
const invis = r._casts.find((e) => e.mode === "invisibility");
assert.ok(r._cloak.size >= 1 && r._cloak.has(invis.id));
for (const [id, spans] of r._cloak) {
  const [a, b] = spans[0];
  assert.ok(V.cloakedAt(r, a, id) && V.cloakedAt(r, b - 1, id) && !V.cloakedAt(r, b, id) && !V.cloakedAt(r, a - 1, id));
}
// Battle drill and diggy coming up: every building they stunned is stunned after.
assert.ok(r._surfaces.some((e) => e.kind === "battle_drill") && r._surfaces.some((e) => e.kind === "diggy"));
for (const e of r._surfaces) for (const id of e.ids) assert.ok(V.stunnedAt(r, e.frame, id), `${e.kind} ${id}`);
// The flame blower, the fire heart where the duke fell, the furnace burning out.
assert.strictEqual(r._breaths.length, 1);
assert.ok(r._breaths[0].cone[0] > 0);
assert.strictEqual(r._hearts.length, 1);
assert.strictEqual(r._spent.length, 1);
assert.strictEqual(r._spent[0].kind, "furnace");
// Firemites' fires are fires, with nothing thrown; firemites are under the furnace.
const mites = r._fires.filter((e) => e.mite);
assert.ok(mites.length >= 1 && mites.every((e) => e.until - e.frame === Math.round(10 / tick)));
const busy = r._summons.filter((m) => m.troop === "firemite").map((m) => m.frame);
assert.ok(busy.some((f) => (V.armyAt(r, f + 1).furnace.brought || {}).firemite > 0));
// Revives: a line each; the spell's hero is a new unit, counted as the hero.
const rv = r._log.filter((e) => e.kind === "revive");
assert.deepStrictEqual(rv.map((e) => e.how).sort(), ["phoenix", "spell"]);
const spell = r._revives.find((e) => e.how === "spell");
assert.ok(r._revivedIds.has(spell.id) && spell.id !== spell.was);
assert.strictEqual(V.armyAt(r, spell.frame).archer_queen.alive, 1);
// Pets under their heroes; the phoenix hatches once.
const pets = { barbarian_king: "phoenix", archer_queen: "poison_lizard", grand_warden: "diggy", dragon_duke: "frosty" };
for (const [hero, pet] of Object.entries(pets)) assert.strictEqual(r._log.find((e) => e.kind === "deploy" && e.troop === hero).pet, pet);
assert.ok(r._hatches.length >= 1 && r._hatches.every((e) => e.kind === "phoenix"));
assert.ok(r.frames.some((f) => f.tr.some((t) => t[7] & V.FLAG_EGG)));
// The angry spell's line says how many it made angry.
const angry = r._log.find((e) => e.kind === "spell" && e.troop === "angry_spell");
assert.ok(angry.angered >= 1);
assert.ok(r.frames.some((f) => f.tr.some((t) => t[7] & V.FLAG_ANGRY)));

// Older replays: none of it, and nothing breaks.
for (const name of ["th14", "old"]) {
  const o = load(name);
  assert.deepStrictEqual([o._casts.length, o._towerSpells.length, o._cloak.size, o._surfaces.length, o._breaths.length,
    o._revives.length, o._hearts.length, o._spent.length, o._hatches.length, o._hasTh15], [0, 0, 0, 0, 0, 0, 0, 0, 0, false]);
  assert.ok(o._fires.every((e) => !e.mite));
  assert.ok(o._log.every((e) => e.kind !== "revive" && e.kind !== "tower" && e.angered === undefined));
}
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_15_towers_cloaks_stuns_breaths_fires_and_revives(th15_replay, th14_replay, tmp_path):
    for name, r in [("th15", th15_replay), ("th14", th14_replay), ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH15_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH16_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
const r = load("th16"), S = r.static, nF = r.frames.length, B = S.buildings;
assert.ok(r._hasTh16);

// Ricochets: one event per bounce, each between two units.
const rc = r.frames.flatMap((f) => f.rc || []);
assert.strictEqual(r._ricochets.length, rc.length);
assert.ok(r._ricochets.every((e) => e.from !== e.to && r._ricochetAt[e.frame].includes(e)));
// The multi-archer tower's targets carry on between the frames they change, then end.
const mat = B.find((b) => b.archers > 0);
const first = r.frames.findIndex((f) => f.ma);
assert.ok(first > 0 && V.archersAt(r, first - 1, mat.id).length === 0 && V.archersAt(r, first, mat.id).length > 0);
assert.ok(V.archersAt(r, first + 1, mat.id).length > 0 && V.archersAt(r, nF - 1, mat.id).length === 0);
// The ruin witch: her rubble shrinks while she clears it and is gone after; a knight comes out of it.
assert.ok(r._clears.length >= 3);
for (const c of r._clears) {
  const from = r._clearFrom.get(c.id);
  assert.ok(from < c.frame && V.rubbleLeft(r, from - 1, c.id) === 1 && V.rubbleLeft(r, c.frame, c.id) === 0);
  const mid = V.rubbleLeft(r, Math.floor((from + c.frame) / 2), c.id);
  assert.ok(mid > 0 && mid < 1);
  assert.deepStrictEqual(V.witchAt(r, from, c.witch), [c.id, 1]);
}
assert.ok(r._knights.length >= 3 && r._knights.every((k) => r._clears.some((c) => c.id === k.rubble && c.frame < k.frame)));
const kn = r._log.filter((e) => e.kind === "knight");
assert.strictEqual(kn.length, r._knights.length);
assert.ok(kn.every((e) => e.by === "ruin_witch" && e.rubble));
assert.ok(V.armyAt(r, r._knights[0].frame).ruin_witch.brought.ruin_knight >= 1);
// Barrels: where they land, what came out of each (a line each, the castle troops on it).
const br = r._log.filter((e) => e.kind === "barrel");
assert.ok(br.length >= 3 && br.length === r._barrels.length);
assert.ok(r._barrels.every((e) => e.ids.length >= 7 && e.dropped <= e.frame));
assert.strictEqual(br.reduce((n, e) => n + e.castle, 0), 2);
assert.ok(!r._log.some((e) => e.kind === "castle"));
assert.ok(br.every((e) => e.units.giant === 1 && e.units.barbarian === 2));
assert.ok((V.armyAt(r, r._barrels[0].frame).troop_launcher.brought || {}).barbarian >= 1);
// The totem: what it stunned, its unit, and its line.
assert.strictEqual(r._totems.length, 1);
const totem = r._totems[0];
assert.ok(totem.stunned.length >= 1 && r._totemIds.has(totem.id));
assert.ok(r._log.find((e) => e.kind === "spell" && e.troop === "totem_spell").stunned === totem.stunned.length);
assert.ok((V.armyAt(r, totem.frame).totem_spell.brought || {}).totem === 1);
// The spirit fox hides itself and its hero for its hide time, again and again.
assert.ok(r._foxHides.length >= 3);
const hide = r._foxHides[0], span = Math.round(S.troop_info.spirit_fox.hides[0] / S.tick);
assert.ok(V.foxHiddenAt(r, hide.frame, hide.hero) && V.foxHiddenAt(r, hide.frame + span - 1, hide.fox));
assert.ok(!V.foxHiddenAt(r, hide.frame + span, hide.hero) && !V.foxHiddenAt(r, hide.frame - 1, hide.hero));
// The angry jelly sends its hero on: a line under the hero.
const wash = r._log.filter((e) => e.kind === "wash");
assert.ok(wash.length >= 1 && wash.every((e) => e.troop === "angry_jelly" && e.hero === "archer_queen"));
assert.ok(r.frames.some((f) => f.tr.some((t) => t[7] & V.FLAG_WASHED)));

// Older replays: none of it, and nothing breaks.
for (const name of ["th15", "old"]) {
  const o = load(name);
  assert.deepStrictEqual([o._ricochets.length, o._archerAims, o._witchRows, o._clears.length, o._knights.length, o._barrels.length,
    o._totems.length, o._totemIds.size, o._foxHides.length, o._hasTh16], [0, null, null, 0, 0, 0, 0, 0, 0, false]);
  assert.ok(o._log.every((e) => !["knight", "barrel", "wash"].includes(e.kind) && e.stunned === undefined));
  assert.strictEqual(V.rubbleLeft(o, o.frames.length - 1, 0), 1);
}
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_16_ricochets_archers_rubble_barrels_totems_and_pets(th16_replay, th15_replay, tmp_path):
    for name, r in [("th16", th16_replay), ("th15", th15_replay), ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH16_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


TH18_VIEWER_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));
// Town hall 18: the logger at the hall, the revenge tower's stages, the super wizard tower's bolts.
let r = load("th18"), B = r.static.buildings;
assert.ok(r._hasTh18);
const hall = B.find((b) => b.category === "town_hall"), rev = B.find((b) => b.stage_at), swt = B.find((b) => b.zap);
const logger = r._defs.find((d) => d.troop === "logger");
assert.ok(logger && r._guardianIds.has(logger.id) && r._guardianPost.get(logger.id) === hall.id);
const stages = r.frames.flatMap((f, i) => (f.rg || []).map(([id, k]) => [i, id, k]));
assert.ok(stages.length >= 2);
for (const [i, id, k] of stages) assert.ok(V.stageAt(r, i, id) === k && V.stageAt(r, i - 1, id) === k - 1);
assert.strictEqual(V.stageAt(r, 0, rev.id), 0);
assert.strictEqual(V.stageAt(r, 0, swt.id), -1);
assert.strictEqual(r._log.filter((e) => e.kind === "stage").length, stages.length);
assert.strictEqual(r._zaps.length, r.frames.reduce((n, f) => n + (f.zp || []).length, 0));
assert.ok(r._zaps.every((e) => e.id === swt.id && e.ids.length >= 1 && r._zapAt[e.frame].includes(e)));
assert.strictEqual(r._glogs.length, r.frames.reduce((n, f) => n + (f.gl || []).length, 0));
assert.ok(r._glogs.every((e) => e.id === logger.id && Math.hypot(e.ex - e.x, e.ey - e.y) > 1));
const defs = V.defendersAt(r, 0);
assert.ok(defs.logger.guardian && !defs.logger.hall);
assert.ok(r._log.some((e) => e.kind === "defender" && e.guardian && e.post === "town_hall"));
// Town hall 19: its own troops, the smasher on his shrine, the spiky tower's spikes.
r = load("th19"); B = r.static.buildings;
assert.ok(r._hasTh19);
const hall19 = B.find((b) => b.category === "town_hall"), spiky = B.find((b) => b.spikes);
assert.deepStrictEqual(hall19.hall_troops.slice(0, 2), ["archer", 15]);
assert.strictEqual(r._hallTroopIds.size, 15);
const last = r.frames.length - 1, d19 = V.defendersAt(r, last);
assert.ok(d19["archer@town_hall"].hall && d19["archer@town_hall"].out === 15 && d19["archer@town_hall"].total === 15);
assert.ok(d19.smasher.guardian);
assert.strictEqual(r._spikes.length, r.frames.reduce((n, f) => n + (f.sk || []).length, 0));
const woke = r.frames.findIndex((f) => (f.aw || []).includes(spiky.id));
assert.ok(woke > 0 && !V.awakeAt(r, woke - 1, spiky.id) && V.awakeAt(r, woke, spiky.id));
assert.ok(r._spikes.every((e) => e.frame >= woke));
assert.ok(r._log.some((e) => e.kind === "guard_rage" && e.troop === "smasher"));
assert.ok(r._log.some((e) => e.kind === "guard_down" && e.troop === "smasher" && e.rage));
assert.ok(r._guardRages.length === 1 && r._guardRages[0].radius > 0);
assert.ok(r._log.some((e) => e.kind === "defender" && e.hall && e.troop === "archer"));
// Replays from before town hall 18: none of it.
for (const name of ["th17", "old"]) {
  const o = load(name);
  assert.ok(!o._hasTh18 && !o._hasTh19 && !o._zaps.length && !o._spikes.length && !o._glogs.length && !o._guardRages.length);
  assert.ok(!o._log.some((e) => ["stage", "guard_rage", "guard_down"].includes(e.kind)));
  assert.ok(Object.values(V.defendersAt(o, o.frames.length - 1)).every((n) => !n.hall && !n.guardian));
}
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_town_hall_18_and_19_guardians_stages_bolts_spikes_and_hall_troops(th19_replay, th18_replay,
                                                                                              th17_replay, tmp_path):
    for name, r in [("th18", th18_replay), ("th19", th19_replay), ("th17", th17_replay), ("old", OLD_FORMAT_REPLAY)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    check = tmp_path / "check.cjs"
    check.write_text(TH18_VIEWER_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# Runs a built viewer page under node with a DOM and canvas that accept every
# call and do nothing, and draws every frame of every replay in it: what the
# page draws is not checked, only that drawing never throws.
DRAW_EVERY_FRAME = r"""
const fs = require("node:fs"), vm = require("node:vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const code = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]).join("\n");
function fake() {
  const store = {};
  return new Proxy(function () {}, {
    get(_, k) {
      if (k === Symbol.toPrimitive) return (hint) => (hint === "string" ? "" : 0);
      if (k === Symbol.iterator) return function* () {};
      if (k === "then") return undefined;
      if (k in store) return store[k];
      if (["width", "height", "clientWidth", "clientHeight", "offsetWidth"].includes(k)) return 600;
      if (k === "length") return 0;
      return (store[k] = fake());
    },
    set(_, k, v) { store[k] = v; return true; },
    apply() { return fake(); },
    construct() { return fake(); },
  });
}
const page = { document: fake(), location: { search: "", hash: "" }, console, performance: { now: () => Date.now() },
  requestAnimationFrame: () => 0, setTimeout: () => 0, getComputedStyle: () => fake(), devicePixelRatio: 1,
  addEventListener: () => {}, innerWidth: 1200, innerHeight: 800, localStorage: fake(), history: fake(), URLSearchParams,
  ResizeObserver: function () { return fake(); }, Path2D: function () { return fake(); }, Image: function () { return fake(); } };
page.window = page;
vm.createContext(page);
vm.runInContext(code, page, { filename: "page.js" });
let frames = 0;
const n = vm.runInContext("REPLAYS.length", page);
for (let i = 0; i < n; i++) {
  vm.runInContext(`load(${i})`, page);
  const nf = vm.runInContext("st.r.frames.length", page);
  for (let f = 0; f < nf; f++) { vm.runInContext(`setFrame(${f})`, page); frames++; }
  // The town hall 18 and 19 tooltips, for every building and every unit of the base, every tenth frame.
  vm.runInContext(`for (let f = 0; f < st.r.frames.length; f += 10) {
    for (const b of st.r._byId) th18BuildingText(st.r, f, b, hpAt(st.r, f, b.id));
    for (const d of st.r.frames[f].df || []) th18DefenderText(st.r, f, d, st.r._info[typeName(st.r, d)] || {});
  }`, page);
}
process.stdout.write(JSON.stringify({ replays: n, frames }));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_draws_every_frame_without_an_error(th19_replay, th18_replay, th17_replay, th16_replay, th15_replay, th14_replay,
                                                  th13_replay, th12_replay, tmp_path):
    replays = [th19_replay, th18_replay, th17_replay, th16_replay, th15_replay, th14_replay, th13_replay, th12_replay,
               OLD_FORMAT_REPLAY]
    page = write_viewer(replays, tmp_path / "v.html")
    (tmp_path / "draw.cjs").write_text(DRAW_EVERY_FRAME)
    done = subprocess.run([NODE, str(tmp_path / "draw.cjs"), str(page)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads(done.stdout) == {"replays": len(replays), "frames": sum(len(r["frames"]) for r in replays)}


def test_old_format_replay_still_builds_a_viewer_page(tmp_path):
    html = write_viewer([OLD_FORMAT_REPLAY], tmp_path / "old.html").read_text()
    assert _embedded(html, "REPLAYS") == [OLD_FORMAT_REPLAY]
    assert "function prepareReplay(" in html


# ---------------------------------------------------------------- editor and validator agree

# Kind of each problem clashrl.layouts.validate_layout can report (the same
# names the page's validateLayout gives its issues).
PROBLEM_KINDS = [
    ("town_hall", r"^no town hall$|town halls \(a base has exactly one\)$"),
    ("th_range", r"is outside \d+\.\.\d+; caps not checked$"),
    ("th_mismatch", r"but the layout was checked as TH\d+$"),
    ("unknown", r"is a real building the simulator does not model yet$|^unknown building "),
    ("bounds", r" is off the \d+x\d+ map$"),
    ("overlap", r" overlaps "),
    ("cap", r"^\d+ x \w+: TH\d+ (allows \d+|has none)$"),
    ("level_low", r"\(levels start at 1\)$"),
    ("level_sim", r"the simulator only has data up to level \d+$"),
    ("level_th", r": TH\d+ allows at most level \d+$"),
]


# validate_layout's messages about a building's mode (an unknown one, or one its level cannot hold;
# a guardian's post naming no guardian, a town hall 19 naming troops it does not hold).
MODE_PROBLEM = re.compile(r"\bmode\b|cannot be set to '|the guardian is one of|town hall holds one of")


def _problem_kind(message: str) -> str:
    kinds = [kind for kind, pattern in PROBLEM_KINDS if re.search(pattern, message)]
    assert len(kinds) == 1, f"validate_layout reported something the editor has no check for: {message!r}"
    return kinds[0]


def _agreement_cases() -> list[tuple[str, list[dict], int | None]]:
    """(name, layout, town hall level or None) for every layout both validators are run on."""
    cases = []
    for path in sorted((ROOT / "bases").glob("*.json")):
        cases.append((path.name, json.loads(path.read_text()), None))
    base = json.loads((ROOT / "bases" / "th5_compartment.json").read_text())
    taken = set()
    for d in base:
        s = stats.building(d["name"]).size
        taken |= {(d["x"] + i, d["y"] + j) for i in range(s) for j in range(s)}
    cannon = next(d for d in base if d["name"] == "cannon")
    hall = next(d for d in base if d["name"] == "town_hall")
    trap_at = {d["name"]: i for i, d in enumerate(base) if stats.building(d["name"]).is_trap}
    # A free tile touching a building's footprint, and a free 4x4 patch well away from the base.
    beside = next((d["x"] - 1, d["y"]) for d in base
                  if stats.building(d["name"]).size >= 3 and (d["x"] - 1, d["y"]) not in taken)
    assert all((x, y) not in taken for x in range(38, 42) for y in range(38, 42))

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((name, layout, th))

    def move(layout, i, x, y):
        layout[i]["x"], layout[i]["y"] = x, y

    variant("trap beside a building", lambda L: move(L, trap_at["bomb"], *beside))
    variant("trap on a building", lambda L: move(L, trap_at["bomb"], cannon["x"] + 1, cannon["y"] + 1))
    variant("trap on a trap", lambda L: move(L, trap_at["bomb"], L[trap_at["spring_trap"]]["x"], L[trap_at["spring_trap"]]["y"]))
    variant("air bomb on a wall", lambda L: move(L, trap_at["air_bomb"], *next((d["x"], d["y"]) for d in L if d["name"] == "wall")))
    variant("trap off the map", lambda L: move(L, trap_at["spring_trap"], 44, 3))
    variant("building off the map", lambda L: move(L, L.index(cannon), 42, -1))
    variant("one cannon too many", lambda L: L.append({"name": "cannon", "x": 38, "y": 38, "level": 1}))
    variant("one bomb too many", lambda L: L.append({"name": "bomb", "x": 40, "y": 40, "level": 1}))
    variant("level above the town hall's", lambda L: L[L.index(cannon)].update(level=7))
    variant("level above the data", lambda L: L[L.index(cannon)].update(level=99))
    variant("level zero", lambda L: L[L.index(cannon)].update(level=0))
    variant("no town hall", lambda L: L.remove(hall))
    variant("two town halls", lambda L: L.append({"name": "town_hall", "x": 38, "y": 38, "level": 5}))
    variant("town hall above every table", lambda L: L[L.index(hall)].update(level=max(stats.th_levels()) + 1))
    variant("unknown building", lambda L: L.append({"name": "moon_base", "x": 38, "y": 38, "level": 1}))
    variant("real building without sim data", lambda L: L.append({"name": "x_bow", "x": 38, "y": 38, "level": 1}))
    variant("unmodelled building overlapping", lambda L: L.append({"name": "x_bow", "x": cannon["x"], "y": cannon["y"], "level": 1}))
    variant("three things on one tile", lambda L: L.extend({"name": "bomb", "x": cannon["x"], "y": cannon["y"], "level": 1} for _ in range(2)))
    variant("checked as town hall 4", lambda L: None, th=4)
    variant("checked as its own level", lambda L: None, th=5)
    variant("town hall 3 building, checked as 5", lambda L: L[L.index(hall)].update(level=3), th=5)
    cases += _town_hall_7_cases()
    cases += _town_hall_9_cases()
    cases += _town_hall_10_cases()
    cases += _town_hall_11_cases()
    cases += _town_hall_12_cases()
    cases += _town_hall_13_cases()
    cases += _town_hall_14_cases()
    cases += _town_hall_15_cases()
    cases += _town_hall_16_cases()
    cases += _town_hall_17_cases()
    cases += _town_hall_18_cases()
    cases.append(("empty", [], None))
    cases.append(("only traps", [{"name": "bomb", "x": 3, "y": 3, "level": 1}, {"name": "air_bomb", "x": 4, "y": 3, "level": 1}], None))
    return cases


def _free_patch(taken: set, size: int, lo: int = 0, hi: int = 44) -> tuple[int, int]:
    """Top-left tile of a free size x size patch of the map."""
    return next((x, y) for x in range(lo, hi - size + 1) for y in range(lo, hi - size + 1)
                if all((x + i, y + j) not in taken for i in range(size) for j in range(size)))


def _town_hall_7_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town halls 6 and 7 add: a 2x2 trap, new buildings and their caps,
    and layouts that carry the optional keys (facing, troops)."""
    cases = []
    base = json.loads((ROOT / "bases" / "th7_compartment.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    assert size["giant_bomb"] == 2 and {"hidden_tesla", "air_sweeper", "seeking_air_mine", "dark_barracks", "hero_hall",
                                        "clan_castle"} <= set(at)
    cannon, wall, bomb = base[at["cannon"]], base[at["wall"]], base[at["bomb"]]
    patch = _free_patch(taken, 4)                       # room for anything up to 4x4, away from the rest
    # A free 2x2 whose right-hand side touches a building: where a giant bomb may sit.
    beside = next((d["x"] - 2, d["y"]) for d in base if size[d["name"]] >= 3
                  and all((d["x"] - 2 + i, d["y"] + j) not in taken for i in range(2) for j in range(2)) and d["x"] >= 2)

    def variant(name, change, th=None, source=base):
        layout = [dict(d) for d in source]
        change(layout)
        cases.append((f"th7: {name}", layout, th))

    def move(layout, i, x, y):
        layout[i]["x"], layout[i]["y"] = x, y

    def add(name, level=1, **extra):
        return lambda L: L.append({"name": name, "x": patch[0], "y": patch[1], "level": level, **extra})

    giant = at["giant_bomb"]
    variant("giant bomb beside a building", lambda L: move(L, giant, *beside))
    variant("giant bomb with one tile on a building", lambda L: move(L, giant, cannon["x"] - 1, cannon["y"] - 1))
    variant("giant bomb with one tile on a trap", lambda L: move(L, giant, bomb["x"] - 1, bomb["y"] - 1))
    variant("giant bomb on a wall", lambda L: move(L, giant, wall["x"], wall["y"]))
    variant("giant bomb half off the map", lambda L: move(L, giant, 43, patch[1]))
    variant("giant bomb in the last corner", lambda L: move(L, giant, 42, 42))
    variant("two giant bombs sharing a tile", lambda L: [move(L, i, patch[0] + k, patch[1] + k) for k, i in
                                                         enumerate(i for i, d in enumerate(L) if d["name"] == "giant_bomb")])
    for name in ("giant_bomb", "hidden_tesla", "air_sweeper", "seeking_air_mine", "dark_barracks"):
        variant(f"one {name} too many", add(name))
    variant("hidden tesla above the town hall's level", lambda L: L[at["hidden_tesla"]].update(level=stats.max_level("building", "hidden_tesla")))
    variant("checked as town hall 5", lambda L: None, th=5)
    variant("checked as town hall 6", lambda L: None, th=6)
    variant("its town hall lowered to 6", lambda L: L[at["town_hall"]].update(level=6))
    sixth = json.loads((ROOT / "bases" / "th6_turtle.json").read_text())
    variant("a town hall 6 base with a hidden tesla", add("hidden_tesla"), source=sixth)
    variant("a town hall 6 base with a giant bomb more", add("giant_bomb"), source=sixth)

    # The optional keys. validate_layout does not look at them; the simulator does.
    sweeper, castle, hall = at["air_sweeper"], at["clan_castle"], at["hero_hall"]
    top = stats.building("clan_castle", base[castle]["level"]).capacity
    variant("sweeper with a facing", lambda L: L[sweeper].update(facing=3))
    variant("sweeper moved, no facing", lambda L: move(L, sweeper, patch[0], patch[1]))
    variant("facing on a cannon", lambda L: L[at["cannon"]].update(facing=2))
    variant("castle with troops", lambda L: L[castle].update(troops=["archer", ["wizard", 3], {"name": "giant", "level": 2}]))
    variant("castle full to the brim", lambda L: L[castle].update(troops=["archer"] * top))
    variant("castle over its capacity", lambda L: L[castle].update(troops=["archer"] * (top + 1)))
    variant("castle with a hero", lambda L: L[castle].update(troops=["barbarian_king"]))
    variant("castle with a wall breaker", lambda L: L[castle].update(troops=["wall_breaker"]))
    variant("castle with a troop nobody knows", lambda L: L[castle].update(troops=["moon_knight"]))
    variant("castle with an empty list", lambda L: L[castle].update(troops=[]))
    variant("troops in a cannon", lambda L: L[at["cannon"]].update(troops=["archer"]))
    variant("troops on a trap", lambda L: L[at["bomb"]].update(troops=["archer"]))
    variant("hero hall without heroes", lambda L: L[hall].update(troops=[]))
    variant("hero hall with its king named", lambda L: L[hall].update(troops=[["barbarian_king", 3]]))
    variant("hero hall with an archer", lambda L: L[hall].update(troops=["archer"]))
    variant("options and an overlap", lambda L: (L[sweeper].update(facing=1), move(L, giant, cannon["x"], cannon["y"])))
    return cases


def _town_hall_9_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town halls 8 and 9 add: their caps, and the X-Bow's and the
    skeleton trap's modes and the level 3 hero hall's two slots, which the
    simulator checks when it builds the base."""
    cases = []
    base = json.loads((ROOT / "bases" / "th9_compartment.json").read_text())
    eighth = json.loads((ROOT / "bases" / "th8_compartment.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base + eighth}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size if any(d["name"] == name for d in base)}
    assert {"x_bow", "bomb_tower", "skeleton_trap", "helper_hut", "hero_hall", "dark_spell_factory"} <= set(at)
    assert base[at["hero_hall"]]["level"] == 3
    patch = _free_patch(taken, 4)
    xbow, trap, hall = at["x_bow"], at["skeleton_trap"], at["hero_hall"]

    def variant(name, change, th=None, source=base):
        layout = [dict(d) for d in source]
        change(layout)
        cases.append((f"th9: {name}", layout, th))

    def add(name, level=1, **extra):
        return lambda L: L.append({"name": name, "x": patch[0], "y": patch[1], "level": level, **extra})

    for name in ("x_bow", "bomb_tower", "helper_hut", "skeleton_trap"):
        variant(f"one {name} too many", add(name))
    variant("checked as town hall 8", lambda L: None, th=8)
    variant("a town hall 8 base with an X-Bow", lambda L: L.append({"name": "x_bow", "x": patch[0], "y": patch[1], "level": 1,
                                                                    "mode": "ground_and_air"}), source=eighth)
    variant("X-Bow set to ground and air", lambda L: L[xbow].update(mode="ground_and_air"))
    variant("X-Bow set to ground", lambda L: L[xbow].update(mode="ground"))
    variant("X-Bow without a mode", lambda L: L[xbow].pop("mode", None))
    variant("X-Bow set to air", lambda L: L[xbow].update(mode="air"))
    variant("mode on a cannon", lambda L: L[at["cannon"]].update(mode="ground"))
    variant("mode on a bomb", lambda L: L[at["bomb"]].update(mode="air"))
    variant("skeleton trap set to air", lambda L: L[trap].update(mode="air"))
    variant("skeleton trap without a mode", lambda L: L[trap].pop("mode", None))
    variant("skeleton trap set to flying", lambda L: L[trap].update(mode="flying"))
    variant("hero hall with the queen and the prince", lambda L: L[hall].update(troops=["archer_queen", ["minion_prince", 2]]))
    variant("hero hall with three heroes", lambda L: L[hall].update(troops=["barbarian_king", "archer_queen", "minion_prince"]))
    variant("level 2 hero hall with two heroes", lambda L: L[hall].update(level=2, troops=["barbarian_king", "archer_queen"]))
    variant("hero hall with a witch", lambda L: L[hall].update(troops=["witch"]))
    variant("castle with a golem", lambda L: L[at["clan_castle"]].update(troops=["golem"]))
    return cases


def _town_hall_10_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 10 adds: the inferno tower's modes and B.O.B's hut, and their caps."""
    cases = []
    base = json.loads((ROOT / "bases" / "th10_compartment.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    infernos = [i for i, d in enumerate(base) if d["name"] == "inferno_tower"]
    huts = sum(d["name"] == "bob_hut" for d in base)
    assert infernos and huts <= layouts.building_caps(10)["bob_hut"]
    patch = _free_patch(taken, 4)
    inferno = infernos[0]

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th10: {name}", layout, th))

    def huts_up_to(n):     # B.O.B's huts added (in the free patch) until the base has n
        return lambda L: L.extend({"name": "bob_hut", "x": patch[0] + 2 * (k % 2), "y": patch[1] + 2 * (k // 2), "level": 1}
                                  for k in range(n - huts))

    variant("one inferno_tower too many", lambda L: L.append({"name": "inferno_tower", "x": patch[0], "y": patch[1], "level": 1}))
    variant("B.O.B's huts up to the cap", huts_up_to(layouts.building_caps(10)["bob_hut"]))
    variant("one bob_hut too many", huts_up_to(layouts.building_caps(10)["bob_hut"] + 1))
    variant("B.O.B's hut checked as town hall 9", huts_up_to(max(1, huts)), th=9)
    variant("checked as town hall 9", lambda L: None, th=9)
    variant("inferno set to single", lambda L: L[inferno].update(mode="single"))
    variant("inferno set to multi", lambda L: L[inferno].update(mode="multi"))
    variant("inferno without a mode", lambda L: L[inferno].pop("mode", None))
    variant("inferno set to ground", lambda L: L[inferno].update(mode="ground"))
    variant("inferno set to air", lambda L: L[inferno].update(mode="air"))
    return cases


def _town_hall_11_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 11 adds: the eagle artillery, the crafting station, the
    tornado trap and hero banners (2x2, a cap of their own, no building), and a
    hero hall with the Grand Warden in it. Only layouts the simulator judges
    the way the validators do: see test_simulator_refuses_every_banner_overlap."""
    cases = []
    # The fixture's own banners are taken out; the cases below add their own.
    base = [d for d in json.loads((ROOT / "bases" / "th11_turtle.json").read_text()) if d["name"] != "hero_banner"]
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    size["hero_banner"] = stats.building("hero_banner").size
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size if any(d["name"] == name for d in base)}
    assert {"eagle_artillery", "crafting_station", "tornado_trap", "hero_hall"} <= set(at)
    assert "hero_banner" not in at and base[at["hero_hall"]]["level"] == 5
    patch = _free_patch(taken, 4)
    cap = layouts.building_caps(11)["hero_banner"]
    cannon = base[at["cannon"]]
    # A free 2x2 right beside a building (touching its left side).
    beside = next((d["x"] - 2, d["y"]) for d in base if size[d["name"]] >= 3 and d["x"] >= 2
                  and all((d["x"] - 2 + i, d["y"] + j) not in taken for i in range(2) for j in range(2)))

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th11: {name}", layout, th))

    def banners(n):        # n banners, side by side in the free patch
        return lambda L: L.extend({"name": "hero_banner", "x": patch[0] + 2 * (k % 2), "y": patch[1] + 2 * (k // 2), "level": 1}
                                  for k in range(n))

    def add(name, level=1):
        return lambda L: L.append({"name": name, "x": patch[0], "y": patch[1], "level": level})

    variant("banners up to the cap", banners(cap))
    variant("one hero_banner too many", banners(cap + 1))
    variant("a banner beside a building", lambda L: L.append({"name": "hero_banner", "x": beside[0], "y": beside[1], "level": 1}))
    variant("a banner on a cannon", lambda L: L.append({"name": "hero_banner", "x": cannon["x"], "y": cannon["y"], "level": 1}))
    variant("a banner half off the map", lambda L: L.append({"name": "hero_banner", "x": 43, "y": patch[1], "level": 1}))
    variant("a banner above its highest level", lambda L: L.append({"name": "hero_banner", "x": patch[0], "y": patch[1],
                                                                    "level": stats.max_level("building", "hero_banner") + 1}))
    variant("banners checked as town hall 10", banners(2), th=10)
    for name in ("eagle_artillery", "crafting_station", "tornado_trap"):
        variant(f"one {name} too many", add(name))
    variant("eagle artillery above the town hall's level",
            lambda L: L[at["eagle_artillery"]].update(level=stats.max_level("building", "eagle_artillery")))
    hall = at["hero_hall"]
    variant("hero hall with the Warden", lambda L: (L[hall].update(troops=["barbarian_king", "archer_queen", "grand_warden"]),
                                                    banners(3)(L)))
    variant("hero hall with four heroes", lambda L: L[hall].update(
        troops=["barbarian_king", "archer_queen", "grand_warden", "minion_prince"]))
    variant("hero hall with only the Warden, at level 1", lambda L: L[hall].update(level=1, troops=[["grand_warden", 1]]))
    return cases


def _town_hall_12_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 12 adds: the workshop (one, up to level 3), the town
    hall at level 12 (the Giga Tesla is part of it), the Minion Prince in the
    hero hall; three banners still."""
    cases = []
    base = json.loads((ROOT / "bases" / "th12_turtle.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    assert base[at["town_hall"]]["level"] == 12 and base[at["workshop"]]["level"] == 3
    assert sum(d["name"] == "hero_banner" for d in base) == layouts.building_caps(12)["hero_banner"] == 3
    patch = _free_patch(taken, 4)

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th12: {name}", layout, th))

    variant("as it is, checked as town hall 12", lambda L: None, th=12)
    variant("one workshop too many", lambda L: L.append({"name": "workshop", "x": patch[0], "y": patch[1], "level": 1}))
    variant("workshop above its highest level", lambda L: L[at["workshop"]].update(
        level=stats.max_level("building", "workshop") + 1))
    variant("workshop at level 1", lambda L: L[at["workshop"]].update(level=1))
    variant("checked as town hall 11 (no workshop there)", lambda L: None, th=11)
    variant("town hall above level 12", lambda L: L[at["town_hall"]].update(level=13))
    variant("one hero banner too many", lambda L: L.append({"name": "hero_banner", "x": patch[0], "y": patch[1], "level": 1}))
    variant("no workshop", lambda L: L.pop(at["workshop"]))
    variant("hero hall with the Minion Prince", lambda L: L[at["hero_hall"]].update(
        troops=["barbarian_king", "archer_queen", "minion_prince"]))
    return cases


def _town_hall_13_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 13 adds: two scattershots (up to level 2), the town hall
    at level 13 (the Giga Inferno is part of it), the Royal Champion in the
    hero hall, and a fourth hero banner."""
    cases = []
    base = json.loads((ROOT / "bases" / "th13_turtle.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    assert base[at["town_hall"]]["level"] == 13
    assert sum(d["name"] == "scattershot" for d in base) == layouts.building_caps(13)["scattershot"] == 2
    assert sum(d["name"] == "hero_banner" for d in base) == layouts.building_caps(13)["hero_banner"] == 4
    patch = _free_patch(taken, 3)

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th13: {name}", layout, th))

    variant("as it is, checked as town hall 13", lambda L: None, th=13)
    variant("one scattershot too many", lambda L: L.append({"name": "scattershot", "x": patch[0], "y": patch[1], "level": 1}))
    variant("scattershot above its highest level", lambda L: L[at["scattershot"]].update(
        level=stats.max_level("building", "scattershot") + 1))
    variant("scattershot at level 1", lambda L: L[at["scattershot"]].update(level=1))
    variant("checked as town hall 12 (no scattershot, three banners)", lambda L: None, th=12)
    variant("town hall above level 13", lambda L: L[at["town_hall"]].update(level=14))
    variant("one hero banner too many", lambda L: L.append({"name": "hero_banner", "x": patch[0], "y": patch[1], "level": 1}))
    variant("no scattershot", lambda L: L.pop(at["scattershot"]))
    variant("scattershot on the town hall", lambda L: L[at["scattershot"]].update(
        x=base[at["town_hall"]]["x"], y=base[at["town_hall"]]["y"]))
    variant("hero hall with the Royal Champion", lambda L: L[at["hero_hall"]].update(
        troops=["barbarian_king", "archer_queen", "royal_champion"]))
    variant("hero hall with the Royal Champion, checked as 12", lambda L: L[at["hero_hall"]].update(
        troops=["royal_champion"]), th=12)
    return cases


def _town_hall_14_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 14 adds: the pet house, builder's huts up to level 4 (armed
    from 2), and the town hall at 14."""
    cases = []
    base = json.loads((ROOT / "bases" / "th14_spread.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    assert base[at["town_hall"]]["level"] == 14
    assert sum(d["name"] == "pet_house" for d in base) == layouts.building_caps(14)["pet_house"] == 1
    assert sum(d["name"] == "builder_hut" for d in base) == layouts.building_caps(14)["builder_hut"]
    patch = _free_patch(taken, 3)

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th14: {name}", layout, th))

    variant("as it is, checked as town hall 14", lambda L: None, th=14)
    variant("one pet house too many", lambda L: L.append({"name": "pet_house", "x": patch[0], "y": patch[1], "level": 1}))
    variant("one builder's hut too many", lambda L: L.append({"name": "builder_hut", "x": patch[0], "y": patch[1], "level": 1}))
    variant("builder's hut above its highest level", lambda L: L[at["builder_hut"]].update(
        level=stats.max_level("building", "builder_hut") + 1))
    variant("builder's hut at level 1", lambda L: L[at["builder_hut"]].update(level=1))
    variant("pet house above its highest level", lambda L: L[at["pet_house"]].update(
        level=stats.max_level("building", "pet_house") + 1))
    variant("checked as town hall 13 (no pet house, unarmed huts)", lambda L: None, th=13)
    variant("no pet house, checked as 13", lambda L: L.pop(at["pet_house"]), th=13)
    variant("town hall above level 14", lambda L: L[at["town_hall"]].update(level=15))
    variant("no pet house", lambda L: L.pop(at["pet_house"]))
    variant("pet house on the town hall", lambda L: L[at["pet_house"]].update(
        x=base[at["town_hall"]]["x"], y=base[at["town_hall"]]["y"]))
    return cases


def _town_hall_15_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 15 adds: the monolith, two spell towers whose spell
    comes with the level (rage from 1, poison from 2, invisibility from 3),
    and the town hall at 15."""
    cases = []
    base = json.loads((ROOT / "bases" / "th15_corner.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    tower = {d.get("mode"): i for i, d in enumerate(base) if d["name"] == "spell_tower"}
    assert base[at["town_hall"]]["level"] == 15 and set(tower) == {"rage", "invisibility"}
    assert sum(d["name"] == "spell_tower" for d in base) == layouts.building_caps(15)["spell_tower"] == 2
    assert sum(d["name"] == "monolith" for d in base) == layouts.building_caps(15)["monolith"] == 1
    patch = _free_patch(taken, 3)

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th15: {name}", layout, th))

    def holds(mode, level, which="rage"):
        return lambda L: L[tower[which]].update(mode=mode, level=level)

    variant("as it is, checked as town hall 15", lambda L: None, th=15)
    variant("one spell tower too many", lambda L: L.append({"name": "spell_tower", "x": patch[0], "y": patch[1], "level": 1}))
    variant("one monolith too many", lambda L: L.append({"name": "monolith", "x": patch[0], "y": patch[1], "level": 1}))
    variant("spell tower above its highest level", lambda L: L[tower["rage"]].update(
        level=stats.max_level("building", "spell_tower") + 1))
    variant("monolith above its highest level", lambda L: L[at["monolith"]].update(
        level=stats.max_level("building", "monolith") + 1))
    variant("checked as town hall 14 (no monolith, no spell towers)", lambda L: None, th=14)
    variant("town hall above level 15", lambda L: L[at["town_hall"]].update(level=16))
    variant("spell tower on the monolith", lambda L: L[tower["rage"]].update(
        x=base[at["monolith"]]["x"], y=base[at["monolith"]]["y"]))
    variant("rage at level 1", holds("rage", 1))
    variant("poison at level 1", holds("poison", 1))
    variant("poison at level 2", holds("poison", 2))
    variant("invisibility at level 2", holds("invisibility", 2, "invisibility"))
    variant("invisibility at level 1", holds("invisibility", 1, "invisibility"))
    variant("spell tower without a mode, at level 1", lambda L: (L[tower["rage"]].pop("mode"), L[tower["rage"]].update(level=1)))
    variant("spell tower with a spell it has not", holds("haste", 3))
    variant("monolith with a mode", lambda L: L[at["monolith"]].update(mode="rage"))
    return cases



def _town_hall_16_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 16 adds: two ricochet cannons and two multi-archer
    towers (3x3 defenses; fewer cannons and archer towers, merged into
    them), the town hall at 16, and every town hall 16 base as it is."""
    cases = []
    base = json.loads((ROOT / "bases" / "th16_corner.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    caps = layouts.building_caps(16)
    assert base[at["town_hall"]]["level"] == 16
    for name in ("ricochet_cannon", "multi_archer_tower"):
        assert size[name] == 3 and sum(d["name"] == name for d in base) == caps[name] == 2
    patch = _free_patch(taken, 3)

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th16: {name}", layout, th))

    variant("as it is, checked as town hall 16", lambda L: None, th=16)
    variant("checked as town hall 15 (no ricochet cannons, no multi-archer towers)", lambda L: None, th=15)
    variant("one ricochet cannon too many", lambda L: L.append({"name": "ricochet_cannon", "x": patch[0], "y": patch[1], "level": 1}))
    variant("one multi-archer tower too many",
            lambda L: L.append({"name": "multi_archer_tower", "x": patch[0], "y": patch[1], "level": 1}))
    variant("one cannon too many", lambda L: L.append({"name": "cannon", "x": patch[0], "y": patch[1], "level": 1}))
    variant("ricochet cannon above its highest level", lambda L: L[at["ricochet_cannon"]].update(
        level=stats.max_level("building", "ricochet_cannon") + 1))
    variant("multi-archer tower above its highest level", lambda L: L[at["multi_archer_tower"]].update(
        level=stats.max_level("building", "multi_archer_tower") + 1))
    variant("ricochet cannon at level 2, checked as town hall 15", lambda L: L[at["ricochet_cannon"]].update(level=2), th=15)
    variant("town hall above level 16", lambda L: L[at["town_hall"]].update(level=17))
    variant("multi-archer tower on the ricochet cannon", lambda L: L[at["multi_archer_tower"]].update(
        x=base[at["ricochet_cannon"]]["x"] + 1, y=base[at["ricochet_cannon"]]["y"] + 1))
    variant("ricochet cannon off the map", lambda L: L[at["ricochet_cannon"]].update(x=43, y=0))
    variant("ricochet cannon with a mode", lambda L: L[at["ricochet_cannon"]].update(mode="multi"))
    for path in sorted((ROOT / "bases").glob("th16_*.json")):
        cases.append((f"th16: {path.stem} as it is", json.loads(path.read_text()), None))
    return cases

def _town_hall_17_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town hall 17 adds: a multi-gear tower with its two modes, two
    firespitters (each faces one way, in steps of 90 degrees), the giga bomb
    (a 2x2 trap), the town hall at 17, and every town hall 17 base as it is."""
    cases = []
    base = json.loads((ROOT / "bases" / "th17_corner.json").read_text())
    size = {d["name"]: stats.building(d["name"]).size for d in base}
    taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
    at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
    caps = layouts.building_caps(17)
    assert base[at["town_hall"]]["level"] == 17
    for name, n, s in (("multi_gear_tower", 1, 3), ("firespitter", 2, 3), ("giga_bomb", 1, 2)):
        assert size[name] == s and sum(d["name"] == name for d in base) == caps[name] == n, name
    patch = _free_patch(taken, 3)
    wall = next(d for d in base if d["name"] == "wall")

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((f"th17: {name}", layout, th))

    def add(name, **more):
        return lambda L: L.append({"name": name, "x": patch[0], "y": patch[1], "level": 1, **more})

    variant("as it is, checked as town hall 17", lambda L: None, th=17)
    variant("checked as town hall 16 (no multi-gear tower, firespitter or giga bomb)", lambda L: None, th=16)
    variant("one multi-gear tower too many", add("multi_gear_tower"))
    variant("one firespitter too many", add("firespitter"))
    variant("one giga bomb too many", add("giga_bomb"))
    variant("a cannon (merged into the multi-gear tower)", add("cannon"))
    variant("multi-gear tower above its highest level", lambda L: L[at["multi_gear_tower"]].update(
        level=stats.max_level("building", "multi_gear_tower") + 1))
    variant("giga bomb above its highest level", lambda L: L[at["giga_bomb"]].update(level=stats.max_level("building", "giga_bomb") + 1))
    variant("town hall above level 17", lambda L: L[at["town_hall"]].update(level=18))
    variant("multi-gear tower in fast attack mode", lambda L: L[at["multi_gear_tower"]].update(mode="fast_attack"))
    variant("multi-gear tower in long range mode", lambda L: L[at["multi_gear_tower"]].update(mode="long_range"))
    variant("multi-gear tower with a mode it has not", lambda L: L[at["multi_gear_tower"]].update(mode="multi"))
    variant("firespitter with a mode", lambda L: L[at["firespitter"]].update(mode="fast_attack"))
    for k in range(8):
        variant(f"firespitter facing {k}", lambda L, k=k: L[at["firespitter"]].update(facing=k))
    variant("both firespitters facing, moved", lambda L: [d.update(facing=6, x=d["x"], y=d["y"]) for d in L if d["name"] == "firespitter"]
            and L[at["firespitter"]].update(x=patch[0], y=patch[1]))
    variant("facing on a multi-gear tower", lambda L: L[at["multi_gear_tower"]].update(facing=2))
    variant("giga bomb on a wall", lambda L: L[at["giga_bomb"]].update(x=wall["x"], y=wall["y"]))
    variant("giga bomb half off the map", lambda L: L[at["giga_bomb"]].update(x=43, y=0))
    variant("firespitter on the multi-gear tower", lambda L: L[at["firespitter"]].update(
        x=base[at["multi_gear_tower"]]["x"] + 1, y=base[at["multi_gear_tower"]]["y"] + 1))
    for path in sorted((ROOT / "bases").glob("th17_*.json")):
        cases.append((f"th17: {path.stem} as it is", json.loads(path.read_text()), None))
    return cases


def _town_hall_18_cases() -> list[tuple[str, list[dict], int | None]]:
    """What town halls 18 and 19 add: the revenge tower and super wizard
    towers, the town hall's mode (its guardian at 18, its troops at 19), the
    guardian shrine and its guardian, spiky and firecracker towers, and every
    town hall 18 and 19 base as it is."""
    cases = []
    for th, src in ((18, "th18_corner"), (19, "th19_corner")):
        base = json.loads((ROOT / "bases" / f"{src}.json").read_text())
        size = {d["name"]: stats.building(d["name"]).size for d in base}
        taken = {(d["x"] + i, d["y"] + j) for d in base for i in range(size[d["name"]]) for j in range(size[d["name"]])}
        at = {name: next(i for i, d in enumerate(base) if d["name"] == name) for name in size}
        caps = layouts.building_caps(th)
        assert base[at["town_hall"]]["level"] == th
        new = (("revenge_tower", 1), ("super_wizard_tower", 2)) + ((("spiky_tower", 2), ("firecracker_tower", 2),
                                                                     ("guardian_shrine", 1)) if th == 19 else ())
        for name, n in new:
            assert size[name] == 3 and sum(d["name"] == name for d in base) == caps[name] == n, name
        patch = _free_patch(taken, 3)

        def variant(name, change, th_=None, base=base, th=th):
            layout = [dict(d) for d in base]
            change(layout)
            cases.append((f"th{th}: {name}", layout, th_))

        def add(name, level=1, **more):
            return lambda L: L.append({"name": name, "x": patch[0], "y": patch[1], "level": level, **more})

        hall = at["town_hall"]
        variant(f"as it is, checked as town hall {th}", lambda L: None, th_=th)
        variant(f"checked as town hall {th - 1}", lambda L: None, th_=th - 1)
        for name, _ in new:
            variant(f"one {name} too many", add(name))
        variant("revenge tower above its highest level", lambda L: L[at["revenge_tower"]].update(
            level=stats.max_level("building", "revenge_tower") + 1))
        variant("revenge tower with a mode", lambda L: L[at["revenge_tower"]].update(mode="ground"))
        variant("super wizard tower with a mode", lambda L: L[at["super_wizard_tower"]].update(mode="multi"))
        guardians = ("longshot", "smasher", "logger")
        troops = ("barbarian", "archer", "wizard")
        for mode in (guardians if th == 18 else troops):
            variant(f"town hall with mode {mode}", lambda L, mode=mode: L[hall].update(mode=mode))
        variant("town hall with a mode it has not", lambda L: L[hall].update(mode="archer" if th == 18 else "logger"))
        variant(f"town hall lowered to {th - 1}, mode kept", lambda L: L[hall].update(level=th - 1, mode="logger" if th == 18 else "archer"))
        if th == 18:
            variant("a guardian shrine (not before 19)", add("guardian_shrine", mode="smasher"))
            variant("a spiky tower (not before 19)", add("spiky_tower"))
            variant("town hall 18 raised to 19 with its guardian", lambda L: L[hall].update(level=19, mode="logger"))
        else:
            shrine = at["guardian_shrine"]
            for mode in guardians:
                variant(f"guardian shrine with mode {mode}", lambda L, mode=mode: L[shrine].update(mode=mode))
            variant("guardian shrine with a mode it has not", lambda L: L[shrine].update(mode="archer"))
            variant("guardian shrine above its highest level", lambda L: L[shrine].update(
                level=stats.max_level("building", "guardian_shrine") + 1))
            variant("an archer tower (merged into the firecracker tower)", add("archer_tower"))
            variant("a scattershot (merged into the firecracker tower)", add("scattershot"))
            variant("spiky tower with a mode", lambda L: L[at["spiky_tower"]].update(mode="ground"))
        for path in sorted((ROOT / "bases").glob(f"th{th}_*.json")):
            cases.append((f"th{th}: {path.stem} as it is", json.loads(path.read_text()), None))
    return cases


AGREEMENT_CHECK = r"""
const fs = require("node:fs");
const L = require(process.argv[2]);
const data = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const catalog = {};
for (const b of data.catalog) catalog[b.name] = b;
const out = cases.map(([name, layout, th]) => {
  const items = L.parseLayoutJSON(layout).layout;
  const rules = { th, caps: data.caps, levels: data.levels, sizes: data.real_sizes };
  const all = L.validateLayout(items, catalog, data.map_size, Object.assign({ options: data.options }, rules)).issues;
  // Kind "option" is the editor's own check of facing and troops, which validate_layout does not make:
  // it is set apart here, and leaving the option tables out must give exactly the rest.
  const mirror = all.filter((i) => i.kind !== "option"), option = all.filter((i) => i.kind === "option");
  const plain = L.validateLayout(items, catalog, data.map_size, rules);
  if (JSON.stringify(plain.issues) !== JSON.stringify(mirror)) throw new Error(name + ": option checks changed the other issues");
  const facings = [];
  items.forEach((it, i) => {
    const sw = data.options.sweepers[it.name]; if (!sw) return;
    const step = sw.step || 1, k = ((it.facing % 8) + 8) % 8;     // a firespitter turns in steps of 2
    facings.push([it.x, it.y, Number.isFinite(it.facing) ? k - (k % step) : L.autoFacing(items, catalog, i, step)]);
  });
  return { name, kinds: mirror.map((i) => i.kind).sort(), th: plain.th, errors: mirror.filter((i) => i.severity === "error").length,
    optionErrors: option.filter((i) => i.severity === "error").length, optionWarnings: option.filter((i) => i.severity === "warning").length,
    facings, written: L.serializeLayout(items) };
});
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_editor_validation_agrees_with_validate_layout(tmp_path):
    cases = _agreement_cases()
    (tmp_path / "data.json").write_text(json.dumps(web.editor_data()))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "check.cjs").write_text(AGREEMENT_CHECK)
    done = subprocess.run([NODE, str(tmp_path / "check.cjs"), str(web.WEB_DIR / "logic.js"),
                           str(tmp_path / "data.json"), str(tmp_path / "cases.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    editor = {row["name"]: row for row in json.loads(done.stdout)}

    seen, modes_seen = set(), 0
    for name, layout, th in cases:
        problems = layouts.validate_layout(layout, th, max_reports=10_000)
        # A mode the building cannot have is an option error in the editor (it says so beside the
        # mode picker), not one of the layout's problems.
        modes = [m for m in problems if MODE_PROBLEM.search(m)]
        problems = [m for m in problems if not MODE_PROBLEM.search(m)]
        expected = sorted(_problem_kind(m) for m in problems)
        assert editor[name]["kinds"] == expected, f"{name}: editor {editor[name]['kinds']}, validate_layout {problems}"
        assert editor[name]["errors"] == len(problems)   # every one of them counts as an error in the editor
        assert editor[name]["optionErrors"] >= len(modes), f"{name}: validate_layout {modes}"
        modes_seen += len(modes)
        seen |= set(expected)
        # The page writes a layout back out as it came in, optional keys included (an empty troops list
        # only says something on a hero hall).
        assert editor[name]["written"] == [
            {k: v for k, v in d.items() if k != "troops" or v or d["name"] == "hero_hall"} for d in layout]
        # What the simulator itself accepts: a World can be built exactly when nothing overlaps or leaves
        # the map and the editor has no error about a facing or troops.
        if not {"unknown"} & set(expected) and layout:
            placements = [Placement(d["name"], d["x"], d["y"], max(1, d["level"]), d.get("facing"), d.get("troops"),
                                    d.get("mode")) for d in layout]
            if {"overlap", "bounds"} & set(expected) or editor[name]["optionErrors"]:
                with pytest.raises(ValueError):
                    World(placements, {})
            else:
                world = World(placements, {})
                # A sweeper points where the page draws it: its facing, or away from the middle of the base.
                sweepers = [(b.x, b.y, round(b.facing / (math.pi / 4)) % 8) for b in world.buildings if b.stats.push > 0 or b.arc]
                assert sorted(map(tuple, editor[name]["facings"])) == sorted(sweepers), name
    # The shipped bases are valid in both (with nothing to say about options), and the cases reach every kind of problem.
    shipped = [p.name for p in (ROOT / "bases").glob("*.json")]
    assert all(editor[n]["kinds"] == [] and editor[n]["optionErrors"] == editor[n]["optionWarnings"] == 0 for n in shipped)
    assert sum(len(editor[n]["facings"]) for n in shipped) >= 6          # the town hall 6 and 7 bases have sweepers
    assert editor["trap beside a building"]["kinds"] == [] and editor["trap on a building"]["kinds"] == ["overlap"]
    assert editor["trap on a trap"]["kinds"] == ["overlap"]
    assert seen == {kind for kind, _ in PROBLEM_KINDS}
    assert modes_seen > 0          # and the cases include modes the building cannot have

    # Town hall 7: the 2x2 trap, the new caps, and the optional keys.
    def th7(name):
        row = editor[f"th7: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    assert th7("giant bomb beside a building") == ([], 0, 0) and th7("giant bomb in the last corner") == ([], 0, 0)
    for name in ("giant bomb with one tile on a building", "giant bomb with one tile on a trap", "giant bomb on a wall",
                 "two giant bombs sharing a tile"):
        kinds, *rest = th7(name)
        assert set(kinds) == {"overlap"} and rest == [0, 0], name     # it may lie on more than one thing
    assert th7("giant bomb half off the map") == (["bounds"], 0, 0)
    for name in ("giant_bomb", "hidden_tesla", "air_sweeper", "seeking_air_mine", "dark_barracks"):
        assert th7(f"one {name} too many") == (["cap"], 0, 0), name
    assert th7("a town hall 6 base with a hidden tesla") == (["cap"], 0, 0)
    assert {"cap", "level_th", "th_mismatch"} <= set(th7("checked as town hall 5")[0])
    for name in ("sweeper with a facing", "sweeper moved, no facing", "castle with troops", "castle full to the brim",
                 "castle with an empty list", "hero hall without heroes", "hero hall with its king named"):
        assert th7(name) == ([], 0, 0), name
    for name in ("castle over its capacity", "castle with a hero", "castle with a wall breaker",
                 "castle with a troop nobody knows", "troops in a cannon", "hero hall with an archer"):
        assert th7(name) == ([], 1, 0), name
    assert th7("facing on a cannon") == ([], 0, 1) and th7("troops on a trap") == ([], 0, 1)
    assert set(th7("options and an overlap")[0]) == {"overlap"} and th7("options and an overlap")[1:] == (0, 0)

    # Town hall 17: the new caps, the multi-gear tower's modes, the firespitter's facing in 90 degree steps.
    def th17(name):
        row = editor[f"th17: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    for name in ("as it is, checked as town hall 17", "multi-gear tower in fast attack mode", "multi-gear tower in long range mode",
                 "both firespitters facing, moved"):
        assert th17(name) == ([], 0, 0), name
    for name in ("one multi-gear tower too many", "one firespitter too many", "one giga bomb too many",
                 "a cannon (merged into the multi-gear tower)"):
        assert th17(name) == (["cap"], 0, 0), name
    assert {"cap", "th_mismatch"} <= set(th17("checked as town hall 16 (no multi-gear tower, firespitter or giga bomb)")[0])
    assert th17("multi-gear tower with a mode it has not")[1] == 1 and th17("firespitter with a mode")[1] == 1
    for k in range(8):
        assert th17(f"firespitter facing {k}") == ([], 0, k % 2), k       # an odd facing is read one step back
    assert th17("facing on a multi-gear tower") == ([], 0, 1)
    assert set(th17("giga bomb on a wall")[0]) == {"overlap"} and th17("giga bomb half off the map")[0] == ["bounds"]

    # Town hall 11: banners have a cap of their own and take room like a building; the eagle, the crafting
    # station and the tornado trap are capped too; the Warden may defend.
    def th11(name):
        row = editor[f"th11: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    for name in ("banners up to the cap", "a banner beside a building", "hero hall with the Warden",
                 "hero hall with only the Warden, at level 1"):
        assert th11(name) == ([], 0, 0), name
    for name in ("hero_banner", "eagle_artillery", "crafting_station", "tornado_trap"):
        assert th11(f"one {name} too many") == (["cap"], 0, 0), name
    assert th11("a banner on a cannon")[0] == ["overlap"] and th11("a banner half off the map")[0] == ["bounds"]
    assert "level_sim" in th11("a banner above its highest level")[0]
    assert {"cap", "th_mismatch"} <= set(th11("banners checked as town hall 10")[0])
    assert th11("hero hall with four heroes")[1] == 1

    # Town hall 15: the monolith and the spell towers are capped; a spell tower's spell comes with its level
    # (the simulator refuses poison below 2 and invisibility below 3: an error in the editor too).
    def th15(name):
        row = editor[f"th15: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    for name in ("as it is, checked as town hall 15", "rage at level 1", "poison at level 2",
                 "spell tower without a mode, at level 1"):
        assert th15(name) == ([], 0, 0), name
    for name in ("spell tower", "monolith"):
        assert th15(f"one {name} too many") == (["cap"], 0, 0), name
    for name in ("poison at level 1", "invisibility at level 2", "invisibility at level 1", "spell tower with a spell it has not",
                 "monolith with a mode"):
        assert th15(name) == ([], 1, 0), name
    assert "level_sim" in th15("spell tower above its highest level")[0] and "level_sim" in th15("monolith above its highest level")[0]
    assert {"cap", "th_mismatch"} <= set(th15("checked as town hall 14 (no monolith, no spell towers)")[0])
    assert th15("spell tower on the monolith")[0] == ["overlap"]

    # Town hall 9: the caps, and the modes and hero slots the simulator checks.
    def th9(name):
        row = editor[f"th9: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    for name in ("x_bow", "bomb_tower", "helper_hut", "skeleton_trap"):
        assert th9(f"one {name} too many") == (["cap"], 0, 0), name
    assert th9("a town hall 8 base with an X-Bow") == (["cap"], 0, 0)
    assert "cap" in th9("checked as town hall 8")[0]
    for name in ("X-Bow set to ground and air", "X-Bow set to ground", "X-Bow without a mode", "skeleton trap set to air",
                 "skeleton trap without a mode", "hero hall with the queen and the prince", "castle with a golem"):
        assert th9(name) == ([], 0, 0), name
    for name in ("X-Bow set to air", "mode on a cannon", "mode on a bomb", "skeleton trap set to flying",
                 "hero hall with three heroes", "level 2 hero hall with two heroes", "hero hall with a witch"):
        assert th9(name) == ([], 1, 0), name
    # The modes the shipped bases set are written back out and reach the simulator.
    xbows = [d.get("mode") for d in editor["th9: X-Bow set to ground and air"]["written"] if d["name"] == "x_bow"]
    assert "ground_and_air" in xbows

    # Town hall 10: the inferno tower's modes, its cap and B.O.B's hut's.
    def th10(name):
        row = editor[f"th10: {name}"]
        return row["kinds"], row["optionErrors"], row["optionWarnings"]
    for name in ("inferno_tower", "bob_hut"):
        assert th10(f"one {name} too many") == (["cap"], 0, 0), name
    assert "cap" in th10("checked as town hall 9")[0] and "cap" in th10("B.O.B's hut checked as town hall 9")[0]
    assert th10("B.O.B's huts up to the cap") == ([], 0, 0)
    for name in ("inferno set to single", "inferno set to multi", "inferno without a mode"):
        assert th10(name) == ([], 0, 0), name
    for name in ("inferno set to ground", "inferno set to air"):
        assert th10(name) == ([], 1, 0), name
    assert {d.get("mode") for d in editor["th10: inferno set to multi"]["written"] if d["name"] == "inferno_tower"} >= {"multi"}


# ---------------------------------------------------------------- scripts/replay.py

def test_replay_script_reads_the_town_hall_level_from_the_layout(tmp_path, capsys):
    out = _script_module("replay").main(["--agent", "funnel", "--layout", str(ROOT / "bases" / "th2_corner.json"),
                                         "--bases", "1", "--no-open", "--out", str(tmp_path / "r.html")])
    (replay,) = _embedded(out.read_text(), "REPLAYS")
    assert replay["label"] == "funnel · th2_corner · run 1"
    assert replay["static"]["army"] == CHALLENGE_ARMIES[2]      # the town hall 2 army, without --th
    hall = next(b for b in replay["static"]["buildings"] if b["name"] == "town_hall")
    assert hall["level"] == 2
    assert "th2_corner" in capsys.readouterr().out


def test_replay_script_fills_the_clan_castle_when_a_siege_machine_carries_it(tmp_path):
    mod = _script_module("replay")
    army = {"wall_wrecker": 1, "wizard": 4}
    auto = mod.castle_troops("auto", 12, army)
    assert auto and set(auto) <= set(mod.DEFAULT_CASTLE)
    assert sum(stats.troop(n, 1).housing for n in auto) <= stats.castle_capacity(12)
    assert mod.castle_troops("auto", 12, {"wizard": 4}) == []          # nothing to carry them
    assert mod.castle_troops("none", 12, army) == []
    assert mod.castle_troops("wizard:2,valkyrie", 12, army) == ["wizard", "wizard", "valkyrie"]
    with pytest.raises(SystemExit):
        mod.castle_troops("dragonfly:2", 12, army)
    out = mod.main(["--agent", "funnel", "--layout", str(ROOT / "bases" / "th12_spread.json"), "--army", "full",
                    "--bases", "1", "--no-open", "--out", str(tmp_path / "r.html")])
    (replay,) = _embedded(out.read_text(), "REPLAYS")
    assert replay["static"]["army"]["wall_wrecker"] == 1                # the full town hall 12 army has one
    assert [n for n, _ in replay["static"]["castle_troops"]] == auto
    assert sum(m["n"] for m in replay["summons"] if m.get("castle")) in (0, len(auto))   # all at once, if at all


def test_replay_script_fills_the_clan_castle_at_town_hall_13(tmp_path):
    """At 13 the castle holds 45 housing space, and the full army's log launcher carries it."""
    mod = _script_module("replay")
    army = {"log_launcher": 1, "wizard": 4}
    auto = mod.castle_troops("auto", 13, army)
    assert stats.castle_capacity(13) == 45
    assert sum(stats.troop(n, 1).housing for n in auto) <= 45 < sum(stats.troop(n, 1).housing for n in auto) + 9
    assert mod.castle_troops("wizard:3", 13, {"siege_barracks": 1}) == ["wizard"] * 3
    out = mod.main(["--agent", "funnel", "--layout", str(ROOT / "bases" / "th13_corner.json"), "--army", "full",
                    "--castle", "auto", "--bases", "1", "--no-open", "--out", str(tmp_path / "r.html")])
    (replay,) = _embedded(out.read_text(), "REPLAYS")
    assert replay["static"]["army"]["log_launcher"] == 1
    assert [n for n, _ in replay["static"]["castle_troops"]] == mod.castle_troops("auto", 13, replay["static"]["army"])
    castle = [m for m in replay["summons"] if m.get("castle")]
    assert sum(m["n"] for m in castle) in (0, len(replay["static"]["castle_troops"]))
    assert {m["by"] for m in castle} <= {"log_launcher"}
    launcher = next(d for d in replay["deploys"] if d["troop"] == "log_launcher")
    assert launcher.get("carries") is True


def test_replay_script_explains_what_is_wrong_instead_of_crashing(tmp_path, monkeypatch):
    mod = _script_module("replay")
    out = ["--no-open", "--out", str(tmp_path / "r.html"), "--bases", "1"]

    with pytest.raises(SystemExit, match="no such file"):
        mod.main(["--agent", str(tmp_path / "missing" / "final.zip"), *out])

    # A file that is not a model at all.
    junk = tmp_path / "junk" / "final.zip"
    junk.parent.mkdir()
    junk.write_text("not a zip")

    def refuse(path, deterministic=True):
        raise ValueError("bad zip file")
    monkeypatch.setattr(mod, "ModelAgent", refuse)
    with pytest.raises(SystemExit, match=r"could not load the model \(ValueError: bad zip file\)"):
        mod.main(["--agent", str(junk), *out])

    # A model trained on an older environment: its spaces do not match.
    old_env = SimpleNamespace(observation_space="12 layers", action_space=SimpleNamespace(n=1937))
    monkeypatch.setattr(mod, "ModelAgent", lambda path, deterministic=True: SimpleNamespace(model=old_env))
    with pytest.raises(SystemExit) as stop:
        mod.main(["--agent", str(junk), *out])
    message = str(stop.value)
    assert "does not fit the current environment" in message and "1937 actions" in message and "train" in message.lower()

    notjson = tmp_path / "base.json"
    notjson.write_text("{nope")
    with pytest.raises(SystemExit, match="not a layout file"):
        mod.main(["--layout", str(notjson), *out])
    headless = tmp_path / "no_hall.json"
    headless.write_text(json.dumps([{"name": "cannon", "x": 10, "y": 10, "level": 1}]))
    with pytest.raises(SystemExit, match="pass --th"):
        mod.main(["--layout", str(headless), *out])
    stacked = tmp_path / "stacked.json"
    stacked.write_text(json.dumps([{"name": "town_hall", "x": 20, "y": 20, "level": 1},
                                   {"name": "cannon", "x": 21, "y": 21, "level": 1}]))
    with pytest.raises(SystemExit, match="cannot build this base"):
        mod.main(["--agent", "random", "--layout", str(stacked), *out])
    assert not (tmp_path / "r.html").exists()


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_built_pages_are_valid_javascript(replay, th5_replay, th9_replay, th10_replay, th11_replay, th12_replay,
                                         th13_replay, th14_replay, th15_replay, tmp_path):
    pages = {
        "viewer": write_viewer([replay, th5_replay, th9_replay, th10_replay, th11_replay, th12_replay, th13_replay,
                                th14_replay, th15_replay, OLD_FORMAT_REPLAY],
                               tmp_path / "v.html"),
        "editor": web.build_editor(tmp_path / "e.html", OPTIONS_LAYOUT, "x.json"),
    }
    for name, page in pages.items():
        js = tmp_path / f"{name}.js"
        js.write_text(_page_scripts(page.read_text()))
        done = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
        assert done.returncode == 0, f"{name}: {done.stderr}"
        # A second top-level function of the same name silently replaces the first.
        names = re.findall(r"^function (\w+)\(", js.read_text(), re.M)
        assert not {n for n in names if names.count(n) > 1}, name
