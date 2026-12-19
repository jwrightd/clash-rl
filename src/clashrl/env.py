"""Gymnasium environment: the RL agent's view of an attack.

Each episode is one attack on a freshly generated base.

Observation (dict):
  grid  float32 [C, 44, 44]   image-like map layers (see GRID_CHANNELS)
  vec   float32 [V]           units left per type (DEPLOY_TYPES), ability ready per
                              hero (HERO_TYPES), time left, destruction, stars

Action: Discrete(1 + n_deploy_types * G * G)
  0                 wait (sim advances `wait_seconds`)
  1 + k*G*G + cell  deploy one unit of type k (see DEPLOY_TYPES: every troop,
                    the heroes, then every spell) into deploy-grid cell `cell`
                    (sim advances one tick, roughly the speed of a human tap).
                    For a hero that is already on the field the first cell of
                    his type uses his ability instead (the second tap on his
                    button in the game); the other cells are masked.
The map is divided into a G x G deploy grid (default 22 -> 2x2 tile cells) to
keep the action space small. Invalid actions are masked out via
`action_masks()`, which sb3-contrib's MaskablePPO uses automatically. A troop
lands near the center of the deployable tile nearest the middle of its cell
(`env_tap_scatter` in data/mechanics.toml says how near).

In the game troops can also be dropped on a ring 3 tiles wide around the
44 x 44 map. `deploy_ring=True` adds it: the grid layers and the deploy grid
then cover the whole 50 x 50 level (grid [C, 50, 50], G = 25).

The unit and channel lists are built from the data files, so a troop, spell or
defense added there shows up here without code changes. Read the sizes from
`observation_space` / `action_space`; do not hardcode them.

The attacker sees what a player sees: traps are hidden and are not in the
observation.

Reward: change in destruction (0..1 over the episode) plus a bonus per star.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import stats
from .basegen import generate_base
from .world import MAP_SIZE, RING, TICK, Placement, World

TROOP_TYPES = stats.troop_names()        # ground and air troops
SPELL_TYPES = stats.spell_names()
DEPLOY_TYPES = TROOP_TYPES + SPELL_TYPES   # index k of a deploy action
HERO_TYPES = stats.hero_names()            # the troop types that are heroes
DEFENSE_TYPES = stats.defense_names()

GRID_CHANNELS = [
    "wall",
    "town_hall_hp",
    *[f"{name}_hp" for name in DEFENSE_TYPES],
    "resource_hp",      # what goblins go for (mines, collectors, storages, clan castle)
    "other_hp",
    "deployable",
    "threat_ground",    # summed DPS of the defenses that can hit a ground troop there
                        # (an inferno tower: its top rate, see _threat_maps)
    "threat_air",       # the same for an air troop
    *TROOP_TYPES,       # where the attacker's own troops are, one layer per type
    "defender",         # defending units that have come out (clan castle troops)
]
# DPS that maps to 1.0 in the threat layers.
THREAT_SCALE = {"threat_ground": 100.0, "threat_air": 200.0}

FULL_ARMIES = {
    # Fills the army camps (and the spell factory) of each TH level exactly.
    1: {"barbarian": 20},
    2: {"barbarian": 10, "archer": 10, "giant": 2},
    3: {"barbarian": 20, "archer": 20, "giant": 4, "wall_breaker": 5},
    # From town hall 4 the Barbarian King comes along (he takes no camp space).
    4: {"barbarian": 12, "archer": 20, "giant": 6, "wall_breaker": 4, "balloon": 2,
        "barbarian_king": 1},
    5: {"barbarian": 16, "archer": 25, "giant": 10, "wall_breaker": 5, "balloon": 2,
        "wizard": 6, "barbarian_king": 1, "lightning_spell": 2},
    6: {"barbarian": 15, "archer": 15, "giant": 12, "wall_breaker": 6, "balloon": 2,
        "wizard": 6, "healer": 1, "barbarian_king": 1, "lightning_spell": 2, "healing_spell": 1},
    7: {"barbarian": 20, "archer": 20, "giant": 10, "wall_breaker": 6, "wizard": 8, "healer": 1,
        "dragon": 1, "minion": 1, "hog_rider": 6, "barbarian_king": 1,
        "lightning_spell": 2, "healing_spell": 1, "rage_spell": 1},
    # Town hall 8: golem, P.E.K.K.A, valkyries, the Archer Queen, the dark spells.
    8: {"barbarian": 10, "archer": 15, "giant": 4, "wall_breaker": 6, "wizard": 8, "healer": 1,
        "hog_rider": 2, "pekka": 1, "valkyrie": 4, "golem": 1, "archer_queen": 1,
        "lightning_spell": 1, "healing_spell": 1, "rage_spell": 1, "poison_spell": 1, "earthquake_spell": 1},
    # Town hall 9: witches, a lava hound, a baby dragon, two heroes (two hero
    # slots), the jump, freeze, haste and skeleton spells.
    9: {"archer": 7, "wall_breaker": 4, "wizard": 8, "healer": 1, "pekka": 1, "valkyrie": 2, "golem": 1,
        "baby_dragon": 1, "witch": 4, "lava_hound": 1, "barbarian_king": 1, "archer_queen": 1,
        "rage_spell": 1, "jump_spell": 1, "freeze_spell": 1, "poison_spell": 1, "earthquake_spell": 1,
        "haste_spell": 1, "skeleton_spell": 1},
    10: {"archer": 10, "wall_breaker": 4, "wizard": 6, "healer": 1, "golem": 1, "baby_dragon": 1, "witch": 4,
         "miner": 6, "bowler": 10, "barbarian_king": 1, "archer_queen": 1,
         "rage_spell": 2, "freeze_spell": 1, "poison_spell": 1, "earthquake_spell": 1, "clone_spell": 1,
         "bat_spell": 1},
    # Town hall 11: electro dragons, ice golems, two kinds of super troop, the
    # Grand Warden (three hero slots), the invisibility spell.
    11: {"archer": 10, "wizard": 4, "healer": 1, "witch": 2, "bowler": 8, "electro_dragon": 3, "ice_golem": 2,
         "sneaky_goblin": 4, "super_wall_breaker": 2, "barbarian_king": 1, "archer_queen": 1, "grand_warden": 1,
         "rage_spell": 2, "freeze_spell": 1, "invisibility_spell": 1, "poison_spell": 1, "earthquake_spell": 1,
         "clone_spell": 1},
    # Town hall 12: 280 camp space, 11 spell space and one siege machine
    # (it carries the clan castle troops, if the env is given any).
    12: {"archer": 5, "wizard": 6, "healer": 2, "bowler": 8, "electro_dragon": 2, "ice_golem": 1, "yeti": 4,
         "headhunter": 2, "super_wall_breaker": 2, "wall_wrecker": 1, "barbarian_king": 1, "archer_queen": 1,
         "grand_warden": 1, "rage_spell": 2, "freeze_spell": 2, "poison_spell": 1, "earthquake_spell": 1,
         "invisibility_spell": 1, "overgrowth_spell": 1},
    # Town hall 13: 300 camp space, 11 spell space, four hero slots (the royal
    # champion takes the minion prince's), the log launcher, the dragon rider,
    # the apprentice warden and the recall spell.
    13: {"archer": 10, "wizard": 6, "healer": 2, "bowler": 8, "electro_dragon": 1, "dragon_rider": 1,
         "ice_golem": 1, "yeti": 4, "headhunter": 2, "super_wall_breaker": 2, "apprentice_warden": 1,
         "log_launcher": 1, "barbarian_king": 1, "archer_queen": 1, "grand_warden": 1, "royal_champion": 1,
         "rage_spell": 2, "freeze_spell": 2, "poison_spell": 1, "earthquake_spell": 1,
         "invisibility_spell": 1, "recall_spell": 1},
    # Town hall 14: 300 camp space, 11 spell space; the electro titan, the
    # druid, the flame flinger and the ice block spell. The heroes bring the
    # pets `stats.default_pets` gives them (MISC-11).
    14: {"archer": 6, "wizard": 4, "healer": 2, "bowler": 6, "electro_dragon": 1, "electro_titan": 1, "druid": 2,
         "yeti": 4, "headhunter": 2, "super_wall_breaker": 2, "apprentice_warden": 1, "flame_flinger": 1,
         "barbarian_king": 1, "archer_queen": 1, "grand_warden": 1, "royal_champion": 1,
         "rage_spell": 2, "freeze_spell": 2, "poison_spell": 1, "earthquake_spell": 1,
         "ice_block_spell": 1, "recall_spell": 1},
    # Town hall 15: 320 camp space, 11 spell space, four hero slots (the
    # Dragon Duke takes the royal champion's); the root rider, the furnace,
    # the battle drill and the revive and angry spells.
    15: {"archer": 4, "wizard": 4, "healer": 2, "bowler": 6, "electro_dragon": 1, "electro_titan": 1,
         "root_rider": 2, "druid": 2, "furnace": 1, "yeti": 2, "headhunter": 2, "super_wall_breaker": 2,
         "apprentice_warden": 1, "battle_drill": 1, "barbarian_king": 1, "archer_queen": 1, "grand_warden": 1,
         "dragon_duke": 1, "rage_spell": 2, "freeze_spell": 2, "poison_spell": 1, "earthquake_spell": 1,
         "revive_spell": 1, "angry_spell": 1},
    # Town hall 16: 320 camp space, 11 spell space, two siege machines; the
    # thrower, the ruin witch, the troop launcher and the totem spell.
    16: {"archer": 4, "wizard": 4, "healer": 2, "bowler": 6, "electro_titan": 1, "root_rider": 2, "druid": 2,
         "thrower": 3, "ruin_witch": 1, "furnace": 1, "headhunter": 2, "super_wall_breaker": 1,
         "apprentice_warden": 1, "battle_drill": 1, "troop_launcher": 1, "barbarian_king": 1, "archer_queen": 1,
         "grand_warden": 1, "dragon_duke": 1, "rage_spell": 2, "freeze_spell": 2, "totem_spell": 1,
         "poison_spell": 1, "earthquake_spell": 1, "revive_spell": 1},
    # Town hall 17: 340 camp space, 11 spell space, two siege machines; the
    # meteor golem (in the thrower's place), the sky wagon and the heroic
    # spell (in the revive spell's place).
    17: {"archer": 6, "wizard": 7, "healer": 3, "bowler": 6, "electro_titan": 1, "root_rider": 2, "druid": 2,
         "meteor_golem": 1, "ruin_witch": 1, "furnace": 1, "headhunter": 2, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "troop_launcher": 1, "barbarian_king": 1, "archer_queen": 1,
         "grand_warden": 1, "dragon_duke": 1, "rage_spell": 2, "freeze_spell": 2, "totem_spell": 1,
         "poison_spell": 1, "earthquake_spell": 1, "heroic_spell": 1},
    # Town hall 18: 352 camp space (three more wizards), 11 spell space, two
    # siege machines; no new troop or spell (the greedy raven comes with a
    # hero only if `stats.default_pets` gives it one).
    18: {"archer": 6, "wizard": 10, "healer": 3, "bowler": 6, "electro_titan": 1, "root_rider": 2, "druid": 2,
         "meteor_golem": 1, "ruin_witch": 1, "furnace": 1, "headhunter": 2, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "troop_launcher": 1, "barbarian_king": 1, "archer_queen": 1,
         "grand_warden": 1, "dragon_duke": 1, "rage_spell": 2, "freeze_spell": 2, "totem_spell": 1,
         "poison_spell": 1, "earthquake_spell": 1, "heroic_spell": 1},
    # Town hall 19: the same space as 18 (352 camp space, 11 spell space, two
    # siege machines); no new troop or spell, only higher levels.
    19: {"archer": 6, "wizard": 10, "healer": 3, "bowler": 6, "electro_titan": 1, "root_rider": 2, "druid": 2,
         "meteor_golem": 1, "ruin_witch": 1, "furnace": 1, "headhunter": 2, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "troop_launcher": 1, "barbarian_king": 1, "archer_queen": 1,
         "grand_warden": 1, "dragon_duke": 1, "rage_spell": 2, "freeze_spell": 2, "totem_spell": 1,
         "poison_spell": 1, "earthquake_spell": 1, "heroic_spell": 1},
}
# Deliberately under-strength so that *how* you attack matters: with a full
# army even random deployment does well. Only TH3 is tuned so far.
CHALLENGE_ARMIES = {
    1: {"barbarian": 10},
    2: {"barbarian": 6, "archer": 6, "giant": 1},
    3: {"barbarian": 8, "archer": 8, "giant": 1, "wall_breaker": 2},
    4: {"barbarian": 10, "archer": 12, "giant": 2, "wall_breaker": 2, "balloon": 1},
    5: {"barbarian": 10, "archer": 12, "giant": 4, "wall_breaker": 2, "balloon": 1,
        "wizard": 2, "lightning_spell": 1},
    6: {"barbarian": 10, "archer": 15, "giant": 6, "wall_breaker": 3, "balloon": 1,
        "wizard": 3, "healer": 1, "lightning_spell": 1, "healing_spell": 1},
    7: {"barbarian": 12, "archer": 14, "giant": 6, "wall_breaker": 4, "wizard": 4, "healer": 1,
        "dragon": 1, "hog_rider": 4, "lightning_spell": 1, "healing_spell": 1, "rage_spell": 1},
    8: {"barbarian": 10, "archer": 12, "giant": 4, "wall_breaker": 4, "wizard": 4, "healer": 1,
        "valkyrie": 2, "golem": 1, "healing_spell": 1, "rage_spell": 1, "poison_spell": 1},
    9: {"archer": 10, "wall_breaker": 4, "wizard": 6, "healer": 1, "valkyrie": 2, "golem": 1, "witch": 2,
        "rage_spell": 1, "jump_spell": 1, "freeze_spell": 1},
    10: {"archer": 10, "wall_breaker": 4, "wizard": 6, "healer": 1, "golem": 1, "witch": 2, "bowler": 6,
         "miner": 4, "rage_spell": 1, "freeze_spell": 1, "clone_spell": 1},
    11: {"archer": 10, "wizard": 6, "healer": 1, "witch": 2, "bowler": 6, "electro_dragon": 2, "ice_golem": 1,
         "super_wall_breaker": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1},
    12: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 2, "ice_golem": 1, "yeti": 3,
         "headhunter": 1, "super_wall_breaker": 1, "wall_wrecker": 1, "rage_spell": 1, "freeze_spell": 1,
         "invisibility_spell": 1, "overgrowth_spell": 1},
    13: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 2, "dragon_rider": 1,
         "ice_golem": 1, "yeti": 3, "headhunter": 1, "super_wall_breaker": 1, "apprentice_warden": 1,
         "siege_barracks": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1,
         "overgrowth_spell": 1, "recall_spell": 1},
    14: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "electro_titan": 1, "druid": 1,
         "ice_golem": 1, "yeti": 3, "headhunter": 1, "super_wall_breaker": 1, "apprentice_warden": 1,
         "flame_flinger": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1,
         "ice_block_spell": 1, "overgrowth_spell": 1, "recall_spell": 1},
    15: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "root_rider": 1, "furnace": 1,
         "druid": 1, "ice_golem": 1, "yeti": 2, "headhunter": 1, "super_wall_breaker": 1, "apprentice_warden": 1,
         "battle_drill": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1, "overgrowth_spell": 1,
         "revive_spell": 1, "angry_spell": 1},
    16: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "thrower": 2, "ruin_witch": 1,
         "druid": 1, "ice_golem": 1, "yeti": 2, "headhunter": 1, "super_wall_breaker": 1, "apprentice_warden": 1,
         "troop_launcher": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1, "totem_spell": 1,
         "overgrowth_spell": 1, "revive_spell": 1},
    17: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "meteor_golem": 1,
         "ruin_witch": 1, "druid": 1, "ice_golem": 1, "yeti": 2, "headhunter": 1, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1,
         "totem_spell": 1, "heroic_spell": 1, "revive_spell": 1},
    18: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "meteor_golem": 1,
         "ruin_witch": 1, "druid": 1, "ice_golem": 1, "yeti": 2, "headhunter": 1, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1,
         "totem_spell": 1, "heroic_spell": 1, "revive_spell": 1},
    19: {"archer": 10, "wizard": 4, "healer": 1, "bowler": 6, "electro_dragon": 1, "meteor_golem": 1,
         "ruin_witch": 1, "druid": 1, "ice_golem": 1, "yeti": 2, "headhunter": 1, "super_wall_breaker": 1,
         "apprentice_warden": 1, "sky_wagon": 1, "rage_spell": 1, "freeze_spell": 1, "invisibility_spell": 1,
         "totem_spell": 1, "heroic_spell": 1, "revive_spell": 1},
}


class ClashAttackEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        th_level: int = 3,
        army: dict[str, int] | None = None,
        troop_level: int | None = None,
        deploy_grid: int = 22,
        wait_seconds: float = 1.0,
        star_bonus: float = 0.25,
        fixed_layout: list[Placement] | None = None,
        base_pool: int | None = None,
        render_mode: str | None = None,
        deploy_ring: bool = False,
        castle_troops: list | None = None,
        hero_modes: dict[str, str] | None = None,
        pets: dict[str, str] | None = None,
    ):
        """`castle_troops`: the attacker's clan castle troops (see World); a
        siege machine of the army carries them, else the "clan_castle"
        action is not offered and they stay home (none by default).
        `hero_modes`: a hero's mode for every episode, passed to World
        ({"grand_warden": "air"}: he flies); heroes not in the army are left
        out, and the rest keep their usual mode. `pets`: which pet each hero
        brings (see World; left out: `stats.default_pets`, none below town
        hall 14), at the best level the town hall's pet house allows."""
        super().__init__()
        assert MAP_SIZE % deploy_grid == 0
        self.th_level = th_level
        self.army = {k: v for k, v in (army or CHALLENGE_ARMIES[th_level]).items() if v > 0}
        # Troop and spell levels: the best this town hall's laboratory allows,
        # or `troop_level` for everything (clipped to the levels in the data).
        self.troop_levels = {}
        for name in DEPLOY_TYPES:
            kind = "spell" if stats.is_spell(name) else "troop"
            if troop_level is None:
                self.troop_levels[name] = max(1, stats.max_level_at_th(kind, name, th_level))
            else:
                self.troop_levels[name] = max(1, min(troop_level, stats.max_level(kind, name)))
        # A hero's pieces of equipment: the best the blacksmith allows (none
        # below town hall 8, so level 1 there).
        for name in HERO_TYPES:
            for piece in stats.equipment_names(name):
                self.troop_levels[piece] = stats.equipment_level_at_th(piece, th_level)
        # `deploy_grid` counts cells across the 44-tile map; with the ring the
        # same cells go on over it. `size` is the side of the grid layers,
        # `ring` how many tiles they start before tile 0.
        self.cell = MAP_SIZE // deploy_grid
        self.ring = RING if deploy_ring else 0
        self.size = MAP_SIZE + 2 * self.ring
        assert self.size % self.cell == 0
        self.G = self.size // self.cell
        self.wait_ticks = int(round(wait_seconds / TICK))
        self.tap_scatter = stats.mechanics().env_tap_scatter
        self.star_bonus = star_bonus
        self.fixed_layout = fixed_layout
        self.castle_troops = list(castle_troops or [])
        self.hero_modes = {k: v for k, v in (hero_modes or {}).items() if self.army.get(k)}
        self.pets = None if pets is None else {k: v for k, v in pets.items() if self.army.get(k)}
        for name, mode in self.hero_modes.items():
            if mode not in stats.hero_modes(name):
                raise ValueError(f"{name} has no mode {mode!r} (modes: {stats.hero_modes(name)})")
        # Train on a finite set of bases: layouts from seeds 0..base_pool-1.
        # (Evaluation uses seeds 10000+, so these never overlap.)
        self.base_pool = base_pool
        self._pool_cache: dict[int, list[Placement]] = {}
        self.render_mode = render_mode
        self._renderer = None
        # Optional fn(world) called after every sim tick (used by the viewer).
        self.on_tick = None

        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, (len(GRID_CHANNELS), self.size, self.size), np.float32),
            "vec": spaces.Box(0.0, 1.0, (len(DEPLOY_TYPES) + len(HERO_TYPES) + 3,), np.float32),
        })
        self.action_space = spaces.Discrete(1 + len(DEPLOY_TYPES) * self.G * self.G)
        self.world: World | None = None

    # ------------------------------------------------------------ gym API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.fixed_layout is not None:
            layout = self.fixed_layout
        elif self.base_pool:
            s = int(self.np_random.integers(self.base_pool))
            if s not in self._pool_cache:
                self._pool_cache[s] = generate_base(self.th_level, np.random.default_rng(s))
            layout = self._pool_cache[s]
        else:
            layout = generate_base(self.th_level, self.np_random)
        self.world = w = World(layout, self.army, self.troop_levels, seed=self._world_seed(),
                               attacker_th=self.th_level, castle_troops=self.castle_troops,
                               hero_modes=self.hero_modes or None, pets=self.pets)
        # The building layers of the observation are drawn once and then kept
        # up to date from the world's list of buildings that lost hit points.
        w.damaged = []
        self._base = None
        self._threat = None
        self._zone_key = None
        self._prev_destruction = 0.0
        self._prev_stars = 0
        return self._obs(), self._info()

    def _world_seed(self) -> int:
        """Seed for the next episode's simulator. Subclasses may pin it."""
        return int(self.np_random.integers(1 << 31))

    def step(self, action: int):
        w = self.world
        action = int(action)
        if action == 0:
            self._advance(self.wait_ticks)
        else:
            k, cell = divmod(action - 1, self.G * self.G)
            name = DEPLOY_TYPES[k]
            if w.army_left.get(name, 0) <= 0 and w.use_ability(name):
                tile = None          # a hero already on the field: that was his ability
                self._advance(1)
                name = None
            else:
                tile = self._cell_tile(cell, name)
            if tile is not None and name not in SPELL_TYPES and self.tap_scatter > 0.0:
                # Tap near the center of the tile (see mechanics.toml).
                dx, dy = self.np_random.uniform(-self.tap_scatter, self.tap_scatter, size=2)
                tile = (tile[0] + 0.5 + float(dx), tile[1] + 0.5 + float(dy))
            if name is None:
                pass
            elif tile is None or not w.deploy(name, *tile):
                # Masking should prevent this; treat as a wait if it happens.
                self._advance(self.wait_ticks)
            else:
                self._advance(1)

        # Nothing left to decide once the army is fully deployed (and no hero
        # has an ability to use): play it out.
        if w.troops_remaining_to_deploy == 0 and not w.abilities_ready():
            self._advance(None)

        reward = (w.destruction - self._prev_destruction) + self.star_bonus * (w.stars - self._prev_stars)
        self._prev_destruction, self._prev_stars = w.destruction, w.stars

        terminated = w.done
        if self.render_mode == "human" and self.on_tick is None:
            self.render()
        return self._obs(), float(reward), terminated, False, self._info()

    def action_masks(self) -> np.ndarray:
        w = self.world
        cells = self._cell_mask()
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True
        for k, name in enumerate(DEPLOY_TYPES):
            if w.army_left.get(name, 0) > 0:
                start = 1 + k * self.G * self.G
                # Troops need a deployable tile in the cell; spells go anywhere.
                mask[start:start + self.G * self.G] = True if name in SPELL_TYPES else cells
        for name in w.abilities_ready():
            mask[1 + DEPLOY_TYPES.index(name) * self.G * self.G] = True
        return mask

    def render(self):
        from .render import Renderer
        if self._renderer is None:
            self._renderer = Renderer(headless=self.render_mode != "human",
                                      fps=self.metadata["render_fps"])
        self._renderer.draw(self.world)
        if self.render_mode == "human":
            self._renderer.show()
            return None
        import pygame
        return np.transpose(pygame.surfarray.array3d(self._renderer.screen), (1, 0, 2))

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------ helpers

    def _advance(self, ticks: int | None) -> None:
        """Run the sim for `ticks` ticks, or until the attack ends if None."""
        w = self.world
        n = 0
        while not w.done and (ticks is None or n < ticks):
            w.step()
            n += 1
            if self.on_tick is not None:
                self.on_tick(w)

    def _zone(self) -> tuple[np.ndarray, np.ndarray]:
        """(tile mask, cell mask) of where a troop can be dropped. Cached: the
        red zone only changes when a building or wall is destroyed."""
        w = self.world
        key = (w.destroyed_scored, w.walls_destroyed)
        if self._zone_key != key:
            tiles = w.deploy_mask(ring=True) if self.ring else w.deploy_mask()
            c = self.cell
            cells = tiles.reshape(self.G, c, self.G, c).any(axis=(1, 3)).reshape(-1)
            self._zone_key, self._zone_masks = key, (tiles, cells)
        return self._zone_masks

    def _cell_mask(self) -> np.ndarray:
        """Bool [G*G]: cells containing at least one deployable tile."""
        return self._zone()[1]

    def _tile_mask(self) -> np.ndarray:
        """Bool [size, size]: tiles a troop can be dropped on."""
        return self._zone()[0]

    def _cell_tile(self, cell: int, name: str | None = None) -> tuple[int, int] | None:
        """A deployable tile inside a deploy cell (closest to the cell center).
        For a spell (pass its name) it is simply the cell's middle tile."""
        gx, gy = divmod(cell, self.G)
        c = self.cell
        r = self.ring
        if name in SPELL_TYPES:
            return gx * c + (c - 1) // 2 - r, gy * c + (c - 1) // 2 - r
        mask = self._tile_mask()
        best, best_d = None, np.inf
        for i in range(c):
            for j in range(c):
                x, y = gx * c + i, gy * c + j
                if mask[x, y]:
                    d = (i - (c - 1) / 2) ** 2 + (j - (c - 1) / 2) ** 2
                    if d < best_d:
                        best, best_d = (x - r, y - r), d
        return best

    def _threat_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """(ground, air) threat layers. Cached: they only change when a defense dies."""
        w = self.world
        alive = (w.defenses_alive, w.reveals, w.overgrowths, w.cloakings)
        if self._threat is not None and self._threat[0] == alive:
            return self._threat[1]
        xs = np.arange(self.size) + 0.5 - self.ring
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        ground = np.zeros((self.size, self.size), np.float32)
        air = np.zeros((self.size, self.size), np.float32)
        for b in w.buildings:
            if b.alive and (b.stats.is_defense or b.awake) and not b.hidden:
                cx, cy = b.center
                d = np.hypot(gx - cx, gy - cy)
                st = b.stats
                # An inferno counts with its top rate: single mode's heat
                # (on a tank that stays), multi mode's beams together.
                dps = max(st.dps, st.dps3, st.dps * st.max_targets)
                cover = ((d >= st.min_range) & (d <= st.range)) * dps
                if b.stats.hits_ground:
                    ground += cover
                if b.stats.hits_air:
                    air += cover
        ground = np.clip(ground / THREAT_SCALE["threat_ground"], 0.0, 1.0)
        air = np.clip(air / THREAT_SCALE["threat_air"], 0.0, 1.0)
        self._threat = (alive, (ground, air))
        return ground, air

    def _obs(self) -> dict:
        w = self.world
        r, last = self.ring, self.size - 1
        ch = _CHANNEL_INDEX
        base = self._base
        if base is None:
            # First observation of the episode: draw every building.
            base = self._base = np.zeros((len(GRID_CHANNELS), self.size, self.size), np.float32)
            for b in w.buildings:
                if b.alive and not b.hidden:        # a hidden tesla is drawn when it shows itself
                    base[_building_channel(b.stats), b.x + r:b.x1 + r, b.y + r:b.y1 + r] = b.hp / b.stats.hp
            self._base_key = None
            del w.damaged[:]
        elif w.damaged:
            # Only buildings that were hit since the last observation change.
            for b in w.damaged:
                base[_building_channel(b.stats), b.x + r:b.x1 + r, b.y + r:b.y1 + r] = b.hp / b.stats.hp
            del w.damaged[:]
        # Traps are deliberately absent: the attacker cannot see them.
        key = (w.destroyed_scored, w.walls_destroyed, w.reveals, w.overgrowths, w.defenses_alive, w.cloakings)
        if self._base_key != key:
            self._base_key = key
            base[ch["deployable"]] = self._tile_mask()
            base[ch["threat_ground"]], base[ch["threat_air"]] = self._threat_maps()
        grid = base.copy()
        if w.troops_alive:
            # 0.2 per troop on a tile, at most 1 (see _TROOP_SHADE).
            count: dict[tuple[int, int, int], int] = {}
            for t in w.live_troops():
                x = min(max(int(t.x + r), 0), last)
                y = min(max(int(t.y + r), 0), last)
                c = _UNIT_CHANNEL.get(t.stats.name)
                if c is None:
                    c = _UNIT_CHANNEL[t.owner.stats.name]    # a pet: drawn with its hero (MISC-11)
                k = (c, x, y)
                count[k] = count.get(k, 0) + 1
            shade = _TROOP_SHADE
            for k, n in count.items():
                grid[k] = shade[n] if n < len(shade) else 1.0
        if w.defenders:
            layer = grid[ch["defender"]]
            for d in w.defenders:
                if d.hp > 0:
                    x = min(max(int(d.x + r), 0), last)
                    y = min(max(int(d.y + r), 0), last)
                    layer[x, y] = min(layer[x, y] + 0.2, 1.0)

        vec = np.zeros(len(DEPLOY_TYPES) + len(HERO_TYPES) + 3, np.float32)
        left, total = w.army_left, w.army_total
        for k, name in enumerate(DEPLOY_TYPES):
            n = total.get(name, 0)
            if n:
                vec[k] = left.get(name, 0) / n
        for k, name in enumerate(HERO_TYPES):
            if w.ability_ready(name):
                vec[len(DEPLOY_TYPES) + k] = 1.0
        vec[-3] = 1.0 - w.time / 180.0
        vec[-2] = w.destruction
        vec[-1] = w.stars / 3.0
        return {"grid": grid, "vec": vec}

    def _info(self) -> dict:
        w = self.world
        return {"destruction": w.destruction, "stars": w.stars, "time": w.time,
                "th_destroyed": w.town_hall_destroyed}


_CHANNEL_INDEX = {name: i for i, name in enumerate(GRID_CHANNELS)}
# The layer a unit is drawn on: its own; a summoned unit shares the layer of
# what it came out of (golemites the golem's, a witch's skeletons hers, lava
# pups the hound's, henchmen the minion prince's), or the one its entry names
# (`layer`: a skeleton spell's skeletons are drawn with the witch's).
_UNIT_CHANNEL = {**{n: _CHANNEL_INDEX[s] for n in stats.summoned_names()
                    if (s := stats.summoner(n)) in _CHANNEL_INDEX},
                 **{n: _CHANNEL_INDEX[n] for n in TROOP_TYPES}}


def _troop_shade() -> list[float]:
    """Value of a troop layer tile holding n troops: 0.2 added n times in the
    layer's float32 arithmetic, capped at 1."""
    cell = np.zeros(1, np.float32)
    out = [0.0]
    while out[-1] < 1.0:
        cell[0] += 0.2
        out.append(float(np.clip(cell, 0.0, 1.0)[0]))
    return [np.float32(v) for v in out]


_TROOP_SHADE = _troop_shade()


def _building_channel(st: stats.BuildingStats) -> int:
    """Which grid layer a building's hit points are drawn in."""
    if st.is_wall:
        return _CHANNEL_INDEX["wall"]
    if st.category == "town_hall":
        return _CHANNEL_INDEX["town_hall_hp"]
    if st.is_defense:
        return _CHANNEL_INDEX[f"{st.name}_hp"]
    if st.resource_target:
        return _CHANNEL_INDEX["resource_hp"]
    return _CHANNEL_INDEX["other_hp"]
