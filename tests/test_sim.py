import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from clashrl import pathing
from clashrl.basegen import generate_base
from clashrl.env import ClashAttackEnv
from clashrl.world import World, Placement


def test_cannot_deploy_in_red_zone():
    w = World([Placement("cannon", 20, 20)], {"barbarian": 1})
    assert not w.can_deploy("barbarian", 19, 19)  # 1-tile border
    assert not w.can_deploy("barbarian", 21, 21)  # on the building
    assert w.can_deploy("barbarian", 18, 18)


def test_destroying_building_frees_red_zone():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    w._damage_building(w.buildings[0], 1e9)
    assert w.can_deploy("barbarian", 20, 20)


def test_stars():
    layout = [Placement("town_hall", 10, 10), Placement("builder_hut", 30, 30)]
    w = World(layout, {})
    w._damage_building(w.buildings[0], 1e9)
    assert w.stars == 2  # 50% + town hall
    w._damage_building(w.buildings[1], 1e9)
    assert w.stars == 3


def test_walls_do_not_count_toward_destruction():
    layout = [Placement("builder_hut", 10, 10), Placement("wall", 30, 30)]
    w = World(layout, {})
    w._damage_building(w.buildings[0], 1e9)
    assert w.destruction == 1.0


def test_troops_walk_through_a_gap_instead_of_breaking_walls():
    # Hut enclosed by walls with one gap: path cost through the gap must be finite
    # and lower than through a wall.
    layout = [Placement("builder_hut", 20, 20)]
    ring = [(x, y) for x in range(18, 24) for y in (18, 23)] + \
           [(x, y) for y in range(19, 23) for x in (18, 23)]
    ring.remove((18, 21))
    layout += [Placement("wall", x, y) for x, y in ring]
    w = World(layout, {})
    dist = pathing.compute_flow_field(w.terrain, w.buildings[0].tiles())
    assert dist[17, 21] < dist[24, 21]


def test_barbarian_destroys_undefended_hut():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    assert w.deploy("barbarian", 10, 10)
    w.run(120)
    assert w.destruction == 1.0 and w.done


def test_sim_is_deterministic():
    def run():
        layout = generate_base(3, np.random.default_rng(7))
        w = World(layout, {"barbarian": 10, "giant": 2}, seed=3)
        for _ in range(10):
            w.deploy("barbarian", 1, 22)
        for _ in range(2):
            w.deploy("giant", 1, 22)
        w.run(180)
        return w.result()
    assert run() == run()


@pytest.mark.parametrize("th", [1, 2, 3, 4])
def test_basegen_layouts_are_valid(th):
    for seed in range(10):
        World(generate_base(th, np.random.default_rng(seed)), {})


def test_env_passes_gymnasium_checks():
    check_env(ClashAttackEnv(), skip_render_check=True)


def test_layouts_are_json_serializable(tmp_path):
    from clashrl.basegen import load_layout, save_layout
    layout = generate_base(3, np.random.default_rng(0))
    save_layout(layout, tmp_path / "base.json")
    assert load_layout(tmp_path / "base.json") == layout


def test_base_pool_only_uses_pool_layouts():
    env = ClashAttackEnv(base_pool=3)
    seen = set()
    for i in range(30):
        env.reset(seed=i)
        seen.add(tuple((b.stats.name, b.x, b.y) for b in env.world.buildings))
    assert len(seen) == 3
