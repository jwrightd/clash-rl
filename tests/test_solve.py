import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from clashrl import env as env_mod
from clashrl import solve as S
from clashrl.basegen import generate_base
from clashrl.baselines import RandomAgent
from clashrl.world import TICK


def base(th: int, seed: int = 7):
    return generate_base(th, np.random.default_rng(seed))


def strong_army(n: int = 20) -> dict[str, int]:
    """Plenty of the first two troop types the env knows."""
    return {name: n for name in env_mod.TROOP_TYPES[:2]}


def defaults(layout) -> tuple[dict, dict]:
    """The env's default army and unit levels for a layout's town hall."""
    th = S.th_level_of(layout)
    army = S.default_army(th)
    return army, S.default_levels(th, army)


def spells_in(army: dict) -> list[str]:
    return [name for name in army if name in getattr(env_mod, "SPELL_TYPES", [])]


def random_plan(layout, seed: int = 0, sim_seed: int = 0) -> dict:
    """An arbitrary plan for the env's default army (not a good one)."""
    army, levels = defaults(layout)
    tiles = S._Tiles(S.new_world(layout, army, levels, sim_seed), army)
    groups = S._random_groups(army, tiles, np.random.default_rng(seed))
    plan = S.make_plan(army, levels, sim_seed, S._events_to_deploys(S._decode(groups, tiles)))
    plan["result"] = S.result_dict(S.replay_plan(layout, plan))
    return plan


def play(env, agent, seed: int) -> dict:
    env.reset(seed=seed)
    done = False
    while not done:
        _, _, done, _, info = env.step(agent.act(env))
    return info


def test_replay_plan_is_deterministic():
    layout = base(3)
    plan = random_plan(layout)
    assert sum(plan["army"].values()) == len(plan["deploys"])
    a = S.replay_plan(layout, plan)
    b = S.replay_plan(layout, plan)
    assert a == b
    assert S.result_dict(a) == plan["result"]
    spells = sum(d["troop"] in spells_in(plan["army"]) for d in plan["deploys"])
    assert a.troops_deployed == len(plan["deploys"]) - spells


@pytest.mark.parametrize("th", [3, 5])
def test_env_episode_replays_exactly(th):
    layout = base(th)
    army, levels = defaults(layout)
    for seed, pinned in [(0, None), (1, None), (2, 5)]:
        env = S._make_env(layout, army, levels, sim_seed=pinned)
        info = play(env, RandomAgent(seed), seed)
        plan = info["plan"]
        if pinned is not None:
            assert plan["sim_seed"] == pinned
        assert plan["deploys"], "a random agent deploys something"
        assert plan["result"]["stars"] == info["stars"]
        assert plan["result"]["destruction"] == info["destruction"]
        # World alone, driven by the recorded deploys, ends in the same place.
        r = S.replay_plan(layout, plan)
        assert S.result_dict(r) == plan["result"]
        assert r.time_used == info["time"]
        assert r.troops_deployed == len(env.world.troops)
        # Every unit that left the attacker's hand is in the plan, spells too.
        used = sum(army.values()) - env.world.troops_remaining_to_deploy
        assert len(plan["deploys"]) == used


def test_recorded_deploys_are_points_on_the_map_and_tick_times():
    layout = base(2)
    env = S._make_env(layout, *defaults(layout))
    plan = play(env, RandomAgent(3), 3)["plan"]
    times = [d["t"] for d in plan["deploys"]]
    assert times == sorted(times)
    for d in plan["deploys"]:
        # The env taps an exact point near the tile's center; the plan keeps it.
        assert isinstance(d["x"], (int, float)) and isinstance(d["y"], (int, float))
        assert -3 <= d["x"] <= 47 and -3 <= d["y"] <= 47
        assert d["troop"] in plan["army"]
        assert abs(d["t"] / TICK - round(d["t"] / TICK)) < 1e-6


def test_plan_json_round_trip(tmp_path):
    layout = base(3)
    plan = random_plan(layout, seed=1, sim_seed=3)
    path = tmp_path / "plan.json"
    S.save_plan(plan, path)
    loaded = S.load_plan(path)
    assert loaded == plan
    assert set(loaded) >= {"army", "troop_level", "sim_seed", "deploys", "result"}
    assert set(loaded["deploys"][0]) == {"t", "troop", "x", "y"}
    assert set(loaded["result"]) == {"destruction", "stars", "time_used"}
    assert S.result_dict(S.replay_plan(layout, loaded)) == plan["result"]


@pytest.mark.parametrize("th", [3, 5])
def test_plan_agent_reproduces_the_plan_in_the_env(th):
    layout = base(th)
    plan = random_plan(layout, seed=2, sim_seed=11)
    replay = S.record_plan(layout, plan, "test")
    assert replay["result"]["stars"] == plan["result"]["stars"]
    assert replay["result"]["destruction"] == plan["result"]["destruction"]
    assert replay["result"]["time"] == plan["result"]["time_used"]
    # The recorder lists spell casts too, flagged with "spell"; compare each kind.
    troops = [d for d in plan["deploys"] if d["troop"] not in spells_in(plan["army"])]
    shown_troops = [d for d in replay["deploys"] if not d.get("spell")]
    assert len(replay["deploys"]) == len(plan["deploys"])
    assert len(shown_troops) == len(troops)
    for shown, d in zip(shown_troops, troops):
        assert shown["troop"] == d["troop"]
        assert (int(shown["x"]), int(shown["y"])) == (d["x"], d["y"])
        assert shown["t"] == pytest.approx(d["t"])


def test_replay_plan_rejects_an_illegal_deploy():
    layout = base(1)
    bld = layout[0]
    plan = S.make_plan(strong_army(1), 1, 0,
                       [{"t": 0.0, "troop": env_mod.TROOP_TYPES[0], "x": bld.x, "y": bld.y}])
    with pytest.raises(ValueError):
        S.replay_plan(layout, plan)
    assert S.replay_plan(layout, plan, strict=False).troops_deployed == 0


def test_groups_from_events_round_trip():
    layout = base(3)
    plan = random_plan(layout, seed=4)
    events = tuple(S._plan_events(plan))
    tiles = S._Tiles(S.new_world(layout, plan["army"], plan["troop_level"], 0), plan["army"])
    assert S._decode(S._groups_from_events(events), tiles) == events


def test_groups_from_events_keep_any_deployable_tile():
    layout = base(3)
    army, levels = defaults(layout)
    w = S.new_world(layout, army, levels, 0)
    first = next(iter(army))
    assert w.can_deploy(first, 0, 0) and w.can_deploy(first, 43, 0)
    events = ((0, first, 0, 0), (7, first, 43, 0))
    assert S._decode(S._groups_from_events(events), S._Tiles(w, army)) == events


def test_one_level_for_the_whole_army_is_clipped_per_unit():
    layout = base(3)
    plan = random_plan(layout)
    as_number = dict(plan, troop_level=99)
    as_dict = dict(plan, troop_level=S.unit_levels(plan["army"], 99))
    assert all(v >= 1 for v in as_dict["troop_level"].values())
    assert S.replay_plan(layout, as_number) == S.replay_plan(layout, as_dict)


def test_spells_are_planned_like_any_other_deploy():
    spell_ths = [th for th, army in env_mod.FULL_ARMIES.items() if spells_in(army)]
    if not spell_ths:
        pytest.skip("no army with a spell")
    layout = base(spell_ths[0])
    army, levels = defaults(layout)
    spells = spells_in(army)
    if not spells:
        army = dict(env_mod.FULL_ARMIES[spell_ths[0]])
        levels = S.default_levels(spell_ths[0], army)
        spells = spells_in(army)
    r = S.search(layout, army, levels, max_evals=3, workers=1, seed=0)
    cast = [e for e in r.events if e[1] in spells]
    assert len(cast) == sum(army[name] for name in spells)
    assert len(r.events) == sum(army.values())
    # A spell may land on a building, where no troop can be dropped.
    w = S.new_world(layout, army, levels, 0)
    assert all(w.can_deploy(name, x, y) for _, name, x, y in r.events)
    plan = S.make_plan(army, levels, 0, S._events_to_deploys(r.events))
    res = S.replay_plan(layout, plan)   # strict: every deploy was accepted
    assert (res.stars, res.destruction) == (r.outcome.stars, r.outcome.destruction)


def test_robustness_is_the_same_in_a_process_pool():
    layout = base(3)
    plan = random_plan(layout, seed=5)
    one = S.robustness(layout, plan, 4, workers=1)
    two = S.robustness(layout, plan, 4, workers=2)
    assert one == two
    assert one["seeds"] == 4 and 0.0 <= one["three_star_rate"] <= 1.0


def test_search_improves_over_a_random_plan():
    layout = base(3)
    army, levels = defaults(layout)
    # Same solver seed: the single evaluation is the first random plan the
    # longer search tries, so this compares "one random plan" with "search".
    first = S.search(layout, army, levels, max_evals=1, workers=1, seed=3)
    longer = S.search(layout, army, levels, max_evals=60, workers=1, seed=3)
    assert first.evaluations == 1
    assert longer.evaluations <= 60
    assert longer.outcome.score >= first.outcome.score
    if not first.solved:
        assert longer.outcome.score > first.outcome.score
    # What the search reports is what replaying its plan gives.
    plan = S.make_plan(army, levels, 0, S._events_to_deploys(longer.events))
    r = S.replay_plan(layout, plan)
    assert (r.stars, r.destruction, r.time_used) == (
        longer.outcome.stars, longer.outcome.destruction, longer.outcome.time_used)


def test_easy_base_is_solved_quickly():
    layout = base(1, seed=1)
    plan = S.solve(layout, strong_army(), method="search", budget_s=15, workers=1,
                   refine_s=0, check_seeds=4)
    assert plan["result"]["stars"] == 3
    assert plan["solver"]["solved"]
    assert plan["solver"]["found_by"] == "search"
    assert plan["solver"]["seconds_to_3_star"] < 15
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    assert 0.0 <= plan["solver"]["robustness"]["three_star_rate"] <= 1.0
    json.dumps(plan)  # plain data all the way down


def test_refine_keeps_three_stars_on_the_plan_seed():
    layout = base(1, seed=1)
    plan = S.solve(layout, strong_army(), method="search", budget_s=15, workers=1,
                   refine_s=1.0, refine_seeds=2, check_seeds=0)
    assert plan["result"]["stars"] == 3
    assert plan["solver"]["refine"]["sim_seeds"] == [0, 1]


def test_solve_uses_the_env_default_army():
    layout = base(1, seed=1)
    plan = S.solve(layout, method="search", budget_s=1.0, workers=1, refine_s=0, check_seeds=0)
    assert plan["army"] == S.default_army(1)
    assert plan["troop_level"] == S.default_levels(1, plan["army"])
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]


def test_solve_rejects_bad_input():
    layout = base(1)
    with pytest.raises(ValueError):
        S.solve(layout, {"no_such_troop": 3}, method="search", budget_s=1)
    with pytest.raises(ValueError):
        S.solve(layout, {}, method="search", budget_s=1)
    with pytest.raises(ValueError):
        S.solve(layout, method="magic", budget_s=1)


def test_ppo_episodes_become_plans():
    layout = base(1, seed=1)
    r = S.ppo_search(layout, strong_army(), 1, budget_s=20, max_steps=200, n_envs=1,
                     device="cpu")
    assert r.episodes >= 1
    assert r.replay_mismatches == 0
    assert r.plan is not None and r.plan["deploys"]
    assert S.result_dict(S.replay_plan(layout, r.plan)) == r.plan["result"]


def test_cli_writes_plan_layout_and_replay(tmp_path, capsys):
    script = Path(__file__).parent.parent / "scripts" / "solve.py"
    spec = importlib.util.spec_from_file_location("solve_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    army = ",".join(f"{name}={n}" for name, n in strong_army().items())
    out = tmp_path / "out"
    cli.main(["--base-seed", "1", "--th", "1", "--army", army, "--method", "search",
              "--budget-minutes", "0.2", "--refine-seconds", "0", "--check-seeds", "2",
              "--workers", "1", "--no-open", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "3 stars" in printed and "deploys:" in printed
    plan = S.load_plan(out / "plan.json")
    from clashrl.basegen import load_layout
    layout = load_layout(out / "layout.json")
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    assert (out / "replay.html").stat().st_size > 1000
