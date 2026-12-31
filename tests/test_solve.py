import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from clashrl import env as env_mod
from clashrl import solve as S
from clashrl import stats
from clashrl.basegen import generate_base
from clashrl.baselines import RandomAgent
from clashrl.world import MAP_SIZE, TICK, World

SCRIPTS = Path(__file__).parent.parent / "scripts"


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


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_cli", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        # The plan names the exact point; the recorder sees the troop one tick later.
        assert abs(shown["x"] - d["x"]) < 0.5 and abs(shown["y"] - d["y"]) < 0.5
        assert shown["t"] == pytest.approx(d["t"])


def test_replay_plan_rejects_an_illegal_deploy():
    layout = base(1)
    bld = layout[0]
    plan = S.make_plan(strong_army(1), 1, 0,
                       [{"t": 0.0, "troop": env_mod.TROOP_TYPES[0], "x": bld.x, "y": bld.y}])
    with pytest.raises(ValueError):
        S.replay_plan(layout, plan)
    # Not strict: the troop goes to the nearest point where it is allowed.
    assert S.replay_plan(layout, plan, strict=False).troops_deployed == 1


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
    # Tried in new scenarios all the time, each once, and in its own.
    seeds = plan["solver"]["refine"]["sim_seeds"]
    assert len(seeds) == len(set(seeds)) > 2 and 0 in seeds


def test_solve_defaults_to_the_full_army():
    layout = base(2, seed=1)
    plan = S.solve(layout, method="search", max_evals=3, workers=1, refine_s=0, check_seeds=0)
    assert plan["army"] == env_mod.FULL_ARMIES[2] == S.full_army(2)
    assert plan["army"] != S.default_army(2)   # the env's own default is the small army
    assert stats.army_problems(plan["army"], 2) == []
    assert plan["troop_level"] == S.default_levels(2, plan["army"])
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    # An explicit army is still taken as given.
    small = S.solve(layout, S.default_army(2), method="search", max_evals=3, workers=1,
                    refine_s=0, check_seeds=0)
    assert small["army"] == S.default_army(2)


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
    cli = load_script("solve")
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


def test_cli_army_names():
    cli = load_script("solve")
    assert cli.parse_army("full", 3) == env_mod.FULL_ARMIES[3]
    # No army named: the solver chooses one.
    assert cli.parse_army(None, 3) is None and cli.parse_army("auto", 3) is None
    assert cli.parse_army("challenge", 3) == S.default_army(3)
    first = env_mod.TROOP_TYPES[0]
    assert cli.parse_army(f"{first}=4", 3) == {first: 4}


# ------------------------------------------------------------ hidden traps


@pytest.mark.parametrize("th", [3, 4, 5])
def test_sampled_traps_are_legal_and_within_the_caps(th):
    layout = base(th)
    buildings = S.strip_traps(layout)
    caps = S.trap_caps(th)
    assert caps, "these town halls own traps"
    for seed in range(4):
        sampled = S.sample_traps(layout, seed)
        traps = sampled[len(buildings):]
        # The buildings are untouched and the layout's own traps are gone.
        assert sampled[:len(buildings)] == buildings
        assert all(stats.building(p.name, p.level).is_trap for p in traps)
        counts = {}
        for p in traps:
            counts[p.name] = counts.get(p.name, 0) + 1
            assert p.level == caps[p.name][1]
        assert counts == {name: n for name, (n, _) in caps.items()}
        assert len({(p.x, p.y) for p in traps}) == len(traps)
        World(sampled, {})   # raises if a trap is off the map or on a building
        # Every trap is within two tiles of a building.
        near = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
        for p in buildings:
            size = stats.building(p.name, p.level).size
            near[max(p.x - 2, 0):p.x + size + 2, max(p.y - 2, 0):p.y + size + 2] = True
        assert all(near[p.x, p.y] for p in traps)
    assert S.sample_traps(layout, 1) == S.sample_traps(layout, 1)
    assert S.sample_traps(layout, 1) != S.sample_traps(layout, 2)


def test_a_town_hall_without_traps_gets_none():
    layout = base(1)
    assert S.trap_caps(1) == {}
    assert S.sample_traps(layout, 0) == S.strip_traps(layout)


def test_robustness_with_random_traps():
    layout = base(4)
    plan = random_plan(layout, seed=5)
    fixed = S.robustness(layout, plan, 3, workers=1)
    hidden = S.robustness(layout, plan, 3, workers=1, random_traps=True)
    assert (fixed["traps"], hidden["traps"]) == ("layout", "random")
    assert hidden == S.robustness(layout, plan, 3, workers=2, random_traps=True)
    # The same thing by hand: seed s runs on the trap placement s.
    stars = [S.replay_plan(S.sample_traps(layout, s), plan, sim_seed=s).stars
             for s in range(1000, 1003)]
    assert hidden["mean_stars"] == pytest.approx(sum(stars) / 3)


def test_solve_with_hidden_traps_never_looks_at_the_layouts_traps():
    layout = base(3)
    assert len(S.strip_traps(layout)) < len(layout), "the base has traps of its own"
    kwargs = dict(method="search", max_evals=12, workers=1, refine_s=20, refine_seeds=2,
                  check_seeds=2, hidden_traps=True)
    plan = S.solve(layout, **kwargs)
    info = plan["solver"]
    assert info["hidden_traps"]
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]   # on the real layout
    assert info["robustness"]["traps"] == "layout"
    assert info["robustness_random_traps"]["traps"] == "random"
    if info["refine"]:
        r = info["refine"]
        assert r["trap_seeds"] == [s + 1 for s in r["sim_seeds"]] and len(r["sim_seeds"]) >= 2
    # Moving the layout's own traps changes nothing about the plan.
    moved = S.strip_traps(layout) + S.sample_traps(layout, 99)[len(S.strip_traps(layout)):]
    assert S.solve(moved, **kwargs)["deploys"] == plan["deploys"]


# ------------------------------------------------------- the search's parts


def test_openers_use_the_whole_army_on_allowed_points():
    for th in (1, 3, 5):
        layout = base(th)
        army = S.full_army(th)
        levels = S.default_levels(th, army)
        w = S.new_world(layout, army, levels, 0)
        tiles = S._Tiles(w, army)
        plans = S._openers(army, levels, tiles, w, np.random.default_rng(0))
        assert len(plans) >= 8
        for groups in plans:
            events = S._decode(groups, tiles)
            used = {}
            for _, name, x, y in events:
                if x is None:
                    # A hero's ability, used after he went in.
                    assert stats.is_hero(name)
                    continue
                used[name] = used.get(name, 0) + 1
                assert w.can_deploy(name, x, y)
            assert used == army
            heroes = [name for name in army if stats.is_hero(name)]
            assert sorted(e[1] for e in events if e[2] is None) == sorted(heroes)
    roles = S._roles(S.full_army(5), S.default_levels(5, S.full_army(5)))
    assert set(roles.values()) >= {"tank", "breaker", "air", "ranged", "melee", "spell"}


def test_drops_are_moved_to_the_edge_of_the_base():
    layout = base(3)
    army, levels = defaults(layout)
    w = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(w, army)
    troop = next(name for name in army if name not in spells_in(army))
    blocked = ~w.deploy_mask(troop)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x, y = tiles.place(troop, *rng.uniform(-10, MAP_SIZE + 10, 2))
        assert w.can_deploy(troop, x, y)
        assert tiles.place(troop, x, y) == (x, y)
        # Within two tiles of the red zone (or of the map edge it would lie beyond).
        i, j = int(np.floor(x)), int(np.floor(y))
        assert blocked[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].any()


def test_giving_up_early_never_drops_a_three_star():
    layout = base(3)
    army, levels = defaults(layout)
    sim = S._Sim(layout, army, levels)
    tiles = S._Tiles(sim.world((None, 0)), army)
    rng = np.random.default_rng(1)
    cut = 0
    for _ in range(12):
        events = S._decode(S._random_groups(army, tiles, rng), tiles)
        quick, = sim.run((events, ((None, 0),), True))
        full, = sim.run((events, ((None, 0),), False))
        assert not full.cut
        plan = S.make_plan(army, levels, 0, S._events_to_deploys(events))
        r = S.replay_plan(layout, plan)
        assert (full.stars, full.destruction, full.time_used) == (r.stars, r.destruction, r.time_used)
        if quick.cut:
            cut += 1
            assert full.stars < 3 and quick.time_used < full.time_used
        else:
            assert quick == full
    assert cut, "a small army's random attacks are mostly hopeless long before the end"


def test_search_with_several_scenarios_reports_every_one():
    layout = base(3)
    army = S.full_army(3)
    levels = S.default_levels(3, army)
    scenarios = [(None, 0), (1, 1), (2, 2)]
    r = S.search(layout, army, levels, max_evals=30, workers=1, seed=0, scenarios=scenarios,
                 stop_when_solved=False)
    assert len(r.outcomes) == 3 and not any(o.cut for o in r.outcomes)
    plan = S.make_plan(army, levels, 0, S._events_to_deploys(r.events))
    for (traps, sim_seed), o in zip(scenarios, r.outcomes):
        world = layout if traps is None else S.sample_traps(layout, traps)
        res = S.replay_plan(world, plan, sim_seed=sim_seed)
        assert (res.stars, res.destruction, res.time_used) == (o.stars, o.destruction, o.time_used)
    assert r.solved == all(o.stars == 3 for o in r.outcomes)


# ------------------------------------------------------- scripts/attack.py


def test_attack_script_on_a_layout_file(tmp_path, capsys):
    attack = load_script("attack")
    out = tmp_path / "out"
    source = SCRIPTS.parent / "bases" / "th3_turtle.json"
    code = attack.main(["--layout", str(source), "--army", "full", "--budget-minutes", "0.2",
                        "--refine-seconds", "1", "--check-seeds", "2", "--workers", "1",
                        "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "town hall 3" in printed and "traps are hidden" in printed
    assert "deploys:" in printed and "3 stars" in printed
    assert "traps as in the layout" in printed and "traps placed at random" in printed
    from clashrl.basegen import load_layout
    layout = load_layout(out / "layout.json")
    assert layout == load_layout(source)
    plan = S.load_plan(out / "plan.json")
    assert plan["army"] == env_mod.FULL_ARMIES[3]
    assert plan["solver"]["hidden_traps"]
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    assert (out / "replay.html").stat().st_size > 1000


def test_attack_script_drops_what_the_sim_cannot_load(tmp_path, capsys):
    attack = load_script("attack")
    P = S.Placement
    cannon = stats.building("cannon").size
    found = [P("town_hall", 10, 10, 3), P("cannon", 20, 20, 2), P("cannon", 21, 21, 1),
             P("no_such_building", 30, 30, 1), P("cannon", MAP_SIZE - 1, 5, 1),
             P("town_hall", 30, 10, 2), P("cannon", 5, 30, 99)]
    scores = [0.9, 0.5, 0.8, 0.9, 0.9, 0.4, 0.9]
    layout, messages = attack.sanitize(found, scores)
    top = stats.max_level("building", "cannon")
    # The surer of the two overlapping cannons stays; the order is kept.
    assert layout == [P("town_hall", 10, 10, 3), P("cannon", 21, 21, 1), P("cannon", 5, 30, top)]
    assert cannon > 1 and len(messages) == 5
    World(layout, {})
    # Without a town hall there is nothing to 3-star: the script says so and stops.
    path = tmp_path / "no_th.json"
    path.write_text(json.dumps([{"name": "cannon", "x": 20, "y": 20, "level": 1}]))
    assert attack.main(["--layout", str(path), "--out", str(tmp_path / "o")]) == 2
    assert "no town hall" in capsys.readouterr().out


def test_attack_script_stops_on_a_parse_that_missed_most_of_the_base(tmp_path, capsys, monkeypatch):
    attack = load_script("attack")
    P = S.Placement
    full = [P(b["name"], b["x"], b["y"], b["level"]) for b in json.loads((SCRIPTS.parent / "bases" / "th10_turtle.json").read_text())]
    got, most = attack.completeness(full, 10)
    assert got >= 0.84 * most  # a whole base is far above the line
    # A parse that found only the town hall and a few buildings: the grid was read wrong.
    sparse = [b for b in full if b.name in ("town_hall", "cannon", "wall")]
    assert attack.completeness(sparse, 10)[0] < attack.FOUND_SHARE * most
    image = tmp_path / "shot.png"
    image.write_bytes(b"")
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (sparse, [0.9] * len(sparse), None))
    assert attack.main([str(image), "--out", str(tmp_path / "o")]) == 2
    out = capsys.readouterr().out
    assert "STOPPED" in out and "--allow-partial" in out
    # A wrong grid finds more, but still far too few.
    kept = [b for b in full if b.name == "wall" or b.name == "town_hall"]
    rest = [b for b in full if b not in kept and not stats.building(b.name, b.level).is_trap]
    shifted = kept + rest[:int(0.72 * most)]
    assert attack.completeness(shifted, 10)[0] < attack.FOUND_SHARE * most
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (shifted, [0.9] * len(shifted), None))
    assert attack.main([str(image), "--out", str(tmp_path / "o1")]) == 2
    assert "STOPPED" in capsys.readouterr().out

    # No town hall recognised: the parser's best guess is passed on.
    class Guess:
        level = 9
        above = None
        library_top = 11
        def text(self):
            return "TH9 (confidence 0.70). Evidence: walls"
    no_th = [b for b in full if b.name != "town_hall"]
    monkeypatch.setattr(attack, "parse_screenshot",
                        lambda args, out: (no_th, [0.9] * len(no_th), Guess(), 11, (60, 70)))
    assert attack.main([str(image), "--out", str(tmp_path / "o2")]) == 2
    out = capsys.readouterr().out
    assert "no town hall" in out and "TH9 (confidence 0.70)" in out and "--th 9" in out

    # The same guess on a parse that does not fit the picture (a town hall 14
    # read as TH10: 2 of 76 buildings matched well) is not offered as the level.
    for well in ((2, 76), None):
        monkeypatch.setattr(attack, "parse_screenshot",
                            lambda args, out: (no_th, [0.9] * len(no_th), Guess(), 11, well))
        assert attack.main([str(image), "--out", str(tmp_path / "o2b")]) == 2
        out = capsys.readouterr().out
        assert "--th 9" not in out and "does not fit the picture" in out and "level is unknown" in out
        assert ("only 2 of the 76" in out) == (well is not None)

    # A base that may be above what the parser knows: its guess is not offered as the level to use.
    high = Guess()
    high.level, high.above = 11, 12
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (no_th, [0.9] * len(no_th), high))
    assert attack.main([str(image), "--out", str(tmp_path / "o3")]) == 2
    out = capsys.readouterr().out
    assert "above town hall 11" in out and "--th 11" not in out

    # Counts that look above the library on a parse that does not fit the
    # picture (a wrong grid) say nothing about the level.
    monkeypatch.setattr(attack, "parse_screenshot",
                        lambda args, out: (no_th, [0.9] * len(no_th), high, 11, (2, 87), True))
    assert attack.main([str(image), "--out", str(tmp_path / "o4")]) == 2
    out = capsys.readouterr().out
    assert "above town hall 11" not in out and "--th 11" not in out
    assert "does not fit the picture" in out and "level is unknown" in out


def test_attack_script_notices_a_town_hall_read_too_high():
    attack = load_script("attack")
    P = S.Placement
    # Everything but the town hall is what a town hall 3 can have.
    th3 = [p for p in base(3) if p.name != "town_hall"]
    assert attack.lowest_th(th3 + [P("town_hall", 0, 0, 5)]) == 3
    # One stray level does not hide it; a base of higher levels is not flagged.
    stray = th3 + [P("cannon", 0, 0, stats.max_level("building", "cannon"))]
    assert attack.lowest_th(stray) == 3
    assert attack.lowest_th([p for p in base(5) if p.name != "town_hall"]) == 5
    assert attack.lowest_th([]) is None


def test_sampled_traps_fit_at_every_town_hall():
    # Traps larger than one tile (the giant bomb) must land on free ground.
    import glob
    from clashrl.basegen import load_layout
    from clashrl.world import World
    for path in sorted(glob.glob("bases/th[67]_*.json"))[:4]:
        layout = load_layout(path)
        for seed in range(3):
            sampled = S.sample_traps(layout, seed)
            names = [p.name for p in sampled]
            assert "giant_bomb" in names
            World(sampled, {"barbarian": 1}, {"barbarian": 1}, seed=0)   # raises on overlap


# ------------------------------------- what a screenshot does not show, taps


def fixture(name: str):
    from clashrl.basegen import load_layout
    return load_layout(SCRIPTS.parent / "bases" / f"{name}.json")


def test_tap_error_is_small_and_repeatable():
    events = ((0, "archer", 3, 4), (5, "archer", 3.5, 4.5), (40, "barbarian_king", None, 0.5),
              (60, "lightning_spell", 20.25, 21.75))
    a = S.jitter(events, 1)
    assert a == S.jitter(events, 1) and a != S.jitter(events, 2)
    assert len(a) == len(events) and [e[0] for e in a] == sorted(e[0] for e in a)
    span = round(S.TAP_SECONDS / TICK)
    for e in events:
        moved = [m for m in a if m[1] == e[1] and abs(m[0] - e[0]) <= span]
        assert moved, e
        if e[2] is None:
            assert any(m[2] is None and m[3] == e[3] for m in moved)   # only the moment moves
            continue
        fx = e[2] + 0.5 if isinstance(e[2], int) else e[2]
        fy = e[3] + 0.5 if isinstance(e[3], int) else e[3]
        assert any(abs(m[2] - fx) <= S.TAP_TILES + 0.01 and abs(m[3] - fy) <= S.TAP_TILES + 0.01
                   for m in moved)


def test_sampled_hidden_teslas_are_legal_and_within_the_caps():
    layout = fixture("th7_turtle")
    caps = S.hidden_caps(7)
    assert caps and S.hidden_caps(5) == {}
    seen = S.strip_hidden(layout)
    assert len(seen) == len(layout) - sum(n for n, _ in caps.values())
    taken = set()
    for p in seen:
        size = stats.building(p.name, p.level).size
        taken |= {(p.x + i, p.y + j) for i in range(size) for j in range(size)}
    for seed in range(3):
        sampled = S.sample_hidden(layout, seed)
        assert sampled == S.sample_hidden(layout, seed)
        new = [p for p in sampled if stats.building(p.name, p.level).hidden]
        assert sorted((p.name, p.level) for p in new) == sorted(
            (name, level) for name, (n, level) in caps.items() for _ in range(n))
        for p in new:
            size = stats.building(p.name, p.level).size
            assert not taken & {(p.x + i, p.y + j) for i in range(size) for j in range(size)}
        # The seen buildings stay as they are; traps stay last.
        assert [p for p in sampled if not stats.building(p.name, p.level).hidden] == seen
        World(sampled, {})
    assert S.sample_hidden(layout, 0) != S.sample_hidden(layout, 1)
    # The search never drops into a gap in the red zone that a hidden tesla may close.
    army = S.full_army(7)
    w = S.new_world(seen, army, S.default_levels(7, army), 0)
    tiles = S._Tiles(w, army, open_only=True)
    holes = S.red_zone_holes(seen)
    rng = np.random.default_rng(0)
    for _ in range(100):
        x, y = tiles.place("giant", *rng.uniform(0, MAP_SIZE, 2))
        if 0 <= x < MAP_SIZE and 0 <= y < MAP_SIZE:
            assert not holes[int(x), int(y)]


@pytest.mark.parametrize("th", [4, 7])
def test_castle_fills_fit_the_castle(th):
    layout = base(th)
    castle = next(p for p in layout if p.name == S.CASTLE)
    capacity = stats.building(castle.name, castle.level).capacity
    fills = S.layout_castle_fills(layout)
    assert fills[0] == [] and len(fills) >= 3
    have = set(stats.units_at_th(th))
    for fill in fills:
        room = sum(stats.troop(name, level).housing for name, level in fill)
        assert room <= capacity
        assert all(name in have and level == stats.troop_level_at_th(name, th) for name, level in fill)
    for i, fill in enumerate(fills):
        filled = S.fill_castles(layout, i)
        inside = next(p for p in filled if p.name == S.CASTLE).troops
        assert S.castle_text(inside or ()) == S.castle_text(fill)
        World(filled, {})
    assert S.castle_text([]) == "empty"


def test_hero_abilities_are_plan_events(tmp_path):
    layout = base(5)
    army = S.full_army(5)
    levels = S.default_levels(5, army)
    tiles = S._Tiles(S.new_world(layout, army, levels, 0), army)
    groups = S._openers(army, levels, tiles, S.new_world(layout, army, levels, 0),
                        np.random.default_rng(0))[0]
    events = S._decode(groups, tiles)
    plan = S.plan_from_events(army, levels, 0, events)
    hero = "barbarian_king"
    assert [a["hero"] for a in plan["abilities"]] == [hero]
    when = plan["abilities"][0]["t"]
    assert when > next(d["t"] for d in plan["deploys"] if d["troop"] == hero)
    # Round trips: JSON, events, groups.
    S.save_plan(plan, tmp_path / "p.json")
    assert S.load_plan(tmp_path / "p.json") == plan
    assert tuple(S._plan_events(plan)) == events
    assert S._decode(S._groups_from_events(events), tiles) == events
    assert any("use the ability" in line for line in S.describe_plan(plan))
    # The ability is used at the tick written, not before (hp_below 0: no sooner).
    plan["abilities"][0]["hp_below"] = 0.0
    used_at = []
    for t in (when + 3.0, when + 6.0):
        trial = dict(plan, abilities=[{"t": t, "hero": hero, "hp_below": 0.0}])
        w = S.new_world(layout, army, levels, 0)
        orig = w.use_ability
        w.use_ability = lambda name, w=w, orig=orig: used_at.append((name, w.time)) or orig(name)
        S._play(w, S._plan_events(trial))
        assert [n for n, _ in used_at] == [hero]
        assert used_at.pop()[1] == pytest.approx(t)
    plan["result"] = S.result_dict(S.replay_plan(layout, plan))
    # The env plays it back the same way.
    replay = S.record_plan(layout, plan, "test")
    assert replay["result"]["stars"] == plan["result"]["stars"]
    assert replay["result"]["destruction"] == plan["result"]["destruction"]


@pytest.mark.parametrize("th", [3, 5, 6, 7, 8, 9, 10])
def test_army_candidates_fill_the_camps(th):
    camp, room = stats.camp_capacity(th), stats.spell_capacity(th)
    cands = S.army_candidates(th)
    assert len(cands) >= 3
    assert cands[0] == ("full", S.full_army(th))
    labels = [label for label, _ in cands]
    assert len(set(labels)) == len(labels)
    heroes = [n for n in stats.units_at_th(th) if stats.is_hero(n)]
    smallest = min(stats.troop(n).housing for n in stats.units_at_th(th)
                   if not stats.is_spell(n) and not stats.is_hero(n))
    rng = np.random.default_rng(th)
    for label, army in cands:
        assert stats.army_problems(army, th) == [], label
        levels = S.default_levels(th, army)
        troops = sum(stats.troop(n, levels[n]).housing * k for n, k in army.items()
                     if not stats.is_spell(n) and not stats.is_hero(n))
        spells = sum(stats.spell(n, levels[n]).housing * k for n, k in army.items() if stats.is_spell(n))
        assert camp - smallest < troops <= camp, label
        assert spells <= room
        # As many heroes as the hero hall has slots for.
        slots = min(stats.hero_slots(th), len(heroes))
        assert sum(army.get(h, 0) for h in heroes) == slots
        for _ in range(8):
            other = S.mutate_army(army, th, rng)
            if other is not None:
                assert other != army and stats.army_problems(other, th) == []
                assert sum(other.get(h, 0) for h in heroes) == slots


def test_robustness_over_teslas_castle_and_taps_is_what_replays_give():
    layout = fixture("th7_turtle")
    plan = random_plan(layout, seed=1)
    n, first = 3, 1000
    every = S.robustness(layout, plan, n, first_seed=first, random_traps=True, random_hidden=True,
                         castles=True, tap_error=True)
    assert (every["traps"], every["hidden"], every["castle"], every["taps"]) == (
        "random", "random", "fills", "off")
    assert sum(b for _, b in every["by_castle"].values()) == n
    # By hand: run s gets trap and tesla placement s, castle fill number i, tap error s.
    stars = []
    for i, s in enumerate(range(first, first + n)):
        world = S.fill_castles(S.sample_traps(S.sample_hidden(layout, s), s), i)
        w = S.new_world(world, plan["army"], plan["troop_level"], s)
        S._play(w, S.jitter(S._plan_events(plan), s))
        stars.append(w.result().stars)
    assert every["mean_stars"] == pytest.approx(sum(stars) / n)
    assert every == S.robustness(layout, plan, n, workers=2, first_seed=first, random_traps=True,
                                 random_hidden=True, castles=True, tap_error=True)


def test_solve_never_looks_at_hidden_teslas_or_the_castle():
    layout = fixture("th7_turtle")
    army = dict(S.army_candidates(7))["air"]    # finds a 3-star at once on this base
    kwargs = dict(method="search", max_evals=8, workers=1, refine_s=20, refine_seeds=2,
                  check_seeds=0, hidden_traps=True, hidden_teslas=True, unknown_castle=True,
                  tap_error=True)
    plan = S.solve(layout, army, **kwargs)
    info = plan["solver"]
    assert info["hidden_teslas"] and info["unknown_castle"] and info["tap_error"]
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    assert info["refine"], "a 3-star was found in the first scenario"
    if info["refine"]:
        r = info["refine"]
        assert r["hidden_seeds"] == r["trap_seeds"] == [s + 1 for s in r["sim_seeds"]]
        assert r["tap_seeds"] == r["sim_seeds"] and len(set(r["castles"])) > 1
    # Moving the teslas and filling the castle changes nothing about the plan.
    moved = S.fill_castles(S.sample_hidden(layout, 99), 2)
    assert moved != layout
    assert S.solve(moved, army, **kwargs)["deploys"] == plan["deploys"]


def test_random_versions_of_a_base_do_not_give_away_its_traps():
    """Sampled hidden teslas used to keep off the tiles of the layout's own traps."""
    layout = base(9)
    moved = S.sample_traps(layout, 99)
    assert S.strip_traps(moved) == S.strip_traps(layout) and moved != layout
    a, b = S._Sim(layout), S._Sim(moved)
    for i in range(1, 9):
        sc = S.Scenario(traps=i, sim_seed=i, hidden=i, castle=0)
        assert a.layout_for(sc) == b.layout_for(sc)
    # With the traps known, the teslas do keep off them.
    known = a.layout_for(S.Scenario(traps=None, sim_seed=1, hidden=1))
    assert [p for p in known if S.stats.building(p.name, p.level).is_trap] \
        == [p for p in layout if S.stats.building(p.name, p.level).is_trap]


def test_solve_chooses_among_armies():
    layout = base(3, seed=1)
    plan = S.solve(layout, method="search", max_evals=4, workers=1, refine_s=5, refine_seeds=2,
                   check_seeds=0, choose_army=True, army_s=5)
    info = plan["solver"]
    tried = info["armies"]
    assert len(tried) >= 3 and info["army"] in [t["label"] for t in tried]
    chosen = next(t for t in tried if t["label"] == info["army"])
    assert chosen["army"] == plan["army"] and stats.army_problems(plan["army"], 3) == []
    assert plan["troop_level"] == S.default_levels(3, plan["army"])
    assert {a["army"] for a in info["attempts"]} <= {t["label"].split(" +")[0] for t in tried}
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    # Without choose_army the full army is used, as before.
    assert S.solve(layout, method="search", max_evals=3, workers=1, refine_s=0,
                   check_seeds=0)["army"] == S.full_army(3)


def test_sampled_traps_go_deep_into_the_base():
    # Defenders hide traps inside the base, not around its edge.
    for name in ("th5_turtle", "th6_funnel", "th7_spread"):
        layout = fixture(name)
        buildings = [p for p in S.strip_traps(layout) if not stats.building(p.name).is_wall]
        core = S._core(buildings)
        assert core.max() <= 1.05 + 1e-9 and core.min() == pytest.approx(0.05)
        depth = lambda ps: np.mean([core[p.x, p.y] for p in ps])
        traps = [p for s in range(4) for p in S.sample_traps(layout, s)
                 if stats.building(p.name).is_trap]
        assert depth(traps) > depth(buildings) + 0.1


def test_units_that_come_out_of_others_count_for_giving_up():
    # Golemites, lava pups, a witch's skeletons, the skeleton spell's: none is
    # in the army, all can still take hit points off the base.
    army = {"golem": 1, "witch": 1, "lava_hound": 1, "skeleton_spell": 1, "earthquake_spell": 1,
            "archer_queen": 1}
    pot = S._potential(army, 1)
    for name in stats.summoned_names():
        rate, once = pot[name]
        assert rate >= 0 and once >= 0
    for name, kid in (("golem", "golemite"), ("lava_hound", "lava_pup")):
        assert pot[name][0] > stats.troop(name, 1).dps
    assert pot["skeleton_spell"][0] > 0
    assert pot["earthquake_spell"][1] == float("inf")
    # A search that gives up early runs on a town hall 9 base with its full army.
    layout = fixture("th9_turtle")
    r = S.search(layout, S.full_army(9), S.default_levels(9, S.full_army(9)), max_evals=2,
                 workers=1, seed=0, give_up=True)
    assert r.evaluations == 2


def test_a_plan_tuned_on_hidden_versions_is_not_called_unsolved():
    cli = load_script("solve")
    found = cli.unsolved_text({"found_3_star": True})
    assert "NOT SOLVED" not in found and "robustness" in found
    assert "NOT SOLVED" in cli.unsolved_text({"found_3_star": False})


def test_heroes_carry_their_equipment_and_env_replays_use_the_same_levels():
    layout = fixture("th10_turtle")
    army = {"miner": 4, "healing_spell": 1, "barbarian_king": 1, "archer_queen": 1}
    levels = S.default_levels(10, army)
    w = S.new_world(layout, army, levels, 0)
    for hero in ("barbarian_king", "archer_queen"):
        for piece in stats.equipment_names(hero):
            assert w.troop_levels[piece] == stats.equipment_level_at_th(piece, 10) > 1
    # A level written in the plan wins.
    piece = stats.equipment_names("barbarian_king")[0]
    assert S.new_world(layout, army, {**levels, piece: 2}, 0).troop_levels[piece] == 2
    # The env a plan is played back in builds its world with the same levels,
    # so the viewer shows what the solver scored.
    plan = S.make_plan(army, levels, 0, [{"t": 0.0, "troop": "barbarian_king", "x": -1.5, "y": 10.5}])
    env = S.plan_env(layout, plan)
    env.reset(seed=0)
    assert env.world.troop_levels == S.new_world(layout, plan["army"], plan["troop_level"],
                                                 plan["sim_seed"]).troop_levels


def test_miners_make_their_own_armies_from_town_hall_10():
    assert S._troop_kind(stats.troop("miner", 3)) == "burrower"
    assert all("burrow" not in dict(S.army_candidates(th)) for th in range(1, 10))
    cands = dict(S.army_candidates(10))
    burrow = cands["burrow"]
    assert burrow["miner"] * stats.troop("miner").housing == stats.camp_capacity(10)
    assert burrow.get("healing_spell", 0) >= 4 and burrow.get("poison_spell", 0) == 1
    assert cands["hybrid"].get("hog_rider", 0) > 0 and cands["hybrid"]["miner"] > 0


def test_openers_time_freeze_poison_and_clone_and_pair_quakes_with_bolts():
    layout = fixture("th10_turtle")
    army = {"dragon": 11, "balloon": 4, "lightning_spell": 6, "earthquake_spell": 2,
            "freeze_spell": 1, "archer_queen": 1, "minion_prince": 1}
    levels = S.default_levels(10, army)
    w = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(w, army)
    bolt = stats.spell("lightning_spell", levels["lightning_spell"])
    quake = stats.spell("earthquake_spell", levels["earthquake_spell"])
    hp = {(b.x + b.stats.size / 2, b.y + b.stats.size / 2): b.hp for b in w.buildings}
    for groups in S._openers(army, levels, tiles, w, np.random.default_rng(0)):
        spells = [g for g in groups if g.troop.endswith("_spell")]
        assert sum(g.n for g in spells if g.troop == "lightning_spell") == 6
        assert sum(g.n for g in spells if g.troop == "earthquake_spell") == 2
        freeze = [g for g in spells if g.troop == "freeze_spell"]
        assert len(freeze) == 1 and freeze[0].tick > 0     # when the army gets there, not at once
        for g in spells:
            if g.troop == "lightning_spell" and g.n * bolt.damage < hp[(g.ax, g.ay)]:
                continue
            if g.troop == "lightning_spell":
                quaked = any(o.troop == "earthquake_spell" and (o.ax, o.ay) == (g.ax, g.ay)
                             for o in spells)
                left = hp[(g.ax, g.ay)] * (1 - quake.percent / 100 if quaked else 1)
                assert (g.n - 1) * bolt.damage < left <= g.n * bolt.damage   # no bolt to spare
    full = S.full_army(10)
    levels = S.default_levels(10, full)
    w = S.new_world(layout, full, levels, 0)
    groups = S._openers(full, levels, S._Tiles(w, full), w, np.random.default_rng(0))[0]
    for name in ("poison_spell", "clone_spell"):
        assert all(g.tick > 0 for g in groups if g.troop == name)


def test_a_single_inferno_counts_for_more_than_its_first_damage():
    layout = fixture("th10_turtle")
    w = S.new_world(layout, {"miner": 1}, 1, 0)
    infernos = [b.stats for b in w.buildings if b.stats.name == "inferno_tower"]
    single = next(st for st in infernos if not st.multi)
    multi = next(st for st in infernos if st.multi)
    assert S._threat(single) > 5 * single.dps
    assert S._threat(multi) == multi.dps * multi.max_targets
    cannon = next(b.stats for b in w.buildings if b.stats.name == "cannon")
    assert S._threat(cannon) == cannon.dps


def test_attack_script_keeps_the_modes_a_player_can_see():
    attack = load_script("attack")
    layout = fixture("th10_turtle")
    kept, _ = attack.sanitize(layout)
    modes = lambda ps: sorted((p.name, p.x, p.y, p.mode) for p in ps if p.mode)
    assert modes(kept) == modes(layout) and any(p.mode == "multi" for p in kept)


LABELS = Path(__file__).parent.parent / "data" / "labels"


def labelled(name: str):
    """A real base from the parser's labels, traps and teslas where they really were."""
    from clashrl.world import Placement
    rows = json.loads((LABELS / f"{name}.json").read_text())["layout"]
    return [Placement(**r) for r in rows]


def test_the_trap_prior_puts_real_traps_and_teslas_where_real_bases_have_them():
    # Real town hall 7 bases: each real trap and tesla is on a tile the prior
    # makes several times likelier than a uniform guess over the free tiles.
    gain = {"trap": [], "tesla": []}
    for name in ("th7_defence_247", "th7_war_171", "th7_farm_284"):
        layout = labelled(name)
        traps = S._trap_weights(S.strip_traps(layout))
        teslas = S._hidden_weights(S.strip_traps(S.strip_hidden(layout)))
        for p in layout:
            st = stats.building(p.name, p.level)
            if not (st.is_trap or st.hidden):
                continue
            w = S._footprint_weights((teslas if st.hidden else traps).copy(), st.size)
            free = S._footprint_weights((w > 0).astype(float) if st.size == 1 else
                                        ((teslas if st.hidden else traps) > 0).astype(float), st.size)
            gain["tesla" if st.hidden else "trap"].append(
                np.log(w[p.x, p.y] / w.sum() * max((free > 0).sum(), 1) + 1e-12))
    assert np.mean(gain["trap"]) > np.log(2.5)
    assert np.mean(gain["tesla"]) > np.log(4.0)


def test_sampled_traps_have_a_style_per_base():
    # Real bases keep all their traps tight in the core or spread them out;
    # the sampler draws that per seed, so the mean depth varies from seed to
    # seed far more than drawing every trap on its own would make it.
    layout = fixture("th7_turtle")
    base = S.strip_traps(layout)
    core = S._core(base)
    depth = lambda ps: np.mean([core[p.x, p.y] for p in ps if stats.building(p.name).is_trap])
    depths = [depth(S.sample_traps(layout, s)) for s in range(16)]
    assert max(depths) - min(depths) > 0.15
    tight, loose = S._trap_weights(base, depth=8), S._trap_weights(base, depth=1)
    mean = lambda w: (w * core).sum() / w.sum()
    assert mean(tight) > mean(loose) + 0.1


def test_the_grand_warden_flies_with_an_air_army_and_the_plan_says_so():
    layout = fixture("th11_turtle")
    cands = dict(S.army_candidates(11))
    air = cands["edrag"]
    assert air["grand_warden"] == 1 and S.default_hero_modes(air) == {"grand_warden": "air"}
    assert S.default_hero_modes(cands["burrow"]) == {}
    levels = S.default_levels(11, air)
    w = S.new_world(layout, air, levels, 0, S.default_hero_modes(air))
    assert w.deploy("grand_warden", -1.5, 10.5)
    assert w.troops[-1].stats.flying
    plan = S.make_plan(air, levels, 0, [{"t": 0.0, "troop": "grand_warden", "x": -1.5, "y": 10.5},
                                         {"t": 0.5, "troop": "electro_dragon", "x": -1.5, "y": 12.5}],
                       abilities=[{"t": 5.0, "hero": "grand_warden"}],
                       hero_modes=S.default_hero_modes(air))
    assert plan["hero_modes"] == {"grand_warden": "air"}
    assert "set grand_warden to air mode" in S.describe_plan(plan)[0]
    # The viewer's env plays it with the Warden in the air too, to the same result.
    env = S.plan_env(layout, plan)
    env.reset(seed=0)
    assert env.world.hero_modes == {"grand_warden": "air"}
    res = S.result_dict(S.replay_plan(layout, plan))
    replay = S.record_plan(layout, plan)
    assert (replay["result"]["stars"], replay["result"]["destruction"]) == (res["stars"], res["destruction"])
    assert "hero_modes" not in S.make_plan({"archer": 1}, 1, 0, [])


def test_town_hall_11_armies_bring_the_warden_and_keep_to_the_rules():
    cands = dict(S.army_candidates(11))
    assert {"edrag", "edrag_loon", "lavaloon", "queen", "bowitch"} <= set(cands)
    for label, army in cands.items():
        assert stats.army_problems(army, 11) == [], label
        assert army.get("grand_warden") == 1, label
        assert sum(1 for n in army if stats.is_super_troop(n)) <= stats.MAX_SUPER_TROOPS
    assert cands["edrag"]["electro_dragon"] * 30 >= 0.75 * stats.camp_capacity(11)
    assert cands["queen"]["archer_queen"] == 1 and cands["queen"]["healer"] == 4
    # Town halls 1-9 keep the armies they had.
    assert all(not {"edrag", "lavaloon", "queen", "bowitch"} & set(dict(S.army_candidates(th)))
               for th in range(1, 10))
    rng = np.random.default_rng(0)
    for _ in range(40):
        out = S.mutate_army(cands["edrag"], 11, rng)
        assert out is None or stats.army_problems(out, 11) == []


def test_the_wardens_tome_is_timed_to_the_core_or_the_eagle():
    layout = fixture("th11_turtle")
    army = dict(S.army_candidates(11))["edrag"]
    levels = S.default_levels(11, army)
    modes = S.default_hero_modes(army)
    w = S.new_world(layout, army, levels, 0, modes)
    plans = S._openers(army, levels, S._Tiles(w, army), w, np.random.default_rng(0))
    tomes = [[g for g in p if g.troop == "grand_warden" and g.ability is not None] for p in plans]
    assert all(len(t) == 1 and t[0].ability == 0.0 for t in tomes)
    ticks = {t[0].tick for t in tomes}
    assert len(ticks) > 2
    # Played out, the Warden uses it, and nothing in his aura takes damage meanwhile.
    events = S._decode(plans[0], S._Tiles(w, army))
    w = S.new_world(layout, army, levels, 0, modes)
    S._play(w, events)
    assert any(name == "grand_warden" for name, _ in w.abilities_used)


def test_openers_for_lava_loon_and_queen_charge():
    layout = fixture("th10_turtle")
    cands = dict(S.army_candidates(10))
    for label in ("lavaloon", "queen"):
        army = cands[label]
        levels = S.default_levels(10, army)
        w = S.new_world(layout, army, levels, 0)
        plans = S._openers(army, levels, S._Tiles(w, army), w, np.random.default_rng(0))
        first = lambda groups, name: min(g.tick for g in groups if g.troop == name and g.ability is None)
        if label == "lavaloon":
            # The hounds go in first, the balloons once they draw the fire.
            assert all(first(p, "lava_hound") < first(p, "balloon") for p in plans)
        else:
            charges = [p for p in plans if first(p, "archer_queen") == 0]
            assert charges
            for p in charges:
                assert first(p, "healer") < first(p, "hog_rider") and first(p, "healer") < first(p, "miner")


# ------------------------------------------------- town hall 12, robustness


def test_castle_for_fills_the_castle_at_the_best_level():
    for th in (10, 11, 12):
        room = stats.castle_capacity(th)
        for label, army in S.army_candidates(th):
            castle = S.castle_for(army, th)
            used = sum(stats.troop(name, level).housing for name, level in castle)
            assert room - 4 <= used <= room, (th, label)
            for name, level in castle:
                assert not stats.is_siege(name) and not stats.is_hero(name)
                assert level == stats.troop_level_at_th(name, th)
    edrag = dict(S.army_candidates(12))["edrag"]
    assert S.castle_for(edrag, 12)[0][0] == "electro_dragon"   # the army's main troop first
    assert S.castle_for(S.full_army(3), 1) == []


def test_town_hall_12_armies_bring_one_siege_machine():
    th = 12
    cands = dict(S.army_candidates(th))
    for label in ("full", "edrag", "edrag_loon", "lavaloon", "air", "hybrid", "yeti", "bowitch"):
        assert label in cands, label
    sieges = {label: [n for n in army if stats.is_siege(n)] for label, army in cands.items()}
    assert all(len(v) == 1 for v in sieges.values()), sieges
    assert sieges["edrag"] == ["battle_blimp"] and sieges["edrag_loon"] == ["stone_slammer"]
    assert sieges["hybrid"] == ["wall_wrecker"] and sieges["yeti"] == ["wall_wrecker"]
    camp = stats.camp_capacity(th)
    rng = np.random.default_rng(12)
    swapped = 0
    for label, army in cands.items():
        assert stats.army_problems(army, th) == [], label
        assert camp - 5 < stats.army_housing(army)[0] <= camp, label
        for _ in range(30):
            other = S.mutate_army(army, th, rng)
            if other is not None:
                assert stats.army_problems(other, th) == []
                machines = [n for n in other if stats.is_siege(n)]
                assert len(machines) == 1
                swapped += machines != sieges[label]
    assert swapped > 0
    # Below town hall 12 nothing changes: no siege machine, no castle troops.
    assert not any(stats.is_siege(n) for _, a in S.army_candidates(11) for n in a)


def blimp_world(release: float | None, share: float = 0.0):
    layout = fixture("th12_spread")
    army = {"electro_dragon": 2, "battle_blimp": 1}
    levels = S.default_levels(12, army)
    plan = S.make_plan(army, levels, 0, [
        # The town hall is at the west edge: the blimp crosses the base.
        {"t": 0.0, "troop": "battle_blimp", "x": 45.5, "y": 22.0},
        {"t": 0.0, "troop": "electro_dragon", "x": 45.5, "y": 20.0},
        {"t": 0.1, "troop": "electro_dragon", "x": 45.5, "y": 24.0}],
        castle_troops=[["electro_dragon", 3]],
        castle_release=None if release is None else {"t": release, "hp_below": share})
    return layout, plan


def test_castle_release_is_a_plan_event_that_replays_exactly():
    layout, plan = blimp_world(release=3.0)
    assert plan["castle_troops"] == [["electro_dragon", 3]]
    assert plan["castle_release"] == {"t": 3.0, "hp_below": 0.0}
    assert any(e[1] == S.CASTLE and e[2] is None for e in S._plan_events(plan))
    assert S._events_to_abilities(S._plan_events(plan)) == []
    w = S.new_world(layout, plan["army"], plan["troop_level"], 0, castle_troops=plan["castle_troops"])
    events = S._plan_events(plan)
    drops = [e for e in events if e[2] is not None]
    for tick in range(40):
        for e in drops:
            if e[0] == tick:
                w.deploy(e[1], e[2], e[3])
        w.step()
    assert sum(t.stats.name == "electro_dragon" for t in w.troops) == 2   # still inside
    S._use_abilities(w, [(30, S.CASTLE, 0.0)], 40, {})
    w.step()
    assert sum(t.stats.name == "electro_dragon" for t in w.troops) == 3   # out at 3 s
    # The same through replay_plan and through the env the viewer records.
    res = S.result_dict(S.replay_plan(layout, plan))
    rec = S.record_plan(layout, plan)
    assert (rec["result"]["stars"], rec["result"]["destruction"]) == (res["stars"], res["destruction"])
    assert any("open the siege machine" in line for line in S.describe_plan(plan))
    # Opening it at 3 s is not what letting it reach the town hall does.
    late = S.replay_plan(layout, blimp_world(release=None)[1])
    assert S.result_dict(late) != res or late.troops_deployed != S.replay_plan(layout, plan).troops_deployed


def test_castle_troops_without_a_siege_machine_have_a_drop_of_their_own():
    layout = fixture("th11_spread")
    army = {"electro_dragon": 2}
    levels = S.default_levels(11, army)
    castle = [["electro_dragon", 2]]
    w = S.new_world(layout, army, levels, 0, castle_troops=castle)
    tiles = S._Tiles(w, army)
    assert tiles.castle_drop and tiles.carrier is None and S.CASTLE in tiles.zone
    groups = S._random_groups(tiles.units(army), tiles, np.random.default_rng(0))
    assert sum(g.troop == S.CASTLE for g in groups) == 1
    groups = [g for g in groups if g.troop != S.CASTLE]
    assert sum(g.troop == S.CASTLE for g in S._with_abilities(groups, tiles)) == 1
    plan = S.plan_from_events(army, levels, 0, S._decode(S._with_abilities(groups, tiles), tiles),
                              castle_troops=castle)
    assert sum(d["troop"] == S.CASTLE for d in plan["deploys"]) == 1
    res = S.replay_plan(layout, plan, strict=True)
    assert res.troops_deployed == 3
    rec = S.record_plan(layout, plan)
    assert rec["result"]["stars"] == res.stars and rec["result"]["destruction"] == res.destruction


def test_hopeless_counts_the_castle_troops_still_inside():
    layout, plan = blimp_world(release=None)
    pot = S._potential(plan["army"], plan["troop_level"])
    w = S.new_world(layout, plan["army"], plan["troop_level"], 0, castle_troops=plan["castle_troops"])
    alone = S.new_world(layout, plan["army"], plan["troop_level"], 0)
    scored = [b for b in w.buildings if not b.stats.is_wall]
    # Both still have everything in hand; with the castle the army can do more.
    rate, once = pot["electro_dragon"]
    assert rate > 0 and len(S._castle_waiting(w)) == 1
    assert not S._hopeless(w, scored, pot) or S._hopeless(alone, [b for b in alone.buildings
                                                                  if not b.stats.is_wall], pot)


def test_solve_at_town_hall_12_brings_castle_troops_and_picks_on_new_scenarios():
    layout = fixture("th12_spread")
    army = dict(S.army_candidates(12))["edrag"]
    plan = S.solve(layout, army, method="search", max_evals=12, workers=1, refine_s=20,
                   refine_seeds=2, check_seeds=2, hidden_traps=True, unknown_castle=True,
                   pick_plans=3, pick_seeds=2)
    assert plan["castle_troops"] == S.castle_for(army, 12)
    assert S.result_dict(S.replay_plan(layout, plan, strict=False)) == plan["result"]
    info = plan["solver"]
    if info["refine"] and info["refine"]["used"]:
        pick = info["pick"]
        assert pick["scenarios"] == 2 and len(pick["three_star_on"]) == pick["plans"] <= 3
    r = info["robustness_everything"]
    lo, hi = r["three_star_interval"]
    assert 0.0 <= lo <= r["three_star_rate"] <= hi <= 1.0
    assert len(r["stars"]) == 2
    none = S.solve(layout, army, method="search", max_evals=4, workers=1, refine_s=0, check_seeds=0,
                   castle_troops=None)
    assert "castle_troops" not in none


def test_wilson_interval():
    assert S.wilson(20, 20)[1] == 1.0 and S.wilson(0, 20)[0] == 0.0
    lo, hi = S.wilson(19, 20)
    assert 0.75 < lo < 0.95 < hi
    a, b = S.wilson(38, 40)
    assert b - a < hi - lo        # more runs, a tighter interval


def test_freeze_goes_on_the_giga_tesla_at_town_hall_12():
    layout = fixture("th12_spread")
    army = dict(S.army_candidates(12))["edrag"]
    levels = S.default_levels(12, army)
    w = S.new_world(layout, army, levels, 0)
    spots = S._spell_spots(w, army, levels, S._roles(army, levels))
    hall = next(b for b in w.buildings if b.stats.category == "town_hall")
    center = (hall.x + hall.stats.size / 2, hall.y + hall.stats.size / 2)
    assert center in [c[:2] for c in spots["freeze_spell"]]
    assert center not in [c[:2] for c in spots["lightning_spell"]]   # it shrugs lightning off


def test_a_task_past_its_deadline_comes_back_empty():
    layout = fixture("th5_turtle")
    plan = random_plan(layout)
    events = tuple(S._plan_events(plan))
    key = S._army_key(plan["army"], plan["troop_level"])
    sim = S._Sim(layout)
    done, = sim.run((events, ((None, 0),), False, key, S._now() + 600))
    assert done is not None and done.stars == plan["result"]["stars"]
    late = sim.run((events, ((None, 0), (None, 1)), False, key, S._now() - 1))
    assert late == [None, None]


def test_search_keeps_to_its_budget():
    layout = fixture("th9_turtle")
    army, levels = defaults(layout)
    r = S.search(layout, army, levels, budget_s=1.5, workers=2, stop_when_solved=False)
    assert r.events is not None and r.evaluations > 0
    # A batch in flight at the deadline is dropped, not waited for (the
    # full replays of the best plan at the end are what is left over).
    assert r.seconds < 1.5 + 6.0


def test_robustness_many_is_each_check_on_its_own():
    layout = fixture("th7_turtle")
    plan = random_plan(layout, seed=2)
    kinds = {"plain": {}, "traps": {"random_traps": True}, "all": {"random_traps": True, "castles": True,
                                                                     "tap_error": True}}
    many = S.robustness_many(layout, plan, kinds, 3, first_seed=1000)
    for name, what in kinds.items():
        assert many[name] == S.robustness(layout, plan, 3, first_seed=1000, **what)


def test_solve_reports_its_stages_and_the_time_slept():
    layout = fixture("th3_turtle")
    plan = S.solve(layout, method="search", max_evals=3, workers=1, refine_s=0, check_seeds=2)
    info = plan["solver"]
    assert list(info["stages"])[0] == "start" and "checks" in info["stages"]
    assert sum(info["stages"].values()) <= info["seconds"] + 0.5
    assert info["slept_s"] >= 0.0


def test_scripts_share_the_solver_defaults():
    solve_cli, attack_cli = load_script("solve"), load_script("attack")
    for cli in (solve_cli, attack_cli):
        import argparse
        seen = {}
        real = argparse.ArgumentParser.parse_args

        def grab(self, argv=None, namespace=None, _seen=seen, _real=real):
            ns = _real(self, ["--layout", "x.json"], namespace)
            _seen.update(vars(ns))
            raise SystemExit(0)
        argparse.ArgumentParser.parse_args = grab
        try:
            with pytest.raises(SystemExit):
                cli.main([])
        finally:
            argparse.ArgumentParser.parse_args = real
        assert seen["budget_minutes"] * 60 == S.BUDGET_S
        assert seen["refine_seconds"] is None       # the solver's own, by town hall
        assert seen["army_seconds"] == S.ARMY_S
        assert seen["check_seeds"] == S.CHECK_SEEDS
        assert seen["workers"] == S.WORKERS
        assert seen["restarts"] is None             # the solver's own (`restarts_for`)
        assert seen["max_minutes"] is None          # and `cap_time`
        assert seen["method"] == "search"


def test_town_hall_14_armies_use_the_new_units():
    armies = dict(S.army_candidates(14))
    titan = armies["titan"]
    assert titan.get("electro_titan", 0) >= 3 and titan.get("druid", 0) >= 1
    assert titan.get("flame_flinger") == 1 and titan.get("ice_block_spell") == 1
    # The queen charge takes healers that fly, not the druid who walks.
    assert armies["queen"].get("healer", 0) >= 4 and "druid" not in armies["queen"]
    assert "riders" in dict(S.army_candidates(13))
    for label, army in armies.items():
        assert stats.army_problems(army, 14) == [], label
    flinger = stats.troop("flame_flinger", stats.troop_level_at_th("flame_flinger", 14))
    assert S._siege_kind(flinger) == "flinger"


def test_town_hall_14_plans_name_the_pets_and_replay_with_them():
    layout = fixture("th14_turtle")
    plan = S.solve(layout, S.full_army(14), method="search", max_evals=2, workers=1, refine_s=0,
                   check_seeds=0)
    assert plan["pets"] == stats.default_pets(14, [n for n in plan["army"] if stats.is_hero(n)])
    assert any("brings the pet" in line for line in S.describe_plan(plan))
    assert S.result_dict(S.replay_plan(layout, plan)) == plan["result"]
    other = dict(plan, pets={})
    w = S.new_world(layout, plan["army"], plan["troop_level"], 0, pets={})
    assert w.pets == {}
    assert S._army_key(plan["army"], 1, pets=plan["pets"]) != S._army_key(plan["army"], 1)
    # An army the solver tries keeps its pets in its key; the default ones
    # (None) give the same world as `stats.default_pets` in the heroes' modes.
    edrag = dict(S.army_candidates(14))["edrag"]
    tr = S._Try("edrag", edrag, 1)
    assert tr.key[4] is None and tr.modes == {"grand_warden": "air"}
    w = S.new_world(layout, edrag, 1, 0, tr.modes)
    assert w.pets == stats.default_pets(14, tr.heroes(), tr.modes) and w.pets["royal_champion"] == "mighty_yak"
    swap = S._Try("edrag", edrag, 1, pets=stats.pet_pairings(14, tr.heroes(), tr.modes)[1])
    assert swap.key != tr.key and swap.key[:4] == tr.key[:4]
    assert other["pets"] == {}


def test_ice_block_opens_like_a_freeze_on_a_defense():
    layout = fixture("th14_turtle")
    army = dict(S.army_candidates(14))["titan"]
    levels = S.default_levels(14, army)
    world = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(world, army)
    assert tiles.lasting["ice_block_spell"] == "heal"
    plans = S._openers(army, levels, tiles, world, np.random.default_rng(0))
    spots = S._spell_spots(world, army, levels, S._roles(army, levels))["ice_block_spell"]
    for groups in plans[:4]:
        ice = [g for g in groups if g.troop == "ice_block_spell"]
        assert len(ice) == 1 and ice[0].tick > 0
        assert any(abs(ice[0].ax - x) < 1.5 and abs(ice[0].ay - y) < 1.5 for x, y, _ in spots)


def test_some_sampled_traps_follow_the_fixture_rule():
    from clashrl import layouts as L
    layout = fixture("th10_turtle")
    picks = [np.random.default_rng([s, 4241]).random() < S.GENERATOR_TRAPS for s in range(40)]
    assert 10 < sum(picks) < 30
    s = picks.index(True)
    assert S.sample_traps(layout, s, 10) == L.sample_traps(
        S.strip_traps(layout), 10, np.random.default_rng([s, 7927]))
    assert L.validate_layout(S.sample_traps(layout, picks.index(False), 10), 10) == []


def test_town_hall_16_armies_bring_two_siege_machines_and_the_new_spells():
    armies = dict(S.army_candidates(16))
    for label in ("edrag", "lavaloon", "titan", "roots"):
        machines = [n for n in armies[label] if stats.is_siege(n)]
        assert len(machines) == 2, (label, machines)
        kinds = {S._siege_kind(stats.troop(n)) for n in machines}
        assert len(kinds) == 2, (label, kinds)
    for label, army in armies.items():
        assert stats.army_problems(army, 16) == [], label
    assert armies["edrag"].get("totem_spell") == 1
    # One machine at town hall 15, and the root riders' army from there on.
    armies15 = dict(S.army_candidates(15))
    assert sum(stats.is_siege(n) for n in armies15["edrag"]) == 1
    roots = armies15["roots"]
    assert roots.get("root_rider", 0) >= 4 and roots.get("druid", 0) >= 1
    assert armies15["queen"].get("revive_spell") == 1
    # An army change swaps one machine and keeps the other.
    rng = np.random.default_rng(3)
    edrag = armies["edrag"]
    seen = 0
    for _ in range(300):
        out = S.mutate_army(edrag, 16, rng)
        if out is not None and {n for n in out if stats.is_siege(n)} != {n for n in edrag if stats.is_siege(n)}:
            assert sum(stats.is_siege(n) for n in out) == 2
            assert len({n for n in out if stats.is_siege(n)} & {n for n in edrag if stats.is_siege(n)}) == 1
            seen += 1
    assert seen > 0


def test_totem_revive_and_angry_spells_open_where_they_help():
    layout = fixture("th16_turtle")
    army = {"electro_dragon": 8, "balloon": 16, "totem_spell": 1, "revive_spell": 1, "angry_spell": 1,
            "rage_spell": 2, "archer_queen": 1, "dragon_duke": 1, "battle_blimp": 1}
    levels = S.default_levels(16, army)
    world = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(world, army)
    assert tiles.lasting["revive_spell"] == "revive"
    assert tiles.lasting["angry_spell"] == "boost"
    assert "totem_spell" not in tiles.lasting
    plans = S._openers(army, levels, tiles, world, np.random.default_rng(0))
    spots = S._spell_spots(world, army, levels, S._roles(army, levels))["totem_spell"]
    for groups in plans[:4]:
        totem = [g for g in groups if g.troop == "totem_spell"]
        revive = [g for g in groups if g.troop == "revive_spell"]
        rage = [g for g in groups if g.troop == "rage_spell"]
        # The totem goes on a defense as the army gets there, not at once.
        assert len(totem) == 1 and totem[0].tick > 0
        assert any(abs(totem[0].ax - x) < 1.5 and abs(totem[0].ay - y) < 1.5 for x, y, _ in spots)
        # The revive well after the heroes went in, later than the boosts.
        assert len(revive) == 1 and revive[0].tick >= 300 and revive[0].tick > max(g.tick for g in rage)


class _Planned(Exception):
    """Raised in place of solving: the script got as far as planning."""


def _no_solve(*args, **kwargs):
    raise _Planned


def test_attack_script_stops_on_a_parse_that_misses_kinds_of_defense(tmp_path, capsys, monkeypatch):
    attack = load_script("attack")
    full = fixture("th9_turtle")
    assert attack.shortfalls(full, 9) == []
    # Most of the base is there, but two of six archer towers, three of
    # seven gold mines and no clan castle: a part of the base was missed.
    towers = [b for b in full if b.name == "archer_tower"][:2]
    mines = [b for b in full if b.name == "gold_mine"][:3]
    parse = [b for b in full if b.name not in ("archer_tower", "gold_mine", "clan_castle")] + towers + mines
    got, most = attack.completeness(parse, 9)
    assert got >= 0.6 * most
    short = {name: (n, cap, defense) for name, n, cap, defense in attack.shortfalls(parse, 9)}
    assert short["archer_tower"] == (2, 6, True) and short["clan_castle"] == (0, 1, True)
    assert short["gold_mine"] == (3, 7, False)
    image = tmp_path / "shot.png"
    image.write_bytes(b"")
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (parse, [0.9] * len(parse), None))
    monkeypatch.setattr(attack.S, "solve", _no_solve)
    assert attack.main([str(image), "--out", str(tmp_path / "o")]) == 2
    out = capsys.readouterr().out
    assert "STOPPED" in out and "archer_tower 2/6" in out and "clan_castle 0/1" in out
    assert "--allow-partial" in out
    with pytest.raises(_Planned):
        attack.main([str(image), "--out", str(tmp_path / "o2"), "--allow-partial"])
    assert "WARNING" in capsys.readouterr().out
    # One kind short (a town hall just upgraded, without its new defense) only warns.
    one = [b for b in full if b.name != "x_bow"]
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (one, [0.9] * len(one), None))
    with pytest.raises(_Planned):
        attack.main([str(image), "--out", str(tmp_path / "o3")])
    out = capsys.readouterr().out
    assert "WARNING" in out and "x_bow 0/" in out and "STOPPED" not in out


def test_attack_script_does_not_trust_a_town_hall_the_parser_has_no_examples_of(tmp_path, capsys,
                                                                                monkeypatch):
    attack = load_script("attack")

    class Key:
        def __init__(self, name, level):
            self.name, self.level = name, level

    class Library:
        keys = {4: [Key("town_hall", 9), Key("town_hall", 10), Key("gold_storage", 12)], 3: [Key("cannon", 13)]}

    assert attack.library_top(Library()) == 10
    assert attack.library_top(object()) is None
    image = tmp_path / "shot.png"
    image.write_bytes(b"")
    monkeypatch.setattr(attack.S, "solve", _no_solve)
    # Read as town hall 14 with examples up to 10: the reading cannot be right.
    th14 = fixture("th14_turtle")
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (th14, [0.9] * len(th14), None, 10))
    assert attack.main([str(image), "--out", str(tmp_path / "o")]) == 2
    out = capsys.readouterr().out
    assert "STOPPED" in out and "up to level 10" in out and "--th" in out
    with pytest.raises(_Planned):     # --th settles it
        attack.main([str(image), "--out", str(tmp_path / "o2"), "--th", "14"])
    assert "STOPPED" not in capsys.readouterr().out
    # Read as the top level itself: a warning, the base may be higher.
    th10 = fixture("th10_turtle")
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (th10, [0.9] * len(th10), None, 10))
    with pytest.raises(_Planned):
        attack.main([str(image), "--out", str(tmp_path / "o3")])
    out = capsys.readouterr().out
    assert "WARNING" in out and "highest the parser has examples of" in out
    # The parser's own guess carries the level too (no town hall sprite seen).

    class Guess:
        level, library_top = 12, 10

        def text(self):
            return "TH12"

    th12 = fixture("th12_turtle")
    monkeypatch.setattr(attack, "parse_screenshot", lambda args, out: (th12, [0.9] * len(th12), Guess()))
    assert attack.main([str(image), "--out", str(tmp_path / "o4")]) == 2
    assert "up to level 10" in capsys.readouterr().out
    # A layout file is not a parse: nothing to doubt.
    with pytest.raises(_Planned):
        attack.main(["--layout", str(SCRIPTS.parent / "bases" / "th14_turtle.json"), "--out", str(tmp_path / "o5")])


def test_the_full_army_is_left_out_from_town_hall_13():
    assert dict(S.army_candidates(12)).get("full") == S.full_army(12)
    for th in (13, 14, 15, 16):
        labels = [label for label, _ in S.army_candidates(th)]
        assert "full" not in labels and "edrag" in labels


def test_the_army_reaching_the_castle_is_noted_and_a_poison_goes_there():
    layout = fixture("th14_corner")
    castle = next(p for p in layout if p.name == S.CASTLE)
    size = stats.building(castle.name, castle.level).size
    cx, cy = castle.x + size / 2, castle.y + size / 2
    army = {"balloon": 2, "poison_spell": 1}
    levels = S.default_levels(14, army)
    sim = S._Sim(layout, army, levels)
    # A balloon dropped beside the castle reaches it at once; one dropped on
    # the far side of the map later or never.
    near = ((0, "balloon", round(cx - 6.0, 1), round(cy, 1)),)
    far = ((0, "balloon", 42.5, 42.5),)
    o_near, o_far = sim.run((near, (S.Scenario(None, 0),), False))[0], sim.run((far, (S.Scenario(None, 0),), False))[0]
    assert o_near.castle_at is not None and o_near.castle_at <= 10
    assert o_far.castle_at is None or o_far.castle_at > o_near.castle_at
    # The change puts the poison on the castle at that moment or a little after.
    world = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(world, army)
    assert tiles.poisons == ["poison_spell"] and tiles.castle == (cx, cy)
    groups = [S.Group("balloon", 2, 2.0, 2.0, 2.0, 2.0, 30, 1),
              S.Group("poison_spell", 1, 20.0, 20.0, 20.0, 20.0, 400, 1)]
    for k in range(10):
        out = S._castle_poison(groups, tiles, np.random.default_rng(k), castle_at=55)
        poison = [g for g in out if g.troop == "poison_spell"]
        assert len(poison) == 1 and 30 + 55 <= poison[0].tick <= 30 + 55 + 40
        assert abs(poison[0].ax - cx) < 6 and abs(poison[0].ay - cy) < 6
        assert [g for g in out if g.troop == "balloon"] == groups[:1]
    # Without a poison nothing changes; the air army brings one from town hall 13.
    assert S._castle_poison(groups[:1], tiles, np.random.default_rng(0), 55) == groups[:1]
    assert dict(S.army_candidates(13))["air"].get("poison_spell") == 1
    assert "poison_spell" not in dict(S.army_candidates(12))["air"]


def test_generated_scenarios_place_traps_and_teslas_like_the_generators():
    from clashrl import layouts as L
    layout = fixture("th13_corner")
    picks = [np.random.default_rng([s, 4243]).random() < S.GENERATOR_HIDDEN for s in range(40)]
    assert 10 < sum(picks) < 30
    s = picks.index(True)
    assert S.sample_hidden(layout, s, 13) == L.sample_hidden(
        S.strip_hidden(layout), 13, np.random.default_rng([s, 7933]))
    sim = S._Sim(layout)
    for seed in (picks.index(False), 7):
        got = sim.layout_for(S.Scenario(seed, 0, seed, None, None, 1))
        seen = S.strip_hidden(S.strip_traps(layout))
        want = S.sample_traps(L.sample_hidden(seen, 13, np.random.default_rng([seed, 7933])), seed, 13,
                              generated=True)
        assert got == want
        assert L.validate_layout(got, 13) == []
    plan = random_plan(fixture("th7_turtle"), seed=2)
    r = S.robustness(fixture("th7_turtle"), plan, 2, random_traps=True, random_hidden=True, generated=True)
    assert (r["traps"], r["hidden"]) == ("generated", "generated")


def test_town_hall_17_armies_use_the_meteor_golem_sky_wagon_and_heroic_spell():
    armies = dict(S.army_candidates(17))
    for label, army in armies.items():
        assert stats.army_problems(army, 17) == [], label
    meteor = armies["meteor"]
    assert meteor.get("meteor_golem", 0) >= 3 and meteor.get("heroic_spell") == 1
    assert meteor.get("druid", 0) >= 1 and meteor.get("wall_wrecker") == 1
    # The bowler-witch army keeps its bowlers.
    assert armies["bowitch"].get("bowler", 0) > 0 and "meteor_golem" not in armies["bowitch"]
    for label in ("titan", "roots", "queen"):
        assert armies[label].get("heroic_spell") == 1, label
    # The second siege machine of the defenses' kind is the sky wagon; a
    # first one stays the stone slammer.
    assert armies["edrag"].get("sky_wagon") == 1 and armies["edrag"].get("battle_blimp") == 1
    assert armies["edrag_loon"].get("stone_slammer") == 1 and "sky_wagon" not in armies["edrag_loon"]
    # Nothing of this before town hall 17.
    for label, army in S.army_candidates(16):
        assert not {"meteor_golem", "sky_wagon", "heroic_spell"} & set(army), label


def test_a_race_keeps_every_run_and_finds_the_better_plan():
    layout = fixture("th5_turtle")
    army = S.full_army(5)
    tr = S._Try("full", army, S.default_levels(5, army))
    with S._Evaluator(layout, 1) as ev:
        tiles = S._Tiles(S.new_world(layout, army, tr.levels, 0), army)
        race = S._Race(ev, lambda i: S.Scenario(None, i), lambda _: tiles, np.random.default_rng(0),
                       first=100)
        w = S.new_world(layout, army, tr.levels, 0)
        openers = S._openers(army, tr.levels, tiles, w, np.random.default_rng(0))[:4]
        race.families = {0: race.enter(tr, openers)}
        assert len(race.families[0]) == 4 and not race.enter(tr, openers)     # each plan once
        race.play(race.families[0], race.block(3))
        assert [p.on for p in race.families[0]] == [[100, 101, 102]] * 4 and race.evals == 12
        assert [p.rate for p in race.ranked()] == sorted((p.rate for p in race.ranked()), reverse=True)
        start = race.ranked()[0]
        best = race.run(60.0, max_evals=80)
        assert race.evals <= 80 and best.rate >= start.rate
        for p in race.ranked():
            assert len(p.on) == len(set(p.on)) == len(p.outs) and p.wins <= len(p.outs)


def test_a_plans_rate_holds_back_a_lucky_start():
    win = S.Outcome(3, 1.0, 100.0, 1.0)
    miss = S.Outcome(2, 0.95, 180.0, 0.95)
    rout = S.Outcome(1, 0.5, 180.0, 0.5)
    assert S._worth(win) == 1.0 > S._worth(miss) > S._worth(rout) > 0.0
    few = S._Plan(None, [], (), 0.5, outs=[win] * 5)
    many = S._Plan(None, [], (), 0.5, outs=[win] * 57 + [rout] * 3)
    assert few.wins / 5 > many.wins / 60 and few.rate < many.rate


def test_an_army_is_judged_by_attacks_not_by_the_clock():
    # Every army's first look is as many simulated attacks, slow or fast.
    layout = fixture("th9_turtle")
    plan = S.solve(layout, method="search", workers=2, choose_army=True, army_s=30, budget_s=60,
                   refine_s=2.0, check_seeds=0, pick_seeds=0)
    looks = {}
    for a in plan["solver"]["attempts"]:
        if a["method"] == "search":
            looks.setdefault(a["army"], a["attacks_simulated"])
    assert len(looks) > 3 and set(looks.values()) == {S.LOOK_EVALS}


def test_two_front_openers_send_the_main_troops_from_another_side():
    layout = fixture("th13_turtle")
    army = dict(S.army_candidates(13))["edrag"]
    levels = S.default_levels(13, army)
    w = S.new_world(layout, army, levels, 0)
    tiles = S._Tiles(w, army)
    cx, cy = tiles.center

    def side(groups, names):
        """The direction of the drops of `names`, seen from the middle."""
        at = [(g.ax + g.bx - 2 * cx, g.ay + g.by - 2 * cy) for g in groups
              if g.troop in names and g.ability is None]
        return np.arctan2(sum(y for _, y in at), sum(x for x, _ in at))

    apart = []
    for groups in S._openers(army, levels, tiles, w, np.random.default_rng(0)):
        d = side(groups, {"electro_dragon"}) - side(groups, {n for n in army if stats.is_hero(n)})
        apart.append(abs((d + np.pi) % (2 * np.pi) - np.pi))
    # Most openers keep the army together; sixteen send it from two sides.
    assert sum(a < 0.4 for a in apart) >= 24
    assert sum(0.9 < a < 2.2 for a in apart) >= 14


def test_big_ground_armies_bring_an_apprentice_warden():
    assert all("apprentice_warden" not in a for th in (10, 12) for _, a in S.army_candidates(th))
    for th in (13, 15, 17, 19):
        cands = dict(S.army_candidates(th))
        for label in ("ground", "queen", "bowitch", "yeti", "titan", "roots", "meteor"):
            if label in cands:
                assert cands[label].get("apprentice_warden", 0) >= 1, (th, label)
                assert stats.army_problems(cands[label], th) == []
        assert "apprentice_warden" not in cands["edrag"]
    assert dict(S.army_candidates(19))["meteor"]["apprentice_warden"] == 3


def test_refining_gets_longer_from_town_hall_13():
    assert [S.refine_time(th) for th in (None, 9, 12)] == [S.REFINE_S] * 3
    assert S.refine_time(13) == S.refine_time(14) == S.refine_time(19) == S.REFINE_LONG_S > S.REFINE_S


def test_what_a_parse_missed_is_put_back_within_the_caps():
    from clashrl.layouts import building_caps, validate_layout
    full = fixture("th13_corner")
    assert S.missing_caps(full, 13) == {} or all(
        sum(p.name == name for p in full) < building_caps(13)[name] for name in S.missing_caps(full, 13))
    gone = {i for i, p in enumerate(full) if p.name in ("cannon", "army_camp", "x_bow")}
    parse = [p for i, p in enumerate(full) if i not in gone]
    lacks = S.missing_caps(parse, 13)
    for name in ("cannon", "army_camp", "x_bow"):
        assert lacks[name][0] >= sum(p.name == name for p in full)
    assert "wall" not in lacks and "hidden_tesla" not in lacks and "giant_bomb" not in lacks
    # Found ones say the level.
    assert lacks["army_camp"][1] == max(p.level for p in full if p.name == "army_camp")
    counts = []
    for seed in range(12):
        got = S.sample_missing(parse, seed, 13)
        assert got == S.sample_missing(parse, seed, 13)
        assert validate_layout(got, 13) == []
        added = [p for p in got if p not in parse]
        assert {p.name for p in added} <= set(lacks)
        # What the parse has is all still there, but for walls, traps and
        # hidden buildings where a piece went.
        def solid(layout):
            return [p for p in layout if p.name != "wall" and not stats.building(p.name, p.level).is_trap
                    and not stats.building(p.name, p.level).hidden]
        assert solid(parse) == [p for p in solid(got) if p not in added]
        counts.append(len(added))
    expected = S.MISSING_SHARE * sum(n for n, _ in lacks.values())
    assert 0.6 * expected < sum(counts) / len(counts) < 1.4 * expected
    assert S.sample_missing(full, 1, 13, share=0.0) == full


def test_solve_tunes_against_missed_buildings_only_when_asked():
    layout = [p for p in fixture("th5_turtle") if p.name != "cannon"]
    plan = S.solve(layout, S.full_army(5), budget_s=2, refine_s=2, check_seeds=2, workers=1,
                   max_evals=30, missing_pieces=True)
    info = plan["solver"]
    assert info["missing_pieces"] and info["robustness_missing"]["missing"] == "random"
    assert info["robustness_everything"]["missing"] == "random"
    assert info["refine"] is None or info["refine"]["missing_seeds"] is not None
    plain = S.solve(layout, S.full_army(5), budget_s=2, refine_s=0, check_seeds=2, workers=1, max_evals=30)
    assert not plain["solver"]["missing_pieces"] and plain["solver"]["robustness_missing"] is None
    # A replay with missing pieces is one on the base with them put back.
    r = S.robustness(layout, plan, 2, missing=True, first_seed=5)
    want = [S.replay_plan(S.sample_missing(layout, s), plan, sim_seed=s, strict=False).stars for s in (5, 6)]
    assert r["stars"] == want


def test_attack_script_tunes_against_missed_buildings_from_a_screenshot_only(tmp_path, capsys):
    attack = load_script("attack")
    layout = [p for p in fixture("th5_turtle") if p.name != "cannon"]
    from clashrl.basegen import save_layout
    save_layout(layout, tmp_path / "parse.json")
    args = ["--layout", str(tmp_path / "parse.json"), "--army", "full", "--budget-minutes", "0.05",
            "--refine-seconds", "1", "--check-seeds", "2", "--workers", "1"]
    assert attack.main(args + ["--out", str(tmp_path / "a")]) == 0
    assert "may have missed" not in capsys.readouterr().out
    assert attack.main(args + ["--out", str(tmp_path / "b"), "--missing", "on"]) == 0
    out = capsys.readouterr().out
    assert "the parse may have missed buildings" in out and "cannon" in out
    assert "buildings the parse may have missed put back at random" in out


def test_restarts_keep_the_plan_that_holds_up_in_new_scenarios(monkeypatch):
    monkeypatch.setattr(S, "SELECT", (8, 8))
    layout = fixture("th3_turtle")
    plan = S.solve(layout, method="search", budget_s=4, refine_s=2, workers=1, restarts=2, check_seeds=2,
                   hidden_traps=True, pick_plans=2, pick_seeds=2)
    info = plan["solver"]
    r = info["restarts"]
    assert r["plans"] == 2 and len(r["three_star_on"]) == 2 and r["scenarios"] in (S.SELECT[0], sum(S.SELECT))
    assert r["three_star_on"][r["chosen"]] == max(r["three_star_on"])
    assert "restarts" in info["stages"] and info["robustness_everything"]["seeds"] == 2
    assert "finish" not in info                 # no last stage by default at this town hall
    assert sum(info["stages"].values()) <= info["seconds"] + 0.5
    assert S.result_dict(S.replay_plan(layout, plan, strict=False)) == plan["result"]
    # Repeatable runs (`max_evals`) and PPO stay one solve.
    one = S.solve(layout, method="search", max_evals=3, workers=1, refine_s=0, check_seeds=0, restarts=2)
    assert "restarts" not in one["solver"]


def test_restarts_run_side_by_side_where_the_machine_has_the_cores(monkeypatch):
    # By default one solve below the town hall where refining runs long; from
    # there as many as fit side by side with the workers each has, up to two.
    monkeypatch.setattr(S, "_cores", lambda: 14)
    assert S.restarts_for(12) == 1 and S.restarts_for(None) == 1
    assert S.restarts_for(S.REFINE_LONG_FROM) == S.restarts_for(17) == S.RESTARTS_LONG == 2
    assert S.restarts_for(14, workers=7) == 2 and S.restarts_for(14, workers=8) == 1
    monkeypatch.setattr(S, "_cores", lambda: 4)
    assert S.restarts_for(14) == 1 and S.restarts_for(14, workers=2) == 2 and S.restarts_for(14, workers=1) == 2
    # The last stage is part of a solve from the same town hall on.
    assert S.finish_time(12) == S.finish_time(None) == 0 and S.finish_time(13) == S.finish_time(17) == S.FINISH_S

    # Two restarts with a worker each on two cores: each in a process of its
    # own, and what they say comes back with the restart's number.
    monkeypatch.setattr(S, "_cores", lambda: 2)
    monkeypatch.setattr(S, "SELECT", (8, 8))
    layout, said = fixture("th3_turtle"), []
    plan = S.solve(layout, method="search", budget_s=3, refine_s=1, workers=1, restarts=2, check_seeds=0,
                   hidden_traps=True, pick_plans=2, pick_seeds=2, log=said.append)
    r = plan["solver"]["restarts"]
    assert r["side_by_side"] == 2 and r["plans"] == 2 and len(r["seconds"]) == 2
    assert any(line.startswith("[1] ") for line in said) and any(line.startswith("[2] ") for line in said)
    assert S.result_dict(S.replay_plan(layout, plan, strict=False)) == plan["result"]


def _restart_kw(**more) -> dict:
    """What `solve` hands `_restarted`, for a quick solve of a small base."""
    kw = dict(army=None, troop_level=None, method="search", budget_s=3, sim_seed=0, workers=1, seed=0,
              init=None, device="auto", refine_s=1, refine_seeds=6, hidden_traps=True, hidden_teslas=False,
              unknown_castle=False, tap_error=True, choose_army=False, army_s=S.ARMY_S, castle_troops="auto",
              pick_plans=3, pick_seeds=3, missing_pieces=False, cleanup=False, log=None)
    kw.update(more)
    return kw


def test_a_restart_that_fails_says_which_one():
    with pytest.raises(RuntimeError, match="restart [12] of 2: ValueError: unknown method"):
        S._solves(fixture("th3_turtle"), 2, _restart_kw(method="nope"), 2)


def test_the_choice_between_restarts_drops_a_plan_that_is_far_behind(monkeypatch):
    monkeypatch.setattr(S, "SELECT", (10, 6))
    layout = fixture("th5_turtle")
    kw = _restart_kw()
    (good, keep), = S._solves(layout, 1, kw, 1)
    # The same plan with most of its drops left out does not 3-star.
    bad = dict(good, deploys=good["deploys"][:2], abilities=[])
    with S._Evaluator(layout, 1) as ev:
        best, won, seen = S._select(layout, [bad, good, good], kw, ev)
    assert best == 1 and seen == 16                      # two alike went on to the second round
    assert won[1] == won[2] > won[0] and won[0] <= 10
    with S._Evaluator(layout, 1) as ev:
        assert S._select(layout, [good, bad], kw, ev)[::2] == (0, 10)    # no second round for one plan


def test_the_last_stage_races_the_plans_the_restarts_ended_with():
    layout = fixture("th3_turtle")
    kw = _restart_kw()
    (plan, keep), (other, keep2) = S._solves(layout, 2, kw, 1)
    first = keep["plans"][0]
    assert tuple(S._plan_events(plan)) == first["events"] and first["label"] == plan["solver"]["army"]
    assert all(p["runs"] > 0 and 0 <= p["rate"] <= 1 for p in keep["plans"])
    assert "finish" not in plan["solver"]
    better, kept = S._finish(layout, [keep["plans"]], kw, 2.0)
    info = better["solver"]
    # The army as it was, scenarios of its own, and the plan it started from in the pick.
    assert better["army"] == plan["army"] and better["troop_level"] == plan["troop_level"]
    assert info["army"] == plan["solver"]["army"] and info["cleanup"] and not info["attempts"]
    assert min(info["refine"]["sim_seeds"]) >= S.FINISH_ATTEMPT * S.ATTEMPT_SPAN
    assert kept["family"] == 0 and first["events"] in [p["events"] for p in kept["plans"]]
    assert S.result_dict(S.replay_plan(layout, better, strict=False)) == better["result"]
    # Two solves' plans: a family each, and the plan it ends with says whose it was.
    better, kept = S._finish(layout, [keep["plans"], keep2["plans"]], kw, 2.0)
    assert kept["family"] in (0, 1)
    assert [keep, keep2][kept["family"]]["plans"][0]["events"] in [p["events"] for p in kept["plans"]]
    assert S.result_dict(S.replay_plan(layout, better, strict=False)) == better["result"]


def test_an_army_that_dropped_out_close_gets_a_second_chance_in_the_last_stage():
    def keep(label, rate, other=None, other_rate=0.0):
        out = {"plans": [{"label": label, "rate": rate}]}
        return {**out, "other": [{"label": other, "rate": other_rate}]} if other else out

    # Both solves of a town hall 16 base ended on a queen walk; the electro
    # dragons had dropped out level with it.
    queens = [keep("queen", 0.58, "yeti", 0.45), keep("queen +1", 0.73, "edrag +1", 0.70)]
    assert S._other_army(queens) == (1, queens[1]["other"])
    # Not when their plans are reliable already, when it was far behind, when the solves ended on two armies (the last
    # stage has both), or when there is one solve or nothing dropped out.
    assert S._other_army([keep("edrag +2", 0.91, "queen", 0.88), keep("edrag", 0.80, "queen", 0.80)]) is None
    assert S._other_army([keep("queen", 0.75, "edrag", 0.55), keep("queen", 0.70, "yeti", 0.59)]) is None
    assert S._other_army([keep("edrag", 0.70, "queen", 0.70), keep("queen", 0.70, "edrag", 0.70)]) is None
    assert S._other_army(queens[1:]) is None and S._other_army([{}, queens[1]]) is None
    assert S._other_army([keep("queen", 0.6), keep("queen", 0.6)]) is None


def test_the_last_stage_says_which_army_it_took_in(monkeypatch):
    # Two solves that ended on a plan that cannot win, and an army that dropped
    # out of one of them with plans that do: the last stage takes it in, keeps
    # it and reports it with its own army.
    layout, said = fixture("th3_turtle"), []
    kw = _restart_kw(log=said.append)
    (plan, keep), = S._solves(layout, 1, _restart_kw(), 1)
    weak = [{**p, "groups": p["groups"][:1], "events": p["events"][:1], "label": "weak", "rate": 0.5}
            for p in keep["plans"][:1]]
    strong = [{**p, "label": "strong +1", "rate": 0.45} for p in keep["plans"]]
    solved = [(json.loads(json.dumps(plan)), {"plans": weak}),
              (json.loads(json.dumps(plan)), {"plans": weak, "other": strong})]
    for p, _ in solved:
        p["solver"]["army"] = "weak"
    monkeypatch.setattr(S, "_solves", lambda *a: solved)
    monkeypatch.setattr(S, "EXAM", (20, 20))
    monkeypatch.setattr(S, "SURE", 1.01)                         # the stand-in restarts' plans are the good one
    monkeypatch.setattr(S, "_exam", lambda *a: (0, [20] * len(a[1]), 20))
    out = S._restarted(layout, 2, kw, 0, 2.0)
    info = out["solver"]
    assert info["finish"]["other_army"] == "strong +1" and info["finish"]["other_kept"] is True
    assert info["army"] == "strong +1" and info["restarts"]["armies"] == ["weak", "weak"]
    assert info["restarts"]["chosen"] == 1                       # the one it dropped out of
    assert any("is refined alone first" in line for line in said)
    assert S.result_dict(S.replay_plan(layout, out, strict=False)) == out["result"]


def test_a_solve_with_a_last_stage_reports_it(monkeypatch):
    monkeypatch.setattr(S, "EXAM", (10, 10))
    monkeypatch.setattr(S, "SURE", 1.01)        # a last stage whatever the exam says
    layout = fixture("th3_turtle")
    one = S.solve(layout, method="search", budget_s=2, refine_s=1, workers=1, restarts=1, check_seeds=2,
                  hidden_traps=True, tap_error=True, pick_plans=3, pick_seeds=3, finish_s=1)
    info = one["solver"]
    f = info["finish"]
    assert f["attacks_simulated"] > 0 and isinstance(f["changed"], bool) and f["scenarios"] > 0
    assert list(info["stages"]) == ["start", "search", "refine", "pick", "finish", "checks"]
    assert "restarts" not in info and info["robustness_everything"]["seeds"] == 2
    assert sum(info["stages"].values()) <= info["seconds"] + 0.5
    assert info["solved"] == (one["result"]["stars"] == 3)
    assert S.result_dict(S.replay_plan(layout, one, strict=False)) == one["result"]
    # With restarts the last stage chooses between them: no other choice is made.
    two = S.solve(layout, method="search", budget_s=2, refine_s=1, workers=1, restarts=2, check_seeds=0,
                  hidden_traps=True, tap_error=True, pick_plans=3, pick_seeds=3, finish_s=1)
    info = two["solver"]
    r = info["restarts"]
    assert info["finish"]["attacks_simulated"] > 0 and info["finish"]["workers"] >= 1
    assert r["plans"] == 2 and r["chosen"] in (0, 1) and r["three_star_on"] is None
    assert list(info["stages"]) == ["solves", "finish", "checks"]
    assert S.result_dict(S.replay_plan(layout, two, strict=False)) == two["result"]


def test_there_is_no_last_stage_when_a_restarts_plan_passes_the_exam(monkeypatch):
    layout, said = fixture("th3_turtle"), []
    solved = S._solves(layout, 2, _restart_kw(), 1)
    was = [json.loads(json.dumps(p["deploys"])) for p, _ in solved]
    monkeypatch.setattr(S, "_solves", lambda *a: solved)
    monkeypatch.setattr(S, "_finish", lambda *a, **k: pytest.fail("a last stage"))
    asked = []

    def exam(layout, plans, kw, at, counts=None):
        asked.append((len(plans), at))
        return 1, [150, 194], 200
    monkeypatch.setattr(S, "_exam", exam)
    out = S._restarted(layout, 2, _restart_kw(log=said.append), 0, 2.0, 100.0)
    info = out["solver"]
    assert asked == [(2, S.EXAM_FROM)] and out["deploys"] == was[1]
    assert "finish" not in info and "going_on" not in info
    assert info["restarts"]["three_star_on"] == [150, 194] and info["restarts"]["chosen"] == 1
    assert list(info["stages"]) == ["solves", "restarts", "checks"]
    assert any("no last stage" in line for line in said)


def test_the_last_stages_plan_has_to_do_as_well_as_the_one_it_started_from(monkeypatch):
    layout = fixture("th3_turtle")
    solved = S._solves(layout, 2, _restart_kw(), 1)
    was = json.loads(json.dumps(solved[1][0]["deploys"]))
    new = {**json.loads(json.dumps(solved[0][0])), "deploys": solved[0][0]["deploys"][:1]}
    monkeypatch.setattr(S, "_solves", lambda *a: solved)
    monkeypatch.setattr(S, "_finish", lambda *a, **k: (new, {"family": 0, "plans": solved[0][1]["plans"]}))
    exams = iter([(1, [100, 180], 200), (1, [150, 170], 200)])
    monkeypatch.setattr(S, "_exam", lambda *a: next(exams))
    out = S._restarted(layout, 2, _restart_kw(), 0, 2.0)
    f = out["solver"]["finish"]
    assert out["deploys"] == was and out["solver"]["restarts"]["chosen"] == 1
    assert f["changed"] is False and f["exam"] == {"three_star_on": [150, 170], "scenarios": 200}
    assert "going_on" not in out["solver"]      # no cap was given


def test_the_armies_left_to_refine_are_the_best_of_each_not_tried_yet():
    def ps(label, rate):
        return [{"label": label, "rate": rate}]
    keeps = [{"plans": ps("yeti +2", 0.8), "dropped": [ps("queen", 0.6), ps("edrag", 0.3)]},
             {"plans": ps("titan", 0.7), "dropped": [ps("queen +1", 0.65), ps("yeti", 0.5)]}, {}]
    assert [p[0]["label"] for p in S._armies_left(keeps, {"yeti"})] == ["titan", "queen +1", "edrag"]
    assert S._armies_left(keeps, {"yeti", "titan", "queen", "edrag"}) == []


def test_a_solve_goes_on_until_its_plan_is_reliable_or_the_time_is_up(monkeypatch):
    def ps(label, rate):
        return [{"label": label, "rate": rate}]

    def made(label):
        return {"solver": {"army": label, "refine": {"attacks_simulated": 1000}}}
    keeps = [{"plans": ps("yeti", 0.8), "dropped": [ps("queen", 0.6), ps("edrag", 0.5)]}]
    started, at, said = [], [], []

    def finish(layout, starts, kw, seconds, attempt):
        assert len(starts) == 1 and seconds == S.ROUND_S and attempt > S.FINISH_ATTEMPT + 1
        started.append((starts[0][0]["label"], attempt, kw["seed"]))
        return made(starts[0][0]["label"]), {"plans": starts[0]}
    monkeypatch.setattr(S, "_finish", finish)

    def exams(*results):
        left = iter(results)

        def exam(layout, plans, kw, first, counts=None):
            at.append(first)
            best, won, n = next(left)
            assert len(plans) == len(won)
            return best, won, n
        monkeypatch.setattr(S, "_exam", exam)

    kw, plan = _restart_kw(log=said.append), made("yeti")
    # Reliable as it is: nothing more is done.
    exams()
    out, report = S._persist(None, plan, ps("yeti", 0.8), keeps, kw, S._now() + 1e6, 7, (190, 200))
    assert out is plan and report["reliable"] and report["rounds"] == [] and not started
    # The queen does worse; the electro dragons win, and are asked again in
    # new scenarios before that counts: not reliable, and no army is left, so
    # they are refined further.
    exams((0, [180, 170], 200), (1, [180, 199], 200), (0, [180], 200), (1, [180, 198], 200), (0, [196], 200))
    out, report = S._persist(None, plan, ps("yeti", 0.8), keeps, kw, S._now() + 1e6, 0, (170, 200))
    assert [label for label, *_ in started] == ["queen", "edrag", "edrag"]
    assert len({a for _, a, _ in started}) == len({seed for *_, seed in started}) == 3
    assert [(r["army"], r["further"], r["kept"]) for r in report["rounds"]] == [
        ("queen", False, False), ("edrag", False, True), ("edrag", True, True)]
    assert out["solver"]["army"] == "edrag" and report["reliable"]
    assert (report["three_star_on"], report["scenarios"]) == (196, 200)     # the last exam's alone
    assert at == [0, 200, 400, 600, 800]                                    # never the same scenarios twice
    assert report["attacks_simulated"] == 3 * 1000 + 8 * 200
    # An army that had its second chance is not taken again, and no round is
    # started that would not fit in the time.
    started.clear()
    exams((1, [180, 199], 200), (0, [196], 200))
    S._persist(None, plan, ps("yeti", 0.8), keeps, kw, S._now() + 1.5 * S.ROUND_S, 0, (170, 200), ["queen"])
    assert started[0][0] == "edrag"
    started.clear()
    exams()
    out, report = S._persist(None, plan, ps("yeti", 0.8), keeps, kw, S._now() + 0.5 * S.ROUND_S, 0, (170, 200))
    assert out is plan and not started and not report["reliable"] and "the time is up" in said[-1]


def test_a_solve_goes_on_by_default_only_where_refining_runs_long():
    assert S.cap_time(12) == S.cap_time(None) == 0 and S.cap_time(S.REFINE_LONG_FROM) == S.cap_time(19) == S.CAP_S


def test_a_solve_that_went_on_replays_as_it_says(monkeypatch):
    monkeypatch.setattr(S, "EXAM", (10, 10))
    monkeypatch.setattr(S, "SURE", 1.01)
    monkeypatch.setattr(S, "RELIABLE", 1.01)    # never good enough
    monkeypatch.setattr(S, "ROUND_S", 1.0)
    layout = fixture("th3_turtle")
    plan = S.solve(layout, method="search", budget_s=2, refine_s=1, workers=1, restarts=1, check_seeds=2,
                   hidden_traps=True, tap_error=True, pick_plans=3, pick_seeds=3, finish_s=1, cap_s=8)
    info = plan["solver"]
    g = info["going_on"]
    assert g["rounds"] and all(r["further"] for r in g["rounds"]) and not g["reliable"]
    assert list(info["stages"]) == ["start", "search", "refine", "pick", "finish", "going on", "checks"]
    assert sum(info["stages"].values()) <= info["seconds"] + 0.5
    assert S.result_dict(S.replay_plan(layout, plan, strict=False)) == plan["result"]
    load_script("solve").print_solver(info)


def test_a_cleanup_drop_goes_next_to_what_still_stands():
    layout = fixture("th5_turtle")
    army, levels = defaults(layout)
    troop = next(n for n in army if not stats.is_spell(n) and stats.troop(n).targets != "defenses")
    w = S.new_world(layout, army, levels, 0)
    # Everything down but the buildings of one corner.
    scored = [b for b in w.buildings if not b.is_wall and not b.stats.is_trap and b.stats.hp > 0]
    corner = min(scored, key=lambda b: b.x + b.y)
    keep = {b.id for b in scored if abs(b.x - corner.x) + abs(b.y - corner.y) <= 6}
    for b in scored:
        if b.id not in keep:
            b.hp = 0.0
    x, y = S.cleanup_spot(w, troop)
    assert w.can_deploy(troop, x, y)
    near = min(math.hypot(x - (b.x + b.stats.size / 2), y - (b.y + b.stats.size / 2))
               for b in scored if b.id in keep)
    far = min(math.hypot(x - (b.x + b.stats.size / 2), y - (b.y + b.stats.size / 2))
              for b in scored if b.id not in keep)
    assert near < far
    assert S.cleanup_spot(w, spells_in(army)[0]) is None if spells_in(army) else True


def test_cleanup_drops_round_trip_through_plans_groups_and_replays():
    layout = fixture("th5_turtle")
    army, levels = defaults(layout)
    tiles = S._Tiles(S.new_world(layout, army, levels, 0), army)
    groups = S._random_groups(army, tiles, np.random.default_rng(3))
    troop = next(g.troop for g in groups if g.ability is None and not tiles.zone[g.troop].free and g.n > 1)
    i = next(i for i, g in enumerate(groups) if g.troop == troop and g.ability is None and g.n > 1)
    groups[i] = S.replace(groups[i], n=groups[i].n - 1)
    groups.append(S.Group(troop, 1, 0.0, 0.0, 0.0, 0.0, 400, 1, cleanup=True))
    events = S._decode(groups, tiles)
    assert sum(e[2] == S.CLEANUP for e in events) == 1
    plan = S.plan_from_events(army, levels, 0, events)
    clean = [d for d in plan["deploys"] if d.get("cleanup")]
    assert clean == [{"t": clean[0]["t"], "troop": troop, "cleanup": True}] and "x" not in clean[0]
    assert S._plan_events(json.loads(json.dumps(plan))) == list(S._plan_events(plan))
    assert S._decode(S._groups_from_events(S._plan_events(plan)), tiles) == tuple(S._plan_events(plan))
    assert any("still standing" in line for line in S.describe_plan(plan))
    # A tap error moves the drop from wherever it goes, not to a fixed point.
    jittered = [e for e in S.jitter(S._plan_events(plan), 5) if e[2] == S.CLEANUP]
    assert len(jittered) == 1 and len(jittered[0][3]) == 2 and max(map(abs, jittered[0][3])) <= S.TAP_TILES
    res = S.replay_plan(layout, plan, strict=True)
    w = S.new_world(layout, army, levels, 0)
    S._play(w, S._plan_events(plan))
    if w.time > clean[0]["t"] + 0.5:
        assert w.army_left.get(troop, 0) == 0     # the held-back one went in too
    rec = S.record_plan(layout, plan)
    assert rec["result"]["stars"] == res.stars and rec["result"]["destruction"] == res.destruction


def test_mutations_hold_troops_back_for_a_cleanup_and_release_them():
    layout = fixture("th5_turtle")
    army, levels = defaults(layout)
    tiles = S._Tiles(S.new_world(layout, army, levels, 0), army)
    groups = S._random_groups(army, tiles, np.random.default_rng(1))
    rng = np.random.default_rng(0)

    def counts(gs):
        out = {}
        for g in gs:
            if g.ability is None:
                out[g.troop] = out.get(g.troop, 0) + g.n
        return out

    seen_reserve = seen_release = False
    for _ in range(400):
        kid = S._mutate(groups, tiles, rng, reserve=True)
        assert counts(kid) == counts(groups)
        clean = [g for g in kid if g.cleanup]
        assert all(not stats.is_spell(g.troop) and not stats.is_hero(g.troop) for g in clean)
        if clean and not any(g.cleanup for g in groups):
            seen_reserve = True
            groups = kid
        elif any(g.cleanup for g in groups) and not clean:
            seen_release = True
            groups = kid
    assert seen_reserve and seen_release


def test_refining_starts_with_some_plans_holding_troops_back():
    layout = fixture("th5_turtle")
    army, levels = defaults(layout)
    tiles = S._Tiles(S.new_world(layout, army, levels, 0), army)
    rng = np.random.default_rng(2)
    groups = S._openers(army, levels, tiles, S.new_world(layout, army, levels, 0), rng)[0]
    out = S._with_cleanup(groups, tiles, rng)
    clean = [g for g in out if g.cleanup]
    assert len(clean) == 1 and not stats.is_hero(clean[0].troop) and not tiles.zone[clean[0].troop].free
    total = lambda gs, name: sum(g.n for g in gs if g.troop == name and g.ability is None)
    assert all(total(out, n) == total(groups, n) for n in army)
    start = min(g.tick for g in groups if g.ability is None)
    assert 400 <= clean[0].tick - start <= 600
    assert S._with_cleanup(out, tiles, rng) is None
    plan = S.plan_from_events(army, levels, 0, S._decode(out, tiles))
    assert sum(bool(d.get("cleanup")) for d in plan["deploys"]) == clean[0].n


def test_mutations_hold_nothing_back_unless_asked():
    layout = fixture("th5_turtle")
    army, levels = defaults(layout)
    tiles = S._Tiles(S.new_world(layout, army, levels, 0), army)
    groups = S._random_groups(army, tiles, np.random.default_rng(1))
    rng = np.random.default_rng(0)
    for _ in range(300):
        groups = S._mutate(groups, tiles, rng)
        assert not any(g.cleanup for g in groups)


def test_a_solve_with_cleanup_drops_replays_as_it_says():
    layout = base(2, seed=1)
    plan = S.solve(layout, method="search", max_evals=40, workers=1, refine_s=1.0, refine_seeds=2,
                   check_seeds=0, cleanup=True)
    assert plan["solver"]["cleanup"] is True
    assert S.result_dict(S.replay_plan(layout, plan, strict=True)) == plan["result"]
    json.dumps(plan)
