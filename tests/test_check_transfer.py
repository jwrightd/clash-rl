"""scripts/check_transfer.py: a plan made on one reading of a base, tried on another."""

import json
from dataclasses import replace

import numpy as np

from clashrl import solve as S
from clashrl.basegen import generate_base, save_layout
from clashrl.world import Placement
from test_solve import load_script, random_plan

T = load_script("check_transfer")


def small_base() -> list[Placement]:
    return [Placement("town_hall", 20, 20, 5), Placement("cannon", 10, 10, 5), Placement("cannon", 30, 10, 5),
            Placement("archer_tower", 10, 30, 5), Placement("gold_mine", 30, 30, 5),
            *(Placement("wall", x, 16, 4) for x in range(5, 12)), Placement("bomb", 25, 25, 2)]


def test_differences_name_what_was_moved_missed_invented_and_misread():
    true = small_base()
    parsed = [p for p in true if p.name not in ("archer_tower", "bomb")]          # one missed; a trap is no matter
    parsed[1] = replace(parsed[1], x=11)                                           # one tile off
    parsed[2] = replace(parsed[2], level=4)
    parsed.remove(next(p for p in parsed if p.name == "gold_mine"))
    parsed.append(Placement("elixir_collector", 30, 30, 5))                        # misread
    parsed.append(Placement("wizard_tower", 35, 35, 2))                            # not there
    parsed = [p for p in parsed if (p.name, p.x) != ("wall", 8)] + [Placement("wall", 40, 40, 4)]
    texts = sorted(d.text() for d in T.differences(parsed, true))
    assert texts == sorted([
        "archer_tower 5 at (10, 30) missed",
        "cannon 5 at (11, 10), really at (10, 10)",
        "cannon 4 at (30, 10), really level 5",
        "elixir_collector 5 at (30, 30), really gold_mine 5 at (30, 30)",
        "wizard_tower 2 at (35, 35), nothing there",
        "1 wall that is not there; 1 wall missed"])
    assert T.differences(true, true) == []


def test_putting_every_difference_right_gives_the_true_base():
    true = small_base()
    parsed = [replace(p, x=p.x + 1) if p.name == "archer_tower" else p for p in true if p.name != "cannon"]
    # A wall read where the archer tower really stands goes with the tower.
    parsed.append(Placement("wall", 10, 31, 4))
    diffs = T.differences(parsed, true)
    assert any({p.name for p in d.parsed} == {"wall", "archer_tower"} for d in diffs)
    fixed, spoiled = parsed, true
    for d in diffs:
        fixed = T.apply(fixed, d.parsed, d.true)
        spoiled = T.apply(spoiled, d.true, d.parsed)

    def seen(layout):
        return {(p.name, p.x, p.y, p.level) for p in T.visible(layout)}
    assert seen(fixed) == seen(true) and seen(spoiled) == seen(parsed)


def test_the_check_on_the_same_base_is_the_solvers_own(tmp_path, capsys):
    layout = generate_base(7, np.random.default_rng(3))
    plan = random_plan(layout)
    S.save_plan(plan, tmp_path / "plan.json")
    save_layout(layout, tmp_path / "layout.json")
    # The true base as a screenshot label.
    (tmp_path / "label.json").write_text(json.dumps({"image": "x.jpg", "corners": {}, "layout": [
        {"name": p.name, "x": p.x, "y": p.y, "level": p.level} for p in layout]}))
    assert T.main([str(tmp_path / "plan.json"), "--true", str(tmp_path / "label.json"), "--seeds", "4",
                   "--workers", "1", "--json", str(tmp_path / "out.json")]) == 0
    assert "0 differences" in capsys.readouterr().out
    got = json.loads((tmp_path / "out.json").read_text())["checks"]
    own = S.robustness(layout, plan, 4, 1, random_traps=True, random_hidden=True, castles=True, tap_error=True)
    assert got["parsed varied"]["stars"] == got["true varied"]["stars"] == own["stars"]
    assert got["true own"]["traps"] == "layout"
    if got["true varied"]["three_star_rate"] < 1:
        assert got["true varied"]["left_standing"]


def test_a_missing_defense_shows_in_the_blame(tmp_path, capsys):
    true = generate_base(4, np.random.default_rng(1))
    parsed = [p for p in true if p.name != "cannon"]
    S.save_plan(random_plan(parsed), tmp_path / "plan.json")
    save_layout(parsed, tmp_path / "layout.json")
    save_layout(true, tmp_path / "true.json")
    T.main([str(tmp_path / "plan.json"), "--true", str(tmp_path / "true.json"), "--seeds", "2", "--workers", "1",
            "--blame", "--json", str(tmp_path / "out.json")])
    rows = json.loads((tmp_path / "out.json").read_text())["differences"]
    cannons = sum(p.name == "cannon" for p in true)
    assert len(rows) == cannons
    assert all("missed" in r["what"] and r["true_but_this"]["seeds"] == 2 for r in rows)
    assert "true base with this as parsed" in capsys.readouterr().out
