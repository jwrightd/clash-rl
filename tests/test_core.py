"""The compiled inner loops (core.py, _core.c) against their Python versions:
the same numbers to the last bit, and the same battles."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clashrl import core as core_module
from clashrl import pathing
from clashrl.world import _CS, _PAD, _SUB

LABELS = Path(__file__).resolve().parent.parent / "data" / "labels"
needs_core = pytest.mark.skipif(core_module.core is None, reason="_core.c could not be compiled here")


def _digest(name: str, army: str, seed: int) -> str:
    """Everything that can be told apart about one attack on a labelled base,
    the state of its random numbers included, as a hash."""
    from clashrl import solve as S
    from clashrl.vision.labels import load_label
    th = int(name.split("_")[0][2:])
    units = dict(S.army_candidates(th))[army]
    levels = S.default_levels(th, units)
    modes = S.default_hero_modes(units, levels)
    castle = S.castle_for(units, th)
    sc = S.Scenario(traps=seed, sim_seed=seed, hidden=seed, castle=1)
    sim = S._Sim(load_label(LABELS / f"{name}.json").layout)
    seen = S.new_world(sim.seen(sc), units, levels, 0, modes, castle)
    tiles = S._Tiles(seen, units, open_only=True)
    openers = S._openers(units, levels, tiles, seen, np.random.default_rng(seed))
    w = S.new_world(sim.layout_for(sc), units, levels, sc.sim_seed, modes, castle)
    S._play(w, S._decode(openers[seed % len(openers)], tiles))
    unit = lambda t: (t.id, t.stats.name, t.hp, t.x, t.y, t.died_at, t.shield, t.ward, t.hit_tick)
    told = [w.stars, w.time, [(b.id, b.hp) for b in w.buildings], [unit(t) for t in w.troops],
            [unit(t) for t in w.defenders], [(t.id, t.state, t.triggered_at) for t in w.traps],
            w.abilities_used, w.chain_hits, w._shots_fired, w._rnd.getstate()]
    return f"{w.stars} {w.time} {hashlib.sha256(repr(told).encode()).hexdigest()}"


BATTLES = [("th5_war_49", "ground", 1), ("th9_war_111", "air", 2), ("th11_war_204", "queen", 3),
           ("th13_war_320", "mixed", 4), ("th14_war_246", "titan", 5), ("th16_war_144", "edrag", 6),
           ("th17_war_206", "roots", 7), ("th19_war_44", "meteor", 8), ("th19_war_45", "hybrid", 9)]


@needs_core
def test_battles_are_the_same_with_and_without_the_compiled_loops():
    here = [_digest(*b) for b in BATTLES]
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import test_core as t; "
            "from clashrl import core; assert core.core is None; "
            "print(json.dumps([t._digest(*b) for b in t.BATTLES]))")
    out = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)], capture_output=True, text=True,
                         env={**os.environ, "CLASHRL_PURE": "1"}, check=True).stdout
    assert dict(zip(BATTLES, here)) == dict(zip(BATTLES, json.loads(out)))


@needs_core
def test_the_compiled_path_search_is_the_python_one():
    # The same questions to both while the map changes: equal costs, equal
    # next cells (which of two equally short ways), equal walks.
    rng = np.random.default_rng(0)
    py = pathing.python
    n = _CS * _CS
    inside = [x * _CS + y for x in range(1, _CS - 1) for y in range(1, _CS - 1)]
    walks = 0
    for _ in range(4):
        terr = [pathing.BLOCKED] * n
        blank = [pathing.NO_ENTRY] * n
        extra, occ = [0.0] * n, [-1] * n
        for i in inside:
            terr[i], blank[i] = pathing.FREE, pathing.INF
        walls, blocks = [], []
        for k in range(500):
            i = inside[int(rng.integers(len(inside)))]
            if k % 5:
                terr[i], extra[i], occ[i] = pathing.WALL, float(rng.choice([4.0, 5.5, float(rng.uniform(3, 9))])), k
                walls.append(i)
            elif terr[i] == pathing.FREE:
                terr[i], blank[i] = pathing.BLOCKED, pathing.NO_ENTRY
                blocks.append(i)
        goals = [i + d for i in [50 * _CS + 50] for d in (0, 1, _CS, _CS + 1)]
        for g in goals:
            terr[g], blank[g] = pathing.BLOCKED, pathing.NO_ENTRY
        fields = py["Field"](blank, goals), pathing.Field(blank, goals)
        log = []
        for step in range(30):
            q = inside[int(rng.integers(len(inside)))]
            if step % 3 == 0:
                a, b = (f(field, extra, _CS, q) for f, field in zip((py["settle"], pathing.settle), fields))
                assert a == b
            else:
                r = float(rng.choice([0.4, 2.0, 5.5]))
                lo, hi = (50 - _PAD) / _SUB, (52 - _PAD) / _SUB      # the goals, in tiles
                a, b = (f(field, extra, terr, occ, _CS, q, r, _PAD, _SUB, lo, hi, lo, hi)
                        for f, field in zip((py["trace"], pathing.trace), fields))
                assert a == b
                walks += a is not None
            assert fields[0].dist == fields[1].dist and fields[0].parent == fields[1].parent
            if step % 4 == 3:
                # A wall gets cheaper, another falls, something solid opens up.
                i, j, k = walls.pop(), walls.pop(), blocks.pop()
                extra[i] /= 2
                extra[j], terr[j] = 0.0, pathing.FREE
                terr[k] = pathing.FREE
                log += [(pathing.CHEAPER, [i, j]), (pathing.OPENED, [k])]
                for f, field in zip((py["catch_up"], pathing.catch_up), fields):
                    f(field, log, _CS)
        for _ in range(300):
            line = [float(v) for v in rng.uniform(0, _CS - 2, 4)]
            assert py["line_clear"](terr, _CS, *line) == pathing.line_clear(terr, _CS, *line)
    assert walks > 40


def test_without_a_compiler_there_is_no_core(monkeypatch, tmp_path):
    monkeypatch.setenv("CLASHRL_PURE", "1")
    assert core_module.load() is None
    monkeypatch.setenv("CLASHRL_PURE", "0")
    source = tmp_path / "_core.c"
    source.write_text(core_module.SOURCE.read_text())
    monkeypatch.setattr(core_module, "SOURCE", source)        # nothing compiled beside it yet
    monkeypatch.setattr(core_module, "_compiler", lambda: None)
    assert core_module.load() is None
    monkeypatch.undo()
    monkeypatch.setattr(core_module, "SOURCE", source)
    source.write_text("not C")
    assert core_module.load() is None                          # and a source that does not compile
