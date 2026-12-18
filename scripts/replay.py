"""Record attacks and open them in an interactive HTML replay viewer.

    uv run python scripts/replay.py                                  # random + funnel
    uv run python scripts/replay.py --agent funnel --layout bases/th5_compartment.json
    uv run python scripts/replay.py --agent random --th 5 --army full --bases 3
    uv run python scripts/replay.py --agent random --agent models/my_run/final.zip:sampled
    uv run python scripts/replay.py --agent funnel --fixed-base 7 --bases 3
    uv run python scripts/replay.py --agent funnel --layout bases/th12_spread.json --army full --castle wizard:4,valkyrie:3

Each (agent, base) pair becomes one replay; pick between them in the viewer.
With --layout (a base from the editor or from bases/) the town hall level is
read from the layout, so --th is not needed. Writes renders/replay.html
(self-contained, open it in any browser). Add ?replay=1&frame=300 to its URL
to open on a given replay and tick.

Clan castle troops (--castle): with --army full and a siege machine in the
army, the castle is filled by default (valkyries and wizards; the first siege
machine dropped carries them); --castle none leaves it empty, --castle
TROOP:N,... picks them.

A model only works with the environment it was trained on: one trained before
the observation or the unit list changed is refused with a message saying so.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np

from clashrl.basegen import generate_base, load_layout
from clashrl.baselines import FunnelAgent, RandomAgent
from clashrl import stats
from clashrl.env import CHALLENGE_ARMIES, FULL_ARMIES, ClashAttackEnv
from clashrl.replay import record_episode, write_viewer

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ModelAgent  # noqa: E402

DEFAULT_TH = 3


def _space_summary(obs_space, action_space) -> str:
    shapes = getattr(obs_space, "spaces", None)
    obs = ", ".join(f"{k} {tuple(v.shape)}" for k, v in shapes.items()) if shapes else str(getattr(obs_space, "shape", obs_space))
    return f"observations [{obs}], {getattr(action_space, 'n', action_space)} actions"


def load_model_agent(path: str, stochastic: bool, env: ClashAttackEnv):
    """A trained model as an agent, or SystemExit with a readable reason."""
    if not Path(path).is_file():
        raise SystemExit(f"--agent {path}: no such file (use 'random', 'funnel' or the path of a saved model .zip)")
    try:
        agent = ModelAgent(path, deterministic=not stochastic)
    except Exception as e:  # a corrupt file, a missing library, an incompatible save format...
        raise SystemExit(f"--agent {path}: could not load the model ({type(e).__name__}: {e})") from None
    model = agent.model
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise SystemExit(
            f"--agent {path}: this model does not fit the current environment.\n"
            f"  the model expects   {_space_summary(model.observation_space, model.action_space)}\n"
            f"  the environment has {_space_summary(env.observation_space, env.action_space)}\n"
            "It was trained before the simulator's troops, spells or map layers changed. "
            "Train a new one with scripts/train.py."
        )
    return agent


# What fills the clan castle by default: these troops in turn, while they fit.
DEFAULT_CASTLE = ("valkyrie", "wizard")


def castle_troops(spec: str, th: int, army: dict[str, int]) -> list[str]:
    """The attacker's clan castle troops: `spec` is "auto" (filled with
    DEFAULT_CASTLE when the army has a siege machine to carry them), "none",
    or "troop:n,troop:n"."""
    spec = spec.strip().lower()
    if spec == "none":
        return []
    if spec == "auto":
        if not any(n > 0 and stats.is_siege(k) for k, n in army.items()):
            return []
        room, out = stats.castle_capacity(th), []
        kinds = [k for k in DEFAULT_CASTLE if stats.troop_level_at_th(k, th) > 0]
        while kinds:
            fits = [k for k in kinds if stats.troop(k, 1).housing <= room]
            if not fits:
                break
            k = fits[len(out) % len(fits)]
            out.append(k)
            room -= stats.troop(k, 1).housing
        return out
    out = []
    for part in filter(None, (x.strip() for x in spec.split(","))):
        name, _, n = part.partition(":")
        if name not in stats.troop_names():
            raise SystemExit(f"--castle: unknown troop {name!r}")
        out += [name] * (int(n) if n else 1)
    return out


def make_agent(spec: str, stochastic: bool, env: ClashAttackEnv):
    if spec == "random":
        return RandomAgent(0), "random"
    if spec == "funnel":
        return FunnelAgent(), "funnel"
    if spec.endswith(":sampled"):
        spec, stochastic = spec.removesuffix(":sampled"), True
    mode = "sampled" if stochastic else "argmax"
    return load_model_agent(spec, stochastic, env), f"{Path(spec).parent.name} ({mode})"


def read_layout(path: str):
    """The layout in `path` and its town hall level (None if it has no single town hall)."""
    try:
        layout = load_layout(path)
    except FileNotFoundError:
        raise SystemExit(f"--layout {path}: no such file") from None
    except (json.JSONDecodeError, TypeError, KeyError, ValueError) as e:
        raise SystemExit(f"--layout {path}: not a layout file (expected a JSON list of "
                         f'{{"name", "x", "y", "level"}}): {e}') from None
    try:
        from clashrl.layouts import infer_th, validate_layout
    except ImportError:
        return layout, None
    try:
        th = infer_th(layout)
    except ValueError:
        th = None
    for problem in validate_layout(layout)[:8]:
        print(f"warning: {path}: {problem}", file=sys.stderr)
    return layout, th


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", action="append", help="random | funnel | path/to/model.zip (repeatable)")
    p.add_argument("--bases", type=int, default=2, help="how many bases (or episodes on a fixed base)")
    p.add_argument("--seed", type=int, default=10_000, help="first base seed (10000+ = unseen in training)")
    p.add_argument("--fixed-base", type=int, default=None, metavar="SEED",
                   help="attack only the base generated from SEED")
    p.add_argument("--layout", default=None, metavar="JSON",
                   help="attack only the base in this layout file (e.g. exported from the editor)")
    p.add_argument("--stochastic", action="store_true", help="sample model actions instead of argmax")
    p.add_argument("--th", type=int, default=None,
                   help=f"town hall level (default: the level of the --layout's town hall, else {DEFAULT_TH})")
    p.add_argument("--army", choices=("challenge", "full"), default="challenge",
                   help="challenge = the under-strength army agents train with; full = camps and spell factory filled")
    p.add_argument("--castle", default="auto", metavar="TROOP:N,...",
                   help="the attacker's clan castle troops: auto (filled when --army full has a siege machine), "
                        "none, or e.g. wizard:4,valkyrie:3")
    p.add_argument("--out", default="renders/replay.html")
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args(argv)

    layout, base_name, th = None, None, args.th
    if args.layout is not None:
        layout, layout_th = read_layout(args.layout)
        base_name = Path(args.layout).stem
        if th is None:
            if layout_th is None:
                raise SystemExit(f"--layout {args.layout}: cannot tell the town hall level (the layout needs exactly "
                                 "one town hall); pass --th")
            th = layout_th
        elif layout_th is not None and layout_th != th:
            print(f"note: {args.layout} is a town hall {layout_th} base; attacking it with the TH{th} army (--th)",
                  file=sys.stderr)
    if th is None:
        th = DEFAULT_TH
    armies = FULL_ARMIES if args.army == "full" else CHALLENGE_ARMIES
    if th not in armies:
        raise SystemExit(f"no army for town hall {th}: the simulator covers town hall "
                         f"{min(armies)}-{max(armies)}" + (" (pass --th to pick one)" if args.layout else ""))
    if layout is None and args.fixed_base is not None:
        layout, base_name = generate_base(th, np.random.default_rng(args.fixed_base)), f"base {args.fixed_base}"
    castle = castle_troops(args.castle if args.army == "full" or args.castle != "auto" else "none", th, armies[th])
    try:
        env = ClashAttackEnv(th_level=th, army=armies[th], fixed_layout=layout, castle_troops=castle)
    except TypeError:                     # an environment without clan castle troops
        env = ClashAttackEnv(th_level=th, army=armies[th], fixed_layout=layout)

    replays = []
    for spec in args.agent or ["random", "funnel"]:
        agent, name = make_agent(spec, args.stochastic, env)
        for i in range(args.bases):
            seed = args.seed + i
            base = base_name if layout else f"base {seed}"
            label = f"{name} · {base}" + (f" · run {i + 1}" if layout else "")
            try:
                r = record_episode(env, agent, seed, label)
            except (ValueError, KeyError) as e:
                if args.layout is None:
                    raise
                # The simulator refused the layout (overlap, off the map, unknown building).
                raise SystemExit(f"--layout {args.layout}: the simulator cannot build this base: {e}") from None
            res = r["result"]
            print(f"{r['label']:45s} {res['destruction'] * 100:5.1f}%  {res['stars']} stars  "
                  f"{len(r['frames'])} frames")
            replays.append(r)

    out = write_viewer(replays, args.out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return out


if __name__ == "__main__":
    main()
