"""Record attacks and open them in an interactive HTML replay viewer.

    uv run python scripts/replay.py                                  # random + funnel
    uv run python scripts/replay.py --agent models/spatial_th3/final.zip --stochastic
    uv run python scripts/replay.py --agent random \
        --agent models/spatial_th3/final.zip --agent models/spatial_th3/final.zip:sampled
    uv run python scripts/replay.py --agent random --agent models/fixed_base7/final.zip \
        --fixed-base 7 --bases 3
    uv run python scripts/replay.py --agent funnel --layout my_base.json   # a base from the editor

Each (agent, base) pair becomes one replay; pick between them in the viewer.
Writes renders/replay.html (self-contained, open it in any browser). Add
?replay=1&frame=300 to its URL to open on a given replay and tick.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

import numpy as np

from clashrl.basegen import generate_base, load_layout
from clashrl.baselines import FunnelAgent, RandomAgent
from clashrl.env import ClashAttackEnv
from clashrl.replay import record_episode, write_viewer

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ModelAgent  # noqa: E402


def make_agent(spec: str, stochastic: bool):
    if spec == "random":
        return RandomAgent(0), "random"
    if spec == "funnel":
        return FunnelAgent(), "funnel"
    if spec.endswith(":sampled"):
        spec, stochastic = spec.removesuffix(":sampled"), True
    mode = "sampled" if stochastic else "argmax"
    return ModelAgent(spec, deterministic=not stochastic), f"{Path(spec).parent.name} ({mode})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", action="append", help="random | funnel | path/to/model.zip (repeatable)")
    p.add_argument("--bases", type=int, default=2, help="how many bases (or episodes on a fixed base)")
    p.add_argument("--seed", type=int, default=10_000, help="first base seed (10000+ = unseen in training)")
    p.add_argument("--fixed-base", type=int, default=None, metavar="SEED",
                   help="attack only the base generated from SEED")
    p.add_argument("--layout", default=None, metavar="JSON",
                   help="attack only the base in this layout file (e.g. exported from the editor)")
    p.add_argument("--stochastic", action="store_true", help="sample model actions instead of argmax")
    p.add_argument("--th", type=int, default=3)
    p.add_argument("--out", default="renders/replay.html")
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()

    layout, base_name = None, None
    if args.layout is not None:
        layout, base_name = load_layout(args.layout), Path(args.layout).stem
    elif args.fixed_base is not None:
        layout, base_name = generate_base(args.th, np.random.default_rng(args.fixed_base)), f"base {args.fixed_base}"
    env = ClashAttackEnv(th_level=args.th, fixed_layout=layout)

    replays = []
    for spec in args.agent or ["random", "funnel"]:
        agent, name = make_agent(spec, args.stochastic)
        for i in range(args.bases):
            seed = args.seed + i
            base = base_name if layout else f"base {seed}"
            r = record_episode(env, agent, seed, f"{name} · {base}" + (f" · run {i + 1}" if layout else ""))
            res = r["result"]
            print(f"{r['label']:45s} {res['destruction'] * 100:5.1f}%  {res['stars']} stars  "
                  f"{len(r['frames'])} frames")
            replays.append(r)

    out = write_viewer(replays, args.out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
