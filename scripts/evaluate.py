"""Compare agents on the same set of bases.

    uv run python scripts/evaluate.py                       # baselines only
    uv run python scripts/evaluate.py models/ppo_th3/final.zip
"""

from __future__ import annotations

import argparse

import numpy as np

from clashrl.basegen import generate_base
from clashrl.baselines import FunnelAgent, RandomAgent, run_episode
from clashrl.env import ClashAttackEnv


class ModelAgent:
    def __init__(self, path: str, deterministic: bool = True):
        from sb3_contrib import MaskablePPO
        self.model = MaskablePPO.load(path, device="cpu")
        self.deterministic = deterministic

    def act(self, env: ClashAttackEnv) -> int:
        obs = env._obs()
        action, _ = self.model.predict(obs, action_masks=env.action_masks(),
                                       deterministic=self.deterministic)
        return int(action)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--th", type=int, default=3)
    p.add_argument("--stochastic", action="store_true",
                   help="sample actions instead of taking the argmax")
    p.add_argument("--fixed-base", type=int, default=None, metavar="SEED",
                   help="evaluate on the one base layout generated from SEED")
    p.add_argument("--seed-offset", type=int, default=10_000,
                   help="evaluate on bases the agent never trained on")
    args = p.parse_args()

    agents = {"random": RandomAgent(0), "funnel": FunnelAgent()}
    for path in args.models:
        agents[path] = ModelAgent(path, deterministic=not args.stochastic)

    layout = None
    if args.fixed_base is not None:
        layout = generate_base(args.th, np.random.default_rng(args.fixed_base))
    env = ClashAttackEnv(th_level=args.th, fixed_layout=layout)
    print(f"{'agent':40s} {'destr%':>7s} {'stars':>6s} {'3*%':>5s} {'TH%':>5s}")
    for name, agent in agents.items():
        res = [run_episode(env, agent, seed=args.seed_offset + i) for i in range(args.episodes)]
        d = np.mean([r["destruction"] for r in res]) * 100
        s = np.mean([r["stars"] for r in res])
        three = np.mean([r["stars"] == 3 for r in res]) * 100
        th = np.mean([r["th_destroyed"] for r in res]) * 100
        print(f"{name:40s} {d:7.1f} {s:6.2f} {three:5.0f} {th:5.0f}")


if __name__ == "__main__":
    main()
