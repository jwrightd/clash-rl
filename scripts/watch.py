"""Watch an agent attack in a pygame window.

    uv run python scripts/watch.py --agent random
    uv run python scripts/watch.py --agent funnel --speed 4
    uv run python scripts/watch.py --agent models/ppo_th3/final.zip --episodes 5
    uv run python scripts/watch.py --agent models/ppo_th3/final.zip --save renders/run1

Esc or closing the window quits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clashrl.baselines import FunnelAgent, RandomAgent
from clashrl.env import ClashAttackEnv
from clashrl.render import Renderer

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ModelAgent  # noqa: E402


class _Quit(Exception):
    pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="random", help="random | funnel | path/to/model.zip")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--th", type=int, default=3)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--speed", type=float, default=2.0, help="playback speed vs real time")
    p.add_argument("--save", default=None, help="save every Nth frame as PNG into this folder")
    p.add_argument("--save-every", type=int, default=10)
    args = p.parse_args()

    if args.agent == "random":
        agent = RandomAgent()
    elif args.agent == "funnel":
        agent = FunnelAgent()
    else:
        agent = ModelAgent(args.agent)

    env = ClashAttackEnv(th_level=args.th)
    renderer = Renderer(headless=args.save is not None, fps=int(10 * args.speed))
    frame = 0
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)

    def on_tick(world):
        nonlocal frame
        renderer.draw(world, caption=f"ep {ep + 1}/{args.episodes}")
        if args.save:
            if frame % args.save_every == 0:
                renderer.save(f"{args.save}/frame_{frame:05d}.png")
        elif not renderer.show():
            raise _Quit
        frame += 1

    env.on_tick = on_tick
    try:
        for ep in range(args.episodes):
            env.reset(seed=args.seed + ep)
            if hasattr(agent, "_waits"):
                agent._waits, agent._phase_done = 0, False
            done = False
            while not done:
                _, _, done, _, info = env.step(agent.act(env))
            print(f"episode {ep + 1}: {info['destruction'] * 100:.0f}% {info['stars']} stars")
    except _Quit:
        pass
    renderer.close()


if __name__ == "__main__":
    main()
