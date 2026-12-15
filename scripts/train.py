"""Train an attack agent with MaskablePPO.

    uv run python scripts/train.py --steps 2_000_000 --name ppo_th3

Watch progress live:
    uv run tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from clashrl.basegen import generate_base
from clashrl.env import ClashAttackEnv
from clashrl.policy import ClashFeatures, SpatialPolicy


class AttackStatsCallback(BaseCallback):
    """Logs destruction % and stars of finished episodes to TensorBoard."""

    def __init__(self):
        super().__init__()
        self.destruction, self.stars = [], []

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.destruction.append(info["destruction"])
                self.stars.append(info["stars"])
        return True

    def _on_rollout_end(self) -> None:
        if self.destruction:
            self.logger.record("attack/destruction", float(np.mean(self.destruction)))
            self.logger.record("attack/stars", float(np.mean(self.stars)))
            self.logger.record("attack/three_star_rate", float(np.mean(np.array(self.stars) == 3)))
            self.destruction, self.stars = [], []


def make_env(th: int, seed: int, fixed_base: int | None = None, num_bases: int | None = None):
    def _init():
        layout = None
        if fixed_base is not None:
            # Same layout every episode: a sanity check that the agent can learn at all.
            layout = generate_base(th, np.random.default_rng(fixed_base))
        env = Monitor(ClashAttackEnv(th_level=th, fixed_layout=layout, base_pool=num_bases))
        env.reset(seed=seed)
        return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=10)
    p.add_argument("--th", type=int, default=3)
    p.add_argument("--device", default="mps", help="mps (Apple GPU, ~3x faster here) or cpu")
    p.add_argument("--name", default="ppo_th3")
    p.add_argument("--resume", default=None, help="path to a .zip to keep training")
    p.add_argument("--policy", default="spatial", choices=["spatial", "flat"],
                   help="see clashrl/policy.py for the difference")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--fixed-base", type=int, default=None, metavar="SEED",
                   help="train on one base layout (generated from SEED) instead of random ones")
    p.add_argument("--num-bases", type=int, default=None, metavar="K",
                   help="train on a fixed pool of K bases (default: a fresh random base every episode)")
    p.add_argument("--seed", type=int, default=0, help="random seed for the agent and envs")
    args = p.parse_args()

    out = Path("models") / args.name
    out.mkdir(parents=True, exist_ok=True)
    env = SubprocVecEnv([make_env(args.th, seed=args.seed * 1000 + i, fixed_base=args.fixed_base,
                                  num_bases=args.num_bases)
                         for i in range(args.n_envs)])

    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, device=args.device)
    else:
        if args.policy == "spatial":
            policy, policy_kwargs = SpatialPolicy, {}
        else:
            policy, policy_kwargs = "MultiInputPolicy", dict(
                features_extractor_class=ClashFeatures,
                features_extractor_kwargs=dict(features_dim=256),
                net_arch=dict(pi=[256], vf=[256]),
            )
        model = MaskablePPO(
            policy,
            env,
            policy_kwargs=policy_kwargs,
            n_steps=256,          # steps per env per rollout -> 2560 samples
            batch_size=512,
            n_epochs=4,
            learning_rate=args.lr,
            gamma=0.995,          # attacks are long; care about late reward
            gae_lambda=0.95,
            ent_coef=0.01,        # keep exploring the huge action space
            clip_range=0.2,
            tensorboard_log="runs",
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    model.learn(
        total_timesteps=args.steps,
        tb_log_name=args.name,
        reset_num_timesteps=args.resume is None,
        callback=[
            AttackStatsCallback(),
            CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1), save_path=str(out),
                               name_prefix="ckpt"),
        ],
    )
    model.save(out / "final")
    print(f"saved {out / 'final.zip'}")


if __name__ == "__main__":
    main()
