"""Lesson 1: multi-armed bandits (Sutton & Barto, chapter 2).

The simplest RL problem: no state, just repeated choices. There are k slot
machines ("arms"), each paying a noisy reward around a hidden mean. You want
to maximize total reward, which forces the central RL tradeoff:

    exploit  (pull the arm that looks best so far)
    explore  (try others; your estimates might be wrong)

This lesson is conceptual: the code is filled in. Your job is to predict and
explain. Before running, WRITE DOWN YOUR PREDICTION in learn/NOTES.md:
which of eps = 0, 0.01, 0.1 and UCB wins after 100 steps? After 1000? Why?
Then run:
    uv run python learn/01_bandits/bandits.py         # experiment + plot
    uv run python learn/01_bandits/bandits.py check   # sanity tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


# --------------------------------------------------------------- provided

class Bandit:
    """k arms. Arm a pays reward ~ Normal(q_true[a], 1)."""

    def __init__(self, k: int, rng: np.random.Generator):
        self.rng = rng
        self.q_true = rng.normal(0.0, 1.0, k)
        self.optimal = int(np.argmax(self.q_true))

    def pull(self, a: int) -> float:
        return float(self.rng.normal(self.q_true[a], 1.0))


def argmax_random_tiebreak(values: np.ndarray, rng: np.random.Generator) -> int:
    """np.argmax always returns the FIRST max. With all-zero initial estimates
    that silently biases you toward arm 0. Break ties randomly instead."""
    return int(rng.choice(np.flatnonzero(values == values.max())))


# --------------------------------------------------------------- agents

class EpsilonGreedy:
    def __init__(self, k: int, epsilon: float, rng: np.random.Generator):
        self.k = k
        self.epsilon = epsilon
        self.rng = rng
        self.Q = np.zeros(k)  # estimated value of each arm
        self.N = np.zeros(k)  # times each arm was pulled

    def act(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.k))
        return argmax_random_tiebreak(self.Q, self.rng)

    def update(self, a: int, r: float) -> None:
        # Incremental mean: Q_n = Q_{n-1} + (r - Q_{n-1}) / n.
        # This "estimate += step_size * (target - estimate)" form shows up in
        # every RL algorithm you'll learn (TD learning, Q-learning, ...).
        self.N[a] += 1
        self.Q[a] += (r - self.Q[a]) / self.N[a]


class UCB:
    """Explore arms in proportion to how *uncertain* you are about them."""

    def __init__(self, k: int, c: float, rng: np.random.Generator):
        self.k = k
        self.c = c
        self.rng = rng
        self.Q = np.zeros(k)
        self.N = np.zeros(k)
        self.t = 0

    def act(self) -> int:
        # argmax_a  Q[a] + c * sqrt( ln(t) / N[a] ), untried arms first.
        self.t += 1
        untried = np.flatnonzero(self.N == 0)
        if untried.size:
            return int(untried[0])
        bonus = self.c * np.sqrt(np.log(self.t) / self.N)
        return argmax_random_tiebreak(self.Q + bonus, self.rng)

    def update(self, a: int, r: float) -> None:
        self.N[a] += 1
        self.Q[a] += (r - self.Q[a]) / self.N[a]


# --------------------------------------------------------------- provided

def run(make_agent, k: int = 10, n_runs: int = 500, steps: int = 1000, seed: int = 0):
    """Average learning curves over many independent bandit problems."""
    rewards = np.zeros((n_runs, steps))
    optimal = np.zeros((n_runs, steps))
    for i in range(n_runs):
        rng = np.random.default_rng(seed + i)
        bandit = Bandit(k, rng)
        agent = make_agent(k, rng)
        for t in range(steps):
            a = agent.act()
            r = bandit.pull(a)
            agent.update(a, r)
            rewards[i, t] = r
            optimal[i, t] = a == bandit.optimal
    return rewards.mean(0), optimal.mean(0)


def check() -> None:
    rng = np.random.default_rng(0)
    g = EpsilonGreedy(3, 0.0, rng)
    for r in [1.0, 2.0, 6.0]:
        g.update(1, r)
    assert g.N[1] == 3, f"N[1] should be 3, got {g.N[1]}"
    assert np.isclose(g.Q[1], 3.0), f"Q[1] should be mean(1,2,6)=3, got {g.Q[1]}"
    assert g.act() == 1, "with epsilon=0 the agent must pick the best-looking arm"

    g = EpsilonGreedy(10, 1.0, np.random.default_rng(0))
    picks = [g.act() for _ in range(5000)]
    counts = np.bincount(picks, minlength=10)
    assert counts.min() > 400, "with epsilon=1 every arm should be picked ~uniformly"

    u = UCB(4, 2.0, np.random.default_rng(0))
    first = []
    for _ in range(4):
        a = u.act()
        first.append(a)
        u.update(a, 0.0)
    assert sorted(first) == [0, 1, 2, 3], "UCB must try every arm once before repeating"
    print("all checks passed")


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = {
        "greedy (eps=0)": lambda k, rng: EpsilonGreedy(k, 0.0, rng),
        "eps=0.01": lambda k, rng: EpsilonGreedy(k, 0.01, rng),
        "eps=0.1": lambda k, rng: EpsilonGreedy(k, 0.1, rng),
        "UCB c=2": lambda k, rng: UCB(k, 2.0, rng),
    }
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    for name, make in configs.items():
        avg_r, opt = run(make)
        ax1.plot(avg_r, label=name)
        ax2.plot(opt * 100, label=name)
        print(f"{name:16s} avg reward (last 100 steps) = {avg_r[-100:].mean():.3f}   "
              f"% optimal = {opt[-100:].mean() * 100:.1f}")
    ax1.set_ylabel("average reward")
    ax2.set_ylabel("% optimal action")
    ax2.set_xlabel("step")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=120)
    print(f"saved {HERE / 'results.png'}")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
