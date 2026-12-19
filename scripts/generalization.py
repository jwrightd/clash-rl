"""How many different bases must the agent train on before it generalizes?

Trains one agent per (number of training bases K, seed), then evaluates each on
(a) the bases it trained on and (b) 100 bases it has never seen. The gap between
the two curves is the generalization gap. Same question as OpenAI's Procgen
paper (Cobbe et al. 2019), on our own environment.

    uv run python scripts/generalization.py run            # resumable; skips finished runs
    uv run python scripts/generalization.py plot           # results/generalization.png + .md
    uv run python scripts/generalization.py run --steps 20000 --ks 1 10 --seeds 0 --tag smoke

Results are appended to results/<tag>.jsonl, one line per trained agent.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from clashrl.basegen import generate_base
from clashrl.baselines import RandomAgent, run_episode
from clashrl.env import ClashAttackEnv

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ModelAgent  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
UNSEEN_SEED0 = 10_000  # training pools use seeds 0..K-1, so these never overlap
INF = 0                # K = 0 means "a fresh random base every episode"


def k_label(k: int) -> str:
    return "∞" if k == INF else str(k)


def evaluate(agent, base_seeds: list[int], episodes: int, th: int = 3) -> dict:
    """One episode per base, cycling through `base_seeds` until `episodes` are played."""
    res = []
    cache: dict[int, ClashAttackEnv] = {}
    for i in range(episodes):
        s = base_seeds[i % len(base_seeds)]
        if s not in cache:
            cache[s] = ClashAttackEnv(th_level=th, fixed_layout=generate_base(th, np.random.default_rng(s)))
        res.append(run_episode(cache[s], agent, seed=50_000 + i))
    return {
        "destruction": float(np.mean([r["destruction"] for r in res])),
        "stars": float(np.mean([r["stars"] for r in res])),
        "three_star": float(np.mean([r["stars"] == 3 for r in res])),
        "th": float(np.mean([r["th_destroyed"] for r in res])),
    }


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cmd_run(args) -> None:
    out = ROOT / "results" / f"{args.tag}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {r["name"] for r in load_results(out)}
    unseen = list(range(UNSEEN_SEED0, UNSEEN_SEED0 + args.episodes))

    if "random" not in done:
        rnd = evaluate(RandomAgent(0), unseen, args.episodes)
        with out.open("a") as f:
            f.write(json.dumps({"name": "random", "unseen": rnd}) + "\n")
        print(f"random baseline on unseen bases: {rnd}", flush=True)

    # Seeds in the outer loop: after the first pass you already have one full curve.
    for seed in args.seeds:
        for k in args.ks:
            name = f"{args.tag}_k{k_label(k).replace('∞', 'inf')}_s{seed}"
            if name in done:
                print(f"skip {name} (done)", flush=True)
                continue
            model = ROOT / "models" / name / "final.zip"
            if not model.exists():
                cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--steps", str(args.steps),
                       "--seed", str(seed), "--name", name, "--n-envs", str(args.n_envs)]
                if k != INF:
                    cmd += ["--num-bases", str(k)]
                log = ROOT / "runs" / f"{name}.log"
                print(f"[{time.strftime('%H:%M')}] training {name} ({args.steps:,} steps) -> {log.name}", flush=True)
                t0 = time.time()
                with log.open("w") as fh:
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    print(f"  FAILED (exit {rc}), see {log}", flush=True)
                    continue
                print(f"  trained in {(time.time() - t0) / 60:.1f} min", flush=True)

            row = {"name": name, "k": k, "seed": seed, "steps": args.steps}
            train_bases = list(range(k)) if k != INF else None
            for mode, det in (("sampled", False), ("argmax", True)):
                agent = ModelAgent(str(model), deterministic=det)
                row[f"unseen_{mode}"] = evaluate(agent, unseen, args.episodes)
                if train_bases is not None:
                    row[f"train_{mode}"] = evaluate(agent, train_bases[: args.episodes], args.episodes)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            u, t = row["unseen_sampled"], row.get("train_sampled")
            print(f"  {name}: unseen {u['stars']:.2f}★ {u['destruction'] * 100:.0f}%"
                  + (f" | train {t['stars']:.2f}★ {t['destruction'] * 100:.0f}%" if t else ""), flush=True)
    print("all runs finished", flush=True)


def cmd_plot(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_results(ROOT / "results" / f"{args.tag}.jsonl")
    rnd = next((r for r in rows if r["name"] == "random"), None)
    runs = [r for r in rows if r["name"] != "random"]
    if not runs:
        sys.exit("no finished runs yet")
    ks = sorted({r["k"] for r in runs}, key=lambda k: float("inf") if k == INF else k)
    xs = np.arange(len(ks))

    def agg(split: str, metric: str):
        mean, sd, n = [], [], []
        for k in ks:
            vals = [r[f"{split}_{args.mode}"][metric] for r in runs if r["k"] == k and f"{split}_{args.mode}" in r]
            mean.append(np.mean(vals) if vals else np.nan)
            sd.append(np.std(vals) if len(vals) > 1 else 0.0)
            n.append(len(vals))
        return np.array(mean), np.array(sd), n

    # Colors: reference palette slots 1-2 (validated), gray for the baseline.
    TRAIN, UNSEEN, BASE = "#257de0", "#f47230", "#8a8a8a"
    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, label, scale in ((axes[0], "stars", "Stars (0–3)", 1), (axes[1], "destruction", "Destruction %", 100)):
        for split, color, name in (("train", TRAIN, "Training bases"), ("unseen", UNSEEN, "Unseen bases")):
            m, s, n = agg(split, metric)
            ok = ~np.isnan(m)
            if not ok.any():
                continue
            ax.fill_between(xs[ok], (m - s)[ok] * scale, (m + s)[ok] * scale, color=color, alpha=0.15, lw=0)
            ax.plot(xs[ok], m[ok] * scale, color=color, lw=2, marker="o", ms=7, mec="white", mew=2)
            # Name each line at its first point, where the two are furthest apart
            # (they meet at the right): training above its line, unseen below.
            first = np.flatnonzero(ok)[0]
            above = split == "train"
            ax.annotate(name, (xs[first], m[first] * scale), xytext=(6, 9 if above else -9),
                        textcoords="offset points", ha="left", va="bottom" if above else "top",
                        color=TEXT, fontsize=9)
        if rnd:
            y = rnd["unseen"][metric] * scale
            ax.axhline(y, color=BASE, lw=1.5, ls=(0, (4, 3)))
            # At the right end, under the line: the lines end above it there.
            ax.annotate("Random agent", (xs[-1], y), xytext=(0, -5), textcoords="offset points",
                        ha="right", va="top", color=MUTED, fontsize=9)
        ax.set_xticks(xs, [k_label(k) for k in ks])
        ax.set_xlabel("Number of distinct training bases")
        ax.set_ylabel(label)
        ax.set_xlim(-0.3, len(ks) - 0.3)
        ax.set_ylim(0, 3 if metric == "stars" else 100)  # full range: don't magnify noise
        ax.grid(axis="y", color=GRID, lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    seeds = sorted({r["seed"] for r in runs})
    fig.suptitle(f"Generalization vs. training diversity · {args.mode} actions · mean ± sd over "
                 f"{len(seeds)} seed{'s' if len(seeds) != 1 else ''}", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    png = ROOT / "results" / f"{args.tag}.png"
    fig.savefig(png, dpi=150, facecolor="white")

    # Table view (the chart's accessible fallback, and handy for the README).
    lines = ["| training bases | train stars | unseen stars | train destr. | unseen destr. | seeds |",
             "|---|---|---|---|---|---|"]
    for i, k in enumerate(ks):
        tm, _, _ = agg("train", "stars"); um, _, un = agg("unseen", "stars")
        td, _, _ = agg("train", "destruction"); ud, _, _ = agg("unseen", "destruction")
        f = lambda v, pct=False: "—" if np.isnan(v) else (f"{v * 100:.1f}%" if pct else f"{v:.2f}")
        lines.append(f"| {k_label(k)} | {f(tm[i])} | {f(um[i])} | {f(td[i], True)} | {f(ud[i], True)} | {un[i]} |")
    if rnd:
        lines.append(f"| random agent | — | {rnd['unseen']['stars']:.2f} | — | {rnd['unseen']['destruction'] * 100:.1f}% | — |")
    md = ROOT / "results" / f"{args.tag}.md"
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {png} and {md}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ks", type=int, nargs="+", default=[1, 10, 100, 1000, INF], help="0 = unlimited")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--steps", type=int, default=1_000_000)
    r.add_argument("--episodes", type=int, default=100)
    r.add_argument("--n-envs", type=int, default=10)
    r.add_argument("--tag", default="generalization")
    pl = sub.add_parser("plot")
    pl.add_argument("--tag", default="generalization")
    pl.add_argument("--mode", default="sampled", choices=["sampled", "argmax"])
    args = p.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_plot(args)


if __name__ == "__main__":
    main()
