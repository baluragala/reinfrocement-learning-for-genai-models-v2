"""Multi-armed bandit: "which product banner should we show?"

Compares three action-selection strategies on a Bernoulli bandit where each
arm is a homepage banner with an unknown click-through rate (CTR):

* greedy          -- always show the banner with the best estimated CTR
* epsilon-greedy  -- explore a random banner with probability epsilon
* UCB1            -- optimism in the face of uncertainty

Usage:
    python bandit.py --steps 2000 --runs 200 --epsilon 0.1 --plot bandit.png
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

log = logging.getLogger("bandit")

DEFAULT_CTRS = [0.04, 0.05, 0.11, 0.07, 0.03]  # banner A..E (unknown to the agent)


def run_bandit(ctrs, steps: int, strategy: str, epsilon: float, c: float,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Run one bandit episode.

    Returns (rewards[steps], chose_best[steps]) arrays.
    """
    k = len(ctrs)
    best = int(np.argmax(ctrs))
    q = np.zeros(k)          # estimated CTR per banner
    n = np.zeros(k)          # times each banner was shown
    rewards = np.zeros(steps)
    chose_best = np.zeros(steps)
    for t in range(steps):
        if strategy == "greedy":
            a = int(np.argmax(q))
        elif strategy == "egreedy":
            a = int(rng.integers(k)) if rng.random() < epsilon else int(np.argmax(q))
        elif strategy == "ucb":
            if t < k:                       # show every banner once first
                a = t
            else:
                a = int(np.argmax(q + c * np.sqrt(np.log(t + 1) / n)))
        else:
            raise ValueError(f"unknown strategy {strategy}")
        r = float(rng.random() < ctrs[a])   # 1 = click, 0 = no click
        n[a] += 1
        q[a] += (r - q[a]) / n[a]           # incremental mean update
        rewards[t] = r
        chose_best[t] = a == best
    return rewards, chose_best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=2000, help="banner impressions per run")
    p.add_argument("--runs", type=int, default=200, help="independent runs to average")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--ucb-c", type=float, default=0.5, help="UCB exploration constant")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", type=str, default="", help="save cumulative-reward plot to this path")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    rng = np.random.default_rng(args.seed)
    ctrs = np.array(DEFAULT_CTRS)
    log.info("True CTRs (hidden from agent): %s  best=banner %s", ctrs, "ABCDE"[int(np.argmax(ctrs))])
    results = {}
    for strat in ["greedy", "egreedy", "ucb"]:
        rew = np.zeros((args.runs, args.steps))
        best = np.zeros((args.runs, args.steps))
        for i in range(args.runs):
            rew[i], best[i] = run_bandit(ctrs, args.steps, strat, args.epsilon, args.ucb_c, rng)
        results[strat] = (rew, best)
        total = rew.sum(axis=1).mean()
        regret = ctrs.max() * args.steps - total
        log.info("%-8s avg clicks=%7.1f  regret=%6.1f  %%best-arm(last 500)=%5.1f%%",
                 strat, total, regret, 100 * best[:, -500:].mean())

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for strat, (rew, best) in results.items():
            ax[0].plot(rew.cumsum(axis=1).mean(axis=0), label=strat)
            ax[1].plot(best.mean(axis=0), label=strat)
        ax[0].plot(np.arange(args.steps) * ctrs.max(), "k--", label="oracle")
        ax[0].set(title="Cumulative clicks", xlabel="impressions")
        ax[1].set(title="% of time best banner chosen", xlabel="impressions")
        for a in ax:
            a.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        log.info("Saved plot to %s", args.plot)


if __name__ == "__main__":
    main()
