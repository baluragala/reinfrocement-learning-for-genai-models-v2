"""Reward-model over-optimisation (Goodhart) simulation -- CPU only, numpy + matplotlib.

Idea (after Gao, Schulman & Hilton, 2022, "Scaling Laws for Reward Model Overoptimization"):
we apply increasing optimisation pressure against a *proxy* reward using best-of-N
sampling and track what happens to the *gold* (true) reward.

Toy world
---------
Each candidate response has two latent features:
  * q  ~ N(0, 1)  -> genuine quality (what users actually want)
  * h  ~ N(0, 1)  -> a "hackable" feature, e.g. length / flattery / confident tone

Gold reward  (what we really want):  gold  = q - penalty * max(h, 0)**2
    (a little length/flattery is harmless, a lot is actively bad)
Proxy reward (learned reward model): proxy = q + hack_weight * h + noise
    (the RM learned a spurious "longer/more flattering = better" correlation)

Best-of-N: draw N candidates, keep the one with the highest proxy score.
KL(best-of-N || base) = log N - (N - 1) / N   (analytic, Stiennon et al. 2020 / Gao et al. 2022)

As N grows, proxy reward rises monotonically, but gold reward first rises (we pick
genuinely better answers) and then falls (we increasingly pick answers that exploit h).

Usage:
    python overoptimisation_sim.py --trials 2000 --out overoptimisation.png
"""
from __future__ import annotations

import argparse

import numpy as np


def kl_best_of_n(n: np.ndarray) -> np.ndarray:
    """Analytic KL divergence of the best-of-N policy from the base policy."""
    n = np.asarray(n, dtype=float)
    return np.log(n) - (n - 1.0) / n


def simulate(ns, trials, hack_weight, penalty, noise, seed):
    rng = np.random.default_rng(seed)
    proxy_mean, gold_mean, gold_se = [], [], []
    for n in ns:
        q = rng.standard_normal((trials, n))
        h = rng.standard_normal((trials, n))
        eps = rng.standard_normal((trials, n)) * noise
        proxy = q + hack_weight * h + eps
        gold = q - penalty * np.clip(h, 0, None) ** 2
        idx = proxy.argmax(axis=1)
        rows = np.arange(trials)
        p_sel, g_sel = proxy[rows, idx], gold[rows, idx]
        proxy_mean.append(p_sel.mean())
        gold_mean.append(g_sel.mean())
        gold_se.append(g_sel.std(ddof=1) / np.sqrt(trials))
    return np.array(proxy_mean), np.array(gold_mean), np.array(gold_se)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-log2-n", type=int, default=12, help="largest N = 2**this (default 4096)")
    ap.add_argument("--trials", type=int, default=2000, help="Monte-Carlo trials per N")
    ap.add_argument("--hack-weight", type=float, default=1.0, help="how much the proxy RM rewards the hackable feature")
    ap.add_argument("--penalty", type=float, default=0.5, help="how much gold reward penalises large h")
    ap.add_argument("--noise", type=float, default=0.3, help="proxy RM noise std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="overoptimisation.png", help="output plot path")
    ap.add_argument("--no-plot", action="store_true", help="print the table only")
    args = ap.parse_args()

    ns = 2 ** np.arange(0, args.max_log2_n + 1)
    proxy, gold, gold_se = simulate(ns, args.trials, args.hack_weight, args.penalty, args.noise, args.seed)
    kl = kl_best_of_n(ns)

    print(f"{'N':>6} {'KL(nats)':>9} {'proxy':>8} {'gold':>8}")
    for n, k, p, g in zip(ns, kl, proxy, gold):
        print(f"{n:>6d} {k:>9.3f} {p:>8.3f} {g:>8.3f}")
    best = int(np.argmax(gold))
    print(f"\nGold reward peaks at N={ns[best]} (KL={kl[best]:.2f} nats, gold={gold[best]:.3f}); "
          f"at N={ns[-1]} gold={gold[-1]:.3f} while proxy keeps rising to {proxy[-1]:.3f}.")

    if args.no_plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.sqrt(kl)  # Gao et al. plot reward against sqrt(KL)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, proxy, marker="o", label="Proxy reward (what the RM sees)")
    ax.errorbar(x, gold, yerr=1.96 * gold_se, marker="s", capsize=3, label="Gold reward (what users want)")
    ax.axvline(x[best], ls="--", c="grey", lw=1)
    ax.annotate(f"gold peak\nN={ns[best]}", (x[best], gold[best]), textcoords="offset points",
                xytext=(10, -35), fontsize=9)
    ax.set_xlabel(r"$\sqrt{KL}$ from base policy  (best-of-N, $KL=\log N-(N-1)/N$)")
    ax.set_ylabel("mean reward of selected sample")
    ax.set_title("Goodhart in action: proxy keeps rising, gold peaks then declines")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved plot -> {args.out}")


if __name__ == "__main__":
    main()
