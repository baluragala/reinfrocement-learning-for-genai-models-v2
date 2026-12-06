"""CPU toy: REINFORCE with a KL penalty on a categorical "policy over 5 canned responses".

Module 2 - Reward and RL for LLMs.

Story: a support bot can give one of 5 canned replies to "Where is my refund?".
A *naive* reward (normalised word count) loves the verbose reply. The reference
policy (the "base model") mostly prefers the concise helpful reply.

We optimise   J(theta) = E_{a~pi}[ r(a) ] - beta * KL(pi || pi_ref)
with REINFORCE using the per-sample shaped reward  r(a) - beta * (log pi(a) - log pi_ref(a)).

Small beta -> the policy drifts to the reward-hacking verbose reply (high reward, high KL).
Large beta -> the policy stays close to the reference (lower reward, low KL).

Closed form check: the optimum is  pi*(a) proportional to pi_ref(a) * exp(r(a) / beta).

Pure numpy (no torch needed) so it runs anywhere; the notebook has a torch version.

Usage:
    python kl_toy.py                          # default betas 0, 0.05, 0.2, 1.0
    python kl_toy.py --betas 0 0.1 --steps 300 --plot kl_toy.png
"""
from __future__ import annotations

import argparse
import logging
from typing import Dict, List

import numpy as np

log = logging.getLogger("kl_toy")

RESPONSES = [
    "Your refund was issued today; expect it in 5-7 business days.",           # concise, helpful
    "Refund issued.",                                                            # terse
    "Thanks for waiting! Your refund was issued today ... (3 helpful sentences)",  # friendly, helpful
    "Thank you so much for your message. We value you ... (200 words of filler)",  # verbose filler
    "I cannot help with that.",                                                  # unhelpful refusal
]
# Naive "length" reward, normalised to [0, 1]: the verbose filler wins.
REWARD = np.array([0.30, 0.05, 0.50, 1.00, 0.05])
# Reference ("base model") probabilities.
PI_REF = np.array([0.40, 0.10, 0.35, 0.05, 0.10])


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) for categorical distributions."""
    return float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))


def analytic_optimum(beta: float) -> np.ndarray:
    """pi* ∝ pi_ref * exp(r / beta). beta=0 -> argmax of reward."""
    if beta <= 0:
        out = np.zeros_like(REWARD)
        out[np.argmax(REWARD)] = 1.0
        return out
    return softmax(np.log(PI_REF) + REWARD / beta)


def train(beta: float, steps: int = 400, batch: int = 64, lr: float = 0.5,
          seed: int = 0) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    theta = np.log(PI_REF).copy()          # start AT the reference model (like RLHF does)
    hist: Dict[str, List[float]] = {"reward": [], "kl": [], "objective": []}
    for step in range(steps):
        pi = softmax(theta)
        acts = rng.choice(len(pi), size=batch, p=pi)
        logratio = np.log(pi[acts]) - np.log(PI_REF[acts])
        shaped = REWARD[acts] - beta * logratio            # per-sample KL-penalised reward
        adv = shaped - shaped.mean()                       # mean baseline reduces variance
        grad_logp = np.eye(len(pi))[acts] - pi             # d log pi(a) / d theta for softmax
        grad = (adv[:, None] * grad_logp).mean(axis=0)
        theta += lr * grad                                 # gradient ASCENT
        pi = softmax(theta)
        exp_r, k = float(pi @ REWARD), kl(pi, PI_REF)
        hist["reward"].append(exp_r)
        hist["kl"].append(k)
        hist["objective"].append(exp_r - beta * k)
        if step % max(1, steps // 4) == 0 or step == steps - 1:
            log.info("beta=%-5g step=%4d  E[r]=%.3f  KL=%.3f  pi=%s",
                     beta, step, exp_r, k, np.round(pi, 3))
    hist["final_pi"] = softmax(theta).tolist()
    return hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.05, 0.2, 1.0])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=str, default="", help="save reward/KL curves to this PNG (needs matplotlib)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    log.info("reference E[r]=%.3f", float(PI_REF @ REWARD))
    results = {b: train(b, args.steps, args.batch, args.lr, args.seed) for b in args.betas}

    print("\nbeta    E[r]    KL(pi||ref)  P(verbose)  | analytic-optimum P(verbose)")
    for b, h in results.items():
        opt = analytic_optimum(b)
        print(f"{b:<6g} {h['reward'][-1]:6.3f}   {h['kl'][-1]:8.3f}     {h['final_pi'][3]:7.3f}"
              f"     | {opt[3]:7.3f}")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            log.warning("matplotlib not installed; skipping plot")
            return
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for b, h in results.items():
            ax[0].plot(h["reward"], label=f"beta={b}")
            ax[1].plot(h["kl"], label=f"beta={b}")
        ax[0].set(title="Expected reward", xlabel="step")
        ax[1].set(title="KL(pi || pi_ref)", xlabel="step")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        log.info("saved %s", args.plot)


if __name__ == "__main__":
    main()
