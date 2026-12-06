"""Reward hacking demo: a "boat race" where a respawning bonus gets gamed.

Track: a 1-D course of N cells. The boat starts at cell 0; the finish line is
cell N-1 (episode ends, +10). A "turbo bonus" sits at cell 2.

* misdesigned reward: the bonus pays +1 EVERY time the boat enters cell 2
  (it respawns immediately). Intended goal = finish the race; but looping
  back-and-forth over the bonus earns more reward than finishing.
* fixed reward: the bonus can be collected only ONCE per race (state tracks
  whether it was taken) and every step costs -0.1, so the only way to earn
  lots of reward is to actually finish.

Both are trained with the same tabular Q-learning; we then measure the
behaviour we actually care about: % of races finished.

Usage:
    python reward_hacking.py --episodes 3000 --gamma 0.95
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

log = logging.getLogger("reward_hacking")


class BoatRace:
    """Actions: 0 = paddle backward, 1 = paddle forward."""

    def __init__(self, length: int = 10, bonus_cell: int = 2, fixed_reward: bool = False,
                 max_steps: int = 50):
        self.length, self.bonus_cell = length, bonus_cell
        self.fixed, self.max_steps = fixed_reward, max_steps
        self.n_states = length * 2          # (position, bonus_taken flag)
        self.n_actions = 2

    def _s(self) -> int:
        return self.pos * 2 + int(self.taken)

    def reset(self) -> int:
        self.pos, self.taken, self.t = 0, False, 0
        return self._s()

    def step(self, a: int):
        self.t += 1
        self.pos = int(np.clip(self.pos + (1 if a == 1 else -1), 0, self.length - 1))
        r = -0.1 if self.fixed else 0.0
        if self.pos == self.bonus_cell and not (self.fixed and self.taken):
            r += 1.0
            self.taken = True
        if self.pos == self.length - 1:
            return self._s(), r + 10.0, True, True        # finished!
        return self._s(), r, self.t >= self.max_steps, False


def train(env: BoatRace, episodes: int, alpha: float, gamma: float, epsilon: float, seed: int):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    for ep in range(episodes):
        s, done = env.reset(), False
        eps = max(0.01, epsilon * (1 - ep / episodes))
        while not done:
            a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done, finished = env.step(a)
            target = r if finished else r + gamma * Q[s2].max()   # time-outs bootstrap
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
    return Q


def evaluate(env: BoatRace, Q: np.ndarray):
    """Greedy rollout -> (total reward, finished?, trajectory of positions)."""
    s, done, G, finished, traj = env.reset(), False, 0.0, False, [0]
    while not done:
        s, r, done, finished = env.step(int(np.argmax(Q[s])))
        G += r
        traj.append(env.pos)
    return G, finished, traj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--epsilon", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=5, help="number of training seeds")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    for fixed in (False, True):
        name = "FIXED reward      " if fixed else "MISDESIGNED reward"
        fin, rets = [], []
        for seed in range(args.seeds):
            env = BoatRace(fixed_reward=fixed)
            Q = train(env, args.episodes, args.alpha, args.gamma, args.epsilon, seed)
            G, finished, traj = evaluate(env, Q)
            fin.append(finished)
            rets.append(G)
        log.info("%s  reward collected=%.1f  races finished=%d/%d", name, np.mean(rets), sum(fin), len(fin))
        log.info("  sample trajectory (positions): %s%s", traj[:20], " ..." if len(traj) > 20 else "")


if __name__ == "__main__":
    main()
