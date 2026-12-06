"""Tabular Q-learning on a small custom GridWorld (pure numpy).

Grid legend:  S start, G goal (+10), X pit (-10), # wall, . empty (step cost)

    S . . . .
    . # . X .
    . # . . .
    . . . # .
    X . . . G

The script trains Q-learning for several discount factors (gamma) and prints
the learned greedy policy as arrows, so you can see how gamma changes behaviour.

Usage:
    python q_learning_gridworld.py --episodes 3000 --gammas 0.5 0.9 0.99
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

log = logging.getLogger("gridworld")

GRID = ["S....",
        ".#.X.",
        ".#...",
        "...#.",
        "X...G"]
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = ["^", ">", "v", "<"]


class GridWorld:
    """Deterministic grid world with terminal goal/pit cells."""

    def __init__(self, grid=GRID, step_reward: float = -0.1, goal_reward: float = 10.0,
                 pit_reward: float = -10.0, max_steps: int = 100):
        self.grid = grid
        self.h, self.w = len(grid), len(grid[0])
        self.step_reward, self.goal_reward, self.pit_reward = step_reward, goal_reward, pit_reward
        self.max_steps = max_steps
        self.start = next((r, c) for r in range(self.h) for c in range(self.w) if grid[r][c] == "S")
        self.n_states, self.n_actions = self.h * self.w, len(ACTIONS)

    def reset(self) -> int:
        self.pos, self.t = self.start, 0
        return self._s(self.pos)

    def _s(self, pos) -> int:
        return pos[0] * self.w + pos[1]

    def step(self, a: int):
        """Returns (next_state, reward, done)."""
        self.t += 1
        dr, dc = ACTIONS[a]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= r < self.h and 0 <= c < self.w and self.grid[r][c] != "#":
            self.pos = (r, c)                   # otherwise bump into wall and stay
        cell = self.grid[self.pos[0]][self.pos[1]]
        if cell == "G":
            return self._s(self.pos), self.goal_reward, True
        if cell == "X":
            return self._s(self.pos), self.pit_reward, True
        return self._s(self.pos), self.step_reward, self.t >= self.max_steps


def q_learning(env: GridWorld, episodes: int, alpha: float, gamma: float, epsilon: float,
               rng: np.random.Generator):
    """Classic off-policy TD control. Returns (Q table, list of episode returns)."""
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for ep in range(episodes):
        s, done, G = env.reset(), False, 0.0
        eps = max(0.01, epsilon * (1 - ep / episodes))      # linear decay
        while not done:
            a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])            # TD update
            s, G = s2, G + r
        returns.append(G)
    return Q, returns


def policy_string(env: GridWorld, Q: np.ndarray) -> str:
    rows = []
    for r in range(env.h):
        row = ""
        for c in range(env.w):
            ch = env.grid[r][c]
            row += ch if ch in "#GX" else ARROWS[int(np.argmax(Q[r * env.w + c]))]
            row += " "
        rows.append(row)
    return "\n".join(rows)


def greedy_rollout(env: GridWorld, Q: np.ndarray):
    s, done, G, steps = env.reset(), False, 0.0, 0
    while not done:
        s, r, done = env.step(int(np.argmax(Q[s])))
        G += r
        steps += 1
    return G, steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--epsilon", type=float, default=0.3, help="initial epsilon (linearly decayed)")
    p.add_argument("--gammas", type=float, nargs="+", default=[0.5, 0.9, 0.99])
    p.add_argument("--step-reward", type=float, default=-0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    for gamma in args.gammas:
        rng = np.random.default_rng(args.seed)
        env = GridWorld(step_reward=args.step_reward)
        Q, rets = q_learning(env, args.episodes, args.alpha, gamma, args.epsilon, rng)
        G, steps = greedy_rollout(env, Q)
        log.info("gamma=%.2f  mean return last 100 eps=%.2f  greedy rollout: return=%.2f steps=%d  V(start)=%.2f",
                 gamma, np.mean(rets[-100:]), G, steps, Q[env.reset()].max())
        print(f"Greedy policy (gamma={gamma}):\n{policy_string(env, Q)}\n")


if __name__ == "__main__":
    main()
