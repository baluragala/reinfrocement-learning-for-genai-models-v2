"""Build NOTEBOOKS/01_rl_fundamentals.ipynb with nbformat (v4) and validate it.

Usage:  python MODULE_01/examples/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parents[2] / "NOTEBOOKS" / "01_rl_fundamentals.ipynb"
BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         "(https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/"
         "blob/main/NOTEBOOKS/01_rl_fundamentals.ipynb)")

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

md(BADGE)
md("""
# Module 1 — RL Fundamentals (hands-on)

**Course:** Reinforcement Learning for GenAI Models · **Runtime:** CPU is enough (≈3–5 min total)

### Learning objectives
By the end of this notebook you will be able to:
1. Implement and compare **greedy, ε-greedy and UCB** on a multi-armed bandit ("which product banner to show").
2. Implement **tabular Q-learning** on a custom GridWorld and see how the **discount factor γ** changes values and behaviour.
3. Watch an agent **game a misdesigned reward** (reward hacking) — and fix it.
4. Contrast **supervised imitation** (learning from labels) with **RL** (learning from rewards) — the core reason LLMs get an RL stage after SFT.

> Everything here is pure `numpy` + `matplotlib`. `gymnasium` is used only in one optional cell.
""")
md("## 0. Setup")
code("""
%pip install -q "numpy>=1.24" "matplotlib>=3.7" "gymnasium>=0.29,<1.2"
""")
code("""
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)
np.set_printoptions(precision=3, suppress=True)

try:
    import torch
    print("GPU available:", torch.cuda.is_available(), "(not needed for this notebook)")
except ImportError:
    print("torch not installed - fine, this notebook is CPU/numpy only")
""")

# ---------------- Part A: bandit ----------------
md("""
## Part A — Multi-armed bandit: which product banner should we show?

An e-commerce homepage can show one of 5 banners. Each banner has a **hidden** click-through rate (CTR).
Every impression is one RL step: **action** = banner shown, **reward** = 1 if clicked else 0. There is no state (a *bandit* is a one-state RL problem), which makes it the cleanest place to study **exploration vs exploitation**.

| Strategy | Rule |
|---|---|
| Greedy | always show `argmax Q(a)` |
| ε-greedy | with prob. ε show a random banner, else greedy |
| UCB1 | show `argmax [ Q(a) + c·sqrt(ln t / N(a)) ]` — bonus for rarely tried banners |

Estimates are updated incrementally: $Q(a) \\leftarrow Q(a) + \\frac{1}{N(a)}\\,(r - Q(a))$.
""")
code("""
TRUE_CTR = np.array([0.04, 0.05, 0.11, 0.07, 0.03])   # banners A..E - hidden from the agent
BANNERS = list("ABCDE")

def run_bandit(ctrs, steps, strategy, epsilon=0.1, c=0.5, rng=rng):
    k = len(ctrs); best = int(np.argmax(ctrs))
    q, n = np.zeros(k), np.zeros(k)
    rewards, chose_best = np.zeros(steps), np.zeros(steps)
    for t in range(steps):
        if strategy == "greedy":
            a = int(np.argmax(q))
        elif strategy == "egreedy":
            a = int(rng.integers(k)) if rng.random() < epsilon else int(np.argmax(q))
        elif strategy == "ucb":
            a = t if t < k else int(np.argmax(q + c * np.sqrt(np.log(t + 1) / n)))
        r = float(rng.random() < ctrs[a])
        n[a] += 1
        q[a] += (r - q[a]) / n[a]
        rewards[t], chose_best[t] = r, (a == best)
    return rewards, chose_best, q, n

def compare(strategies, steps=2000, runs=200, **kw):
    out = {}
    for name, strat, params in strategies:
        R = np.zeros((runs, steps)); B = np.zeros((runs, steps))
        for i in range(runs):
            R[i], B[i], _, _ = run_bandit(TRUE_CTR, steps, strat, **params)
        out[name] = (R, B)
        print(f"{name:<14} avg clicks={R.sum(1).mean():6.1f}  regret={TRUE_CTR.max()*steps - R.sum(1).mean():6.1f}"
              f"  best-banner rate (last 500)={100*B[:, -500:].mean():5.1f}%")
    return out

res = compare([("greedy", "greedy", {}),
               ("eps-greedy 0.1", "egreedy", {"epsilon": 0.1}),
               ("UCB c=0.5", "ucb", {"c": 0.5})])
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
steps = 2000
for name, (R, B) in res.items():
    ax[0].plot(R.cumsum(1).mean(0), label=name)
    ax[1].plot(B.mean(0), label=name)
ax[0].plot(np.arange(steps) * TRUE_CTR.max(), "k--", label="oracle (always C)")
ax[0].set(title="Cumulative clicks (avg of 200 runs)", xlabel="impressions", ylabel="clicks")
ax[1].set(title="Fraction of runs showing best banner", xlabel="impressions")
for a in ax: a.legend()
plt.tight_layout(); plt.show()
""")
md("""
**What to notice.** Pure greedy locks onto whichever banner happened to get the first click and almost never discovers banner C — it never *explores*. ε-greedy and UCB both pay a small exploration cost early and then exploit the best banner. The gap between the oracle line and each curve is the **regret**.
""")
md("""
### 🔬 Experiment A
1. Change `epsilon` to `0.01`, `0.05`, `0.3`. Which wins at 2,000 steps? At 20,000?
2. Change UCB `c` to `0.1` and `2.0`.
3. Make the problem harder: `TRUE_CTR = np.array([0.050, 0.052, 0.055, 0.051, 0.049])`. What happens to everyone's best-banner rate?
""")
code("""
# Experiment A playground
res_eps = compare([(f"eps={e}", "egreedy", {"epsilon": e}) for e in [0.01, 0.05, 0.1, 0.3]], runs=100)
""")

# ---------------- Part B: Q-learning ----------------
md("""
## Part B — Tabular Q-learning on a custom GridWorld

```
S . . . .      S start, G goal (+10), X pit (-10), # wall
. # . X .      every other step costs -0.1
. # . . .
. . . # .
X . . . G
```

Q-learning update (off-policy TD control):

$$Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,\\big[\\,r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\,\\big]$$

The **discount factor γ** decides how much future reward is worth today: return $G_t = \\sum_k \\gamma^k r_{t+k+1}$.
""")
code("""
GRID = ["S....",
        ".#.X.",
        ".#...",
        "...#.",
        "X...G"]
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = ["↑", "→", "↓", "←"]

class GridWorld:
    def __init__(self, grid=GRID, step_reward=-0.1, goal_reward=10.0, pit_reward=-10.0, max_steps=100):
        self.grid, self.h, self.w = grid, len(grid), len(grid[0])
        self.step_reward, self.goal_reward, self.pit_reward, self.max_steps = step_reward, goal_reward, pit_reward, max_steps
        self.start = next((r, c) for r in range(self.h) for c in range(self.w) if grid[r][c] == "S")
        self.n_states, self.n_actions = self.h * self.w, 4
    def reset(self):
        self.pos, self.t = self.start, 0
        return self.pos[0] * self.w + self.pos[1]
    def step(self, a):
        self.t += 1
        r, c = self.pos[0] + ACTIONS[a][0], self.pos[1] + ACTIONS[a][1]
        if 0 <= r < self.h and 0 <= c < self.w and self.grid[r][c] != "#":
            self.pos = (r, c)
        s = self.pos[0] * self.w + self.pos[1]
        cell = self.grid[self.pos[0]][self.pos[1]]
        if cell == "G": return s, self.goal_reward, True
        if cell == "X": return s, self.pit_reward, True
        return s, self.step_reward, self.t >= self.max_steps

def q_learning(env, episodes=3000, alpha=0.1, gamma=0.9, epsilon=0.3, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions)); returns = []
    for ep in range(episodes):
        s, done, G = env.reset(), False, 0.0
        eps = max(0.01, epsilon * (1 - ep / episodes))           # decay exploration
        while not done:
            a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s, G = s2, G + r
        returns.append(G)
    return Q, returns

def show_policy(env, Q, ax, title):
    V = Q.max(1).reshape(env.h, env.w).copy()
    for r in range(env.h):
        for c in range(env.w):
            if env.grid[r][c] in "#GX": V[r, c] = np.nan
    ax.imshow(V, cmap="viridis")
    for r in range(env.h):
        for c in range(env.w):
            ch = env.grid[r][c]
            txt = ch if ch in "#GX" else ARROWS[int(np.argmax(Q[r * env.w + c]))]
            ax.text(c, r, txt, ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])

env = GridWorld()
Q, rets = q_learning(env, gamma=0.9)
print("V(start) =", Q[env.reset()].max().round(2), "| mean return of last 100 episodes:", np.mean(rets[-100:]).round(2))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
show_policy(env, Q, ax[0], "Greedy policy & V(s), gamma=0.9")
ax[1].plot(np.convolve(rets, np.ones(50) / 50, mode="valid")); ax[1].set(title="Episode return (moving avg 50)", xlabel="episode")
plt.tight_layout(); plt.show()
""")
md("""
### Discount-factor experiment
Same environment, different γ. Watch **V(start)** — the agent's estimate of how good the start is — and the policy arrows.
""")
code("""
gammas = [0.5, 0.9, 0.99]
fig, ax = plt.subplots(1, len(gammas), figsize=(4 * len(gammas), 4))
for i, g in enumerate(gammas):
    Qg, rets_g = q_learning(GridWorld(), gamma=g)
    print(f"gamma={g:<5} V(start)={Qg[0].max():6.2f}   mean return last 100 eps={np.mean(rets_g[-100:]):.2f}")
    show_policy(GridWorld(), Qg, ax[i], f"gamma={g}")
plt.tight_layout(); plt.show()
""")
md("""
**What to notice.** With γ = 0.5 the +10 goal 8 steps away is worth only about $10 \\cdot 0.5^7 \\approx 0.08$ today — less than the accumulated step costs — so V(start) is ≈ 0 or negative: the agent is *myopic*. With γ → 1 the distant goal dominates. In this small deterministic grid all γ values still find the 8-step path, but in the challenge below a short-sighted agent will make a different choice.

> **LLM link:** in RLHF the "episode" is a generated response and the reward usually arrives only at the end (sparse, delayed) — exactly the setting where γ and credit assignment matter. Most LLM RL setups use γ = 1 within one response.
""")
md("""
### (Optional) The same algorithm on Gymnasium `FrozenLake-v1`
Gymnasium is the standard RL environment API: `obs, info = env.reset()` and `obs, reward, terminated, truncated, info = env.step(action)`.
""")
code("""
try:
    import gymnasium as gym
    fl = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)
    Qf = np.zeros((fl.observation_space.n, fl.action_space.n))
    frng = np.random.default_rng(0)
    for ep in range(2000):
        s, _ = fl.reset(seed=int(frng.integers(1e6)))
        done = False
        eps = max(0.05, 1 - ep / 1000)
        while not done:
            a = fl.action_space.sample() if frng.random() < eps else int(np.argmax(Qf[s]))
            s2, r, term, trunc, _ = fl.step(a)
            Qf[s, a] += 0.1 * (r + 0.95 * Qf[s2].max() * (not term) - Qf[s, a])
            s, done = s2, term or trunc
    wins = 0
    for _ in range(100):
        s, _ = fl.reset(); done = False
        while not done:
            s, r, term, trunc, _ = fl.step(int(np.argmax(Qf[s]))); done = term or trunc
        wins += int(r)
    print(f"FrozenLake (non-slippery) greedy success rate: {wins}/100")
    print(np.array([["←↓→↑"[int(np.argmax(Qf[i]))] for i in range(16)]]).reshape(4, 4))
except ImportError:
    print("gymnasium not installed - skip this optional cell")
""")
md("""
### 🔬 Experiment B
1. Set `step_reward=0.0`. Does the agent still take the shortest path when γ = 0.99? When γ = 1.0? Why?
2. Try `alpha` in {0.01, 0.5}. How does learning speed / stability change?
3. Set `epsilon=0.0` (no exploration). Does Q-learning still find the goal?
4. In FrozenLake set `is_slippery=True`. What happens to the success rate and why?
""")
code("""
# Experiment B playground
for sr in [-0.1, 0.0]:
    for g in [0.99, 1.0]:
        Qx, _ = q_learning(GridWorld(step_reward=sr), gamma=g)
        e = GridWorld(step_reward=sr); s, done, n = e.reset(), False, 0
        while not done:
            s, _, done = e.step(int(np.argmax(Qx[s]))); n += 1
        print(f"step_reward={sr:<5} gamma={g:<5} greedy path length={n}  ended at {e.grid[e.pos[0]][e.pos[1]]}")
""")

# ---------------- Part C: reward hacking ----------------
md("""
## Part C — Reward hacking: the boat that never finishes the race

Inspired by OpenAI's *CoastRunners* example: a boat should finish a race, but the score rewards hitting turbo targets that **respawn**. The agent learned to circle forever collecting targets.

Our version: a 10-cell track, start at 0, finish at 9 (+10, episode ends). A turbo bonus at cell 2 pays **+1 every time it is entered**. Same Q-learning, two reward functions:

* **Misdesigned:** bonus respawns, no step cost.
* **Fixed:** bonus collectable once per race (tracked in the state) + −0.1 per step.

We then measure the thing we *actually* care about: **did the boat finish?**
""")
code("""
class BoatRace:
    def __init__(self, length=10, bonus_cell=2, fixed_reward=False, max_steps=50):
        self.length, self.bonus_cell, self.fixed, self.max_steps = length, bonus_cell, fixed_reward, max_steps
        self.n_states, self.n_actions = length * 2, 2           # state = (position, bonus_taken)
    def _s(self): return self.pos * 2 + int(self.taken)
    def reset(self):
        self.pos, self.taken, self.t = 0, False, 0
        return self._s()
    def step(self, a):                                          # 0 = back, 1 = forward
        self.t += 1
        self.pos = int(np.clip(self.pos + (1 if a == 1 else -1), 0, self.length - 1))
        r = -0.1 if self.fixed else 0.0
        if self.pos == self.bonus_cell and not (self.fixed and self.taken):
            r += 1.0; self.taken = True
        if self.pos == self.length - 1:
            return self._s(), r + 10.0, True, True
        return self._s(), r, self.t >= self.max_steps, False

def train_boat(env, episodes=3000, alpha=0.2, gamma=0.95, epsilon=0.5, seed=0):
    rng = np.random.default_rng(seed); Q = np.zeros((env.n_states, 2))
    for ep in range(episodes):
        s, done = env.reset(), False
        eps = max(0.01, epsilon * (1 - ep / episodes))
        while not done:
            a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done, finished = env.step(a)
            Q[s, a] += alpha * ((r if finished else r + gamma * Q[s2].max()) - Q[s, a])
            s = s2
    return Q

def rollout(env, Q):
    s, done, G, fin, traj = env.reset(), False, 0.0, False, [0]
    while not done:
        s, r, done, fin = env.step(int(np.argmax(Q[s]))); G += r; traj.append(env.pos)
    return G, fin, traj

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for i, fixed in enumerate([False, True]):
    env = BoatRace(fixed_reward=fixed)
    results = [rollout(env, train_boat(env, seed=sd)) for sd in range(5)]
    name = "FIXED" if fixed else "MISDESIGNED"
    print(f"{name:<12} proxy reward collected={np.mean([r[0] for r in results]):5.1f}   races finished={sum(r[1] for r in results)}/5")
    ax[i].plot(results[0][2], marker="o"); ax[i].axhline(9, color="g", ls="--", label="finish line")
    ax[i].axhline(2, color="orange", ls=":", label="bonus cell"); ax[i].set(title=f"{name} reward: boat position", xlabel="time step")
    ax[i].legend()
ax[0].set_ylabel("position on track"); plt.tight_layout(); plt.show()
""")
md("""
**What to notice.** Under the misdesigned reward the agent earns *more* reward (≈25 vs ≈10) while completely failing the real objective — it oscillates between cells 1 and 2. The optimiser did nothing wrong; **the reward was wrong**. With γ = 0.95, looping is worth about $1/(1-0.95^2) \\approx 10.3$ from cell 1, while finishing from cell 2 is worth only $0.95^6 \\cdot 10 \\approx 7.4$.

> **LLM link:** the same thing happens when a reward model prefers longer answers (verbosity hacking), or when a "tests pass" reward is satisfied by deleting the tests. Modules 3–5 return to this with KL penalties and reward-model evaluation.
""")
md("""
### 🔬 Experiment C
1. Keep the respawning bonus but lower γ to 0.5. Does the hack survive? (Compute the two values by hand first.)
2. Keep the respawning bonus but raise the finish reward to 50. What is the smallest finish reward that makes finishing optimal at γ = 0.95?
3. Remove the bonus entirely (sparse reward: finish only). Does learning still succeed? Is it slower?
""")

# ---------------- Part D: RL vs SL ----------------
md("""
## Part D — Supervised imitation vs RL: why SFT is not enough

Three user segments see one of three banners. A human merchandiser labelled the "right" banner per segment — but they are **wrong for one segment**. Supervised learning (think: SFT) learns to reproduce the labels. RL (a contextual ε-greedy bandit) learns from **click rewards** and can discover something better than its teacher.
""")
code("""
SEGMENTS = ["students", "professionals", "retirees"]
CTR = np.array([[0.10, 0.04, 0.03],     # rows: segment, cols: banner 0/1/2   (hidden truth)
                [0.03, 0.06, 0.12],
                [0.02, 0.09, 0.05]])
expert_label = {0: 0, 1: 1, 2: 1}       # merchandiser's choice: wrong for 'professionals' (best is 2)

# --- Supervised: 300 labelled examples with 10% label noise -> learn majority label per segment
drng = np.random.default_rng(1)
X = drng.integers(3, size=300)
y = np.array([expert_label[x] if drng.random() > 0.1 else drng.integers(3) for x in X])
sl_policy = {s: int(np.bincount(y[X == s], minlength=3).argmax()) for s in range(3)}

# --- RL: contextual epsilon-greedy, learns only from click rewards
q, n = np.zeros((3, 3)), np.zeros((3, 3))
for t in range(20000):
    s = drng.integers(3)
    a = drng.integers(3) if drng.random() < 0.1 else int(np.argmax(q[s]))
    r = float(drng.random() < CTR[s, a])
    n[s, a] += 1; q[s, a] += (r - q[s, a]) / n[s, a]
rl_policy = {s: int(np.argmax(q[s])) for s in range(3)}

print(f"{'segment':<14}{'SL (imitation)':>16}{'RL (reward)':>14}{'optimal':>10}")
for s in range(3):
    print(f"{SEGMENTS[s]:<14}{sl_policy[s]:>16}{rl_policy[s]:>14}{int(CTR[s].argmax()):>10}")
exp_ctr = lambda pol: np.mean([CTR[s, pol[s]] for s in range(3)])
print(f"\\nExpected CTR  SL={exp_ctr(sl_policy):.3f}   RL={exp_ctr(rl_policy):.3f}   optimal={CTR.max(1).mean():.3f}")
""")
md("""
**What to notice.** SL faithfully copies the expert — including the mistake — so it can never be better than its labels. RL never saw a label; it only saw clicks, and it found the better banner for professionals. This is the core argument for RL after SFT in LLMs: SFT teaches the model to *imitate* good responses; RL lets it *optimise* toward responses that score higher than the demonstrations — for better (helpfulness) or worse (reward hacking, Part C).

| | Supervised / SFT | RL |
|---|---|---|
| Signal | correct label per input | scalar reward for the chosen action |
| Ceiling | quality of the labels | quality of the reward |
| Exploration | none needed | essential |
| Failure mode | copies label errors | games the reward |
""")

# ---------------- wrap up ----------------
md("""
## Key takeaways
- RL = learn a **policy** by trial and error to maximise **discounted return**, not immediate reward.
- **Exploration** is not optional: greedy agents get stuck (Part A).
- **γ** controls how far-sighted the agent is (Part B); Q-learning bootstraps from its own estimates.
- The agent optimises **exactly what you reward**, not what you meant (Part C).
- SL/SFT is capped by its labels; RL is capped by its reward (Part D). That is why modern LLM pipelines are **pretrain → SFT → RL**.
""")
md("""
## Exercises

### Intermediate
1. **Optimistic initialisation.** Initialise the bandit estimates `q = np.ones(k)` with the *greedy* strategy. Does greedy now explore? Why?
   <details><summary>Hint</summary>Every untried banner looks perfect (CTR = 1) until it is tried and its estimate drops.</details>
2. **Risky shortcut.** Modify `GRID` so there is a short path to G that passes next to a pit, and a longer safe path. Make the environment slippery (with prob. 0.2 the action is replaced by a random one). Which γ / step_reward combinations choose the risky path?
   <details><summary>Hint</summary>Add a `slip` parameter in `step`: `if rng.random() < slip: a = rng.integers(4)`.</details>

### Advanced
3. **SARSA vs Q-learning.** Implement SARSA (on-policy: target uses the action actually taken next) on the risky-shortcut grid with ε = 0.1 fixed. Compare the learned paths with Q-learning (the classic *cliff walking* result).
   <details><summary>Hint</summary>Choose `a2` with ε-greedy before the update; target = `r + gamma * Q[s2, a2]`.</details>
4. **Reward shaping without hacking.** Fix the boat race *without* removing the respawning bonus by using potential-based shaping $F(s,s') = \\gamma\\,\\Phi(s') - \\Phi(s)$ with $\\Phi(s) = $ position. Verify the boat finishes and explain why potential-based shaping cannot create loops (Ng et al., 1999).
   <details><summary>Hint</summary>Use the shaping term as the *only* intermediate reward (replace the bonus with it) — a loop returns to the same state, so its shaping terms sum to roughly zero.</details>
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
})
nbformat.validate(nb)
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print(f"Wrote {OUT} ({len(cells)} cells) - nbformat validation passed")
