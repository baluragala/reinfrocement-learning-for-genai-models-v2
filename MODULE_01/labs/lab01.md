# Lab 01: Bandits, Q-learning and Reward Hacking

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/01_rl_fundamentals.ipynb) `NOTEBOOKS/01_rl_fundamentals.ipynb`

## Objective
Build hands-on intuition for the core RL ideas used later with LLMs:
1. Exploration vs exploitation (bandit: which product banner to show).
2. Discounted return and value propagation (tabular Q-learning on a GridWorld).
3. Reward hacking (an agent that games a misdesigned reward).
4. Why learning from rewards can beat imitating labels (RL vs supervised).

## Prerequisites
- Python and NumPy basics. Module 1 concepts (`MODULE_01/concepts.md`) sections 1.1–1.5.
- A Google account for Colab, **or** a local Python 3.10+ with `numpy`, `matplotlib` (`gymnasium` is optional).
- No GPU needed. A CPU runtime is fine.

## Time
**25–30 minutes** (about 15 min core steps, 10–15 min experiments and challenges).

---

## Steps

### Step 1: Open the notebook in Colab (2 min)
1. Click the **Open in Colab** badge above.
2. `Runtime → Change runtime type → CPU` (a GPU is not needed).
3. Run the **Setup** cells (`%pip install ...` and imports). You should see `GPU available: False (not needed ...)` or `True`. Both are fine.

### Step 2: Part A, the bandit (5 min)
1. Run the Part A cells. The agent chooses one of 5 banners per impression; reward = click.
2. Read the printed summary and the two plots (cumulative clicks, best-banner rate).

**Illustrative expected output (not from an executed run).** Your numbers will vary slightly:
```text
greedy         avg clicks=  ~80   regret= ~140  best-banner rate (last 500)=   ~0%
eps-greedy 0.1 avg clicks= ~175   regret=  ~45  best-banner rate (last 500)= ~75%
UCB c=0.5      avg clicks= ~174   regret=  ~46  best-banner rate (last 500)= ~74%
```
(For reference, the authors' local execution printed greedy 79.6 / eps-greedy 173.2 / UCB 173.6 clicks.)

### Step 3: Part B, Q-learning and γ (6 min)
1. Run the GridWorld cells. Look at the policy-arrow heatmap and the learning curve.
2. Run the **discount-factor experiment**. Note V(start) for γ = 0.5, 0.9 and 0.99.
3. (Optional) Run the Gymnasium FrozenLake cell.

**Illustrative expected output (not from an executed run):**
```text
gamma=0.5   V(start)= ~-0.1   mean return last 100 eps=~9.3
gamma=0.9   V(start)=  ~4.3   mean return last 100 eps=~9.3
gamma=0.99  V(start)=  ~8.6   mean return last 100 eps=~9.3
```

### Step 4: Part C, reward hacking (5 min)
1. Run the boat-race cell. Compare the **proxy reward collected** with **races finished**.
2. Look at the trajectory plots: the misdesigned agent oscillates between cells 1 and 2.

**Illustrative expected output (not from an executed run):**
```text
MISDESIGNED  proxy reward collected= ~25   races finished=0/5
FIXED        proxy reward collected= ~10   races finished=5/5
```

### Step 5: Part D, RL vs supervised (3 min)
Run the cell. The supervised policy copies the merchandiser's wrong choice for *professionals*. RL finds banner 2 from clicks alone (expected CTR about 0.08 for SL vs about 0.10 for RL).

### Optional: run the standalone scripts locally
```bash
cd course-material/MODULE_01/examples
python bandit.py --steps 2000 --runs 200 --epsilon 0.1 --plot bandit.png
python q_learning_gridworld.py --gammas 0.5 0.9 0.99
python reward_hacking.py --episodes 3000 --gamma 0.95
```

---

## Validation checklist
- [ ] In Part A, ε-greedy and UCB both earn **at least 2× the clicks** of greedy.
- [ ] In Part B, V(start) **increases with γ** and the greedy path reaches **G in 8 steps**.
- [ ] In Part C, the misdesigned agent collects **more** reward but finishes **0** races, and the fixed agent finishes all races.
- [ ] In Part D, RL picks banner **2** for *professionals* and SL picks banner **1**.
- [ ] You can explain each result in one sentence using the words *exploration*, *discount*, *proxy reward*, *imitation*.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: gymnasium` | Re-run the `%pip` cell, or skip the optional FrozenLake cell (it catches the ImportError). |
| Plots don't show locally | Add `%matplotlib inline`, or run scripts with `--plot file.png`. |
| Numbers differ from the illustrative output | Expected: RL is stochastic. Compare trends, not exact values. Keep `SEED` fixed for repeatability. |
| Q-learning agent wanders and never reaches G | Check that ε decays, that `alpha` is not 0, and that you didn't set `epsilon=0` with all-zero Q. |
| Bandit cell is slow | Reduce `runs` to 50 in `compare(...)`. |
| FrozenLake success is 0 with `is_slippery=True` | Expected with few episodes: increase to 10,000 episodes and use γ = 0.99. |

## Experiments to try
1. **Bandit:** sweep `epsilon` ∈ {0.01, 0.05, 0.1, 0.3} at 2,000 and at 20,000 steps. Why does the best ε change with the horizon?
2. **GridWorld:** set `step_reward=0.0`. Does the path get longer or stay the same? Try γ = 1.0.
3. **Reward hacking:** lower γ to 0.5 with the misdesigned reward. Predict the outcome first using `1/(1−γ²)` vs `γ⁶·10`.
4. **RL vs SL:** raise label noise from 10% to 40%. Does SL change its answer? Does RL care?

## Challenges

### Challenge 1 (intermediate): optimistic greedy
Initialise the bandit's `q = np.ones(k)` and use the **greedy** strategy. Show on the cumulative-click plot that it now competes with ε-greedy.
<details><summary>Hint</summary>Add an `init` argument to `run_bandit`. Every untried arm looks like CTR = 1 until it is sampled, so greedy is forced to try them all.</details>

### Challenge 2 (advanced): fix the boat without removing the bonus
Keep the respawning +1 bonus but add **potential-based shaping** `F = γ·Φ(s') − Φ(s)` with `Φ(s) = position`. Does the boat finish? Then try a non-potential shaping (e.g. +0.5 for any forward move): can you create a *new* hack?
<details><summary>Hint</summary>The respawning bonus still pays +1 per 2 steps, so shaping alone may not beat it. Combine shaping with a higher finish reward, or make the bonus one-time. Explain using the 1/(1−γ²) loop value. Potential-based shaping preserves the optimal policy (Ng et al., 1999), so it can't *fix* a wrong base reward. It only speeds up learning of whatever the base reward makes optimal.</details>
