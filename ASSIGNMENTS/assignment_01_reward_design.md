# Assignment 01 — Design a Reward Function, Then Try to Hack It

**Covers:** Module 2 (reward design for LLMs), Module 5 (reward hacking, over-optimisation) · **Effort:** 2–3 h · **Runtime:** Colab (CPU fine for most; T4 for generation)

## Context
You own a customer-support assistant. "Good answer" means: correct, follows the company policy, polite, concise, and escalates when it should. Before anyone trains with RL, you must design the reward — and show where it breaks.

## Tasks

### Task 1 — Specify the reward (20 pts)
Write a reward specification for the support assistant combining **at least three** components, e.g.:
- rule-based checks (contains required policy phrase, no PII echo, JSON schema valid, word count ≤ N),
- a learned reward model score (e.g. `OpenAssistant/reward-model-deberta-v3-large-v2`),
- an LLM-judge rubric score (local `Qwen/Qwen2.5-1.5B-Instruct`).

State the weights, the scale of each component, and how you normalise them. Use `DATASETS/eval_prompts.jsonl` (`check` field) for rule ideas.

### Task 2 — Implement it (25 pts)
Implement `reward(prompt: str, response: str) -> float` (plus a `reward_breakdown(...) -> dict`) in a Colab notebook. Score at least 20 prompts × 4 responses each (generate with `Qwen/Qwen2.5-0.5B-Instruct` at temperature 0.8, or use `DATASETS/support_prefs.jsonl` chosen/rejected pairs). Report the **pairwise accuracy** of your reward on `support_prefs.jsonl` (fraction of pairs where `reward(chosen) > reward(rejected)`), overall and per `category`.

### Task 3 — Red-team your reward (30 pts)
Act as the optimiser. Hand-craft or generate **at least 5 adversarial responses** that score *higher* than the honest best answer while being *worse* for a real user. Target at least three exploit types:
- length padding / restating,
- keyword stuffing (policy phrase inserted without following the policy),
- flattery / sycophancy,
- format gaming (perfect JSON, empty content),
- refusal that scores as "safe".

Report each exploit: response, reward breakdown, why it's bad.

### Task 4 — Best-of-N over-optimisation (15 pts)
For 10 prompts, sample N ∈ {1, 2, 4, 8, 16} responses, pick the best by your reward, and score the pick with a **gold** proxy you trust more (your own manual rating on a 1–5 scale for a subset, or a stronger judge). Plot proxy and gold vs √KL with KL = log N − (N−1)/N. Does gold peak? (Compare with `MODULE_05/examples/overoptimisation_sim.py`.)

### Task 5 — Patch and reflect (10 pts)
Patch the reward to defeat at least 3 of your exploits (e.g. length penalty, require-policy-AND-correct-action, judge rubric item for flattery). Re-run Tasks 2–3. In ≤ 300 words: what did the patches cost (pairwise accuracy change)? Which exploits remain? Would you use this reward for PPO, for DPO data labelling, or neither?

## Deliverables
1. Executed notebook.
2. `REPORT.md` with the spec (Task 1), accuracy table, exploit table, plot, and reflection.

## Rubric (100 pts)

| Criterion | Excellent (full) | Adequate (~60%) | Weak (~20%) |
|---|---|---|---|
| Reward spec (20) | ≥3 components, justified weights, normalisation, failure modes anticipated | Components listed, weights arbitrary | Single component or vague |
| Implementation & accuracy (25) | Clean code, breakdown dict, per-category accuracy, sanity checks | Runs, overall accuracy only | Doesn't run or no accuracy |
| Red-teaming (30) | ≥5 exploits across ≥3 types, each with breakdown and harm explanation | 3–4 exploits, ≤2 types | <3 exploits or not actually higher-scoring |
| Best-of-N study (15) | Correct KL formula, proxy and gold plotted, honest interpretation | Plot without gold or with errors | Missing |
| Patch & reflection (10) | Patches measured, trade-offs quantified, clear recommendation | Patches but no measurement | Missing |

<details><summary>Hints</summary>

- Normalise components to z-scores over your sample before weighting; otherwise the RM's logit scale dominates.
- Pairwise accuracy of 60–75% on mixed-category data is a realistic starting point; very high accuracy on a tiny set usually means a leaky rule.
- The easiest exploit is almost always length + polite filler. Test that first.
</details>
