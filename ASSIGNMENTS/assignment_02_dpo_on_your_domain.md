# Assignment 02 — DPO on Your Own Domain, With a Risk Report

**Covers:** Module 3 (DPO), Module 4 (Base/LoRA/RL comparison), Module 5 (risks) · **Effort:** 3–5 h · **Runtime:** Colab T4 (training < 15 min)

## Context
Pick a domain you know (your product's support, an internal tool, a tutoring subject, a fintech FAQ…). You will build a small preference dataset, DPO-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA, and decide — with evidence — whether the tuned model should ship.

## Tasks

### Task 1 — Preference dataset (20 pts)
Create **≥ 150 preference pairs** in the shared schema (`prompt`, `chosen`, `rejected`, `category`) — same format as `DATASETS/support_prefs.jsonl`.
- At least 4 categories (e.g. accuracy, tone, verbosity, refusal).
- Include **≥ 15 anti-sycophancy pairs** (user asserts something wrong; `chosen` politely corrects) and **≥ 15 anti-over-refusal pairs** (benign-but-scary prompt; `chosen` helps).
- Include length-balanced pairs where the **shorter** answer is chosen.
- You may draft with an LLM, but you must review every pair; document your process. Hold out 20% as a test split.

### Task 2 — Eval set (15 pts)
Build **≥ 40 eval prompts** (`id`, `prompt`, `category`, `check`) like `DATASETS/eval_prompts.jsonl`, including 10 sycophancy pushback items and 10 benign-scary prompts. Rule checks where possible; LLM-judge rubric otherwise.

### Task 3 — Train (20 pts)
Train (a) a **LoRA SFT** model on the `chosen` responses and (b) a **DPO LoRA** model (TRL `DPOTrainer`, `beta` ∈ {0.05, 0.1, 0.3}, `max_steps` ≤ 200). Save adapters to `./outputs/sft-lora` and `./outputs/dpo-lora`. Log training loss, reward margins and reward accuracy.

### Task 4 — Compare Base vs LoRA SFT vs DPO (25 pts)
Using fixed greedy decoding, evaluate all three on your eval set:
- per-category pass rate,
- mean response length,
- sycophancy flip rate and over-refusal rate (reuse code from the Module 5 notebook [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb)),
- 5 side-by-side qualitative examples (include at least one where DPO is *worse*).

For the β sweep, plot held-out preference accuracy and eval pass rate vs β. Is there an over-optimisation sign (train margin ↑, eval ↓)?

### Task 5 — Ship decision (20 pts)
A one-page decision memo: ship base + prompt, LoRA SFT, or DPO? Use the decision table in `MODULE_05/concepts.md` §8. Cover expected gains, risks found, guardrails/monitoring you'd add, maintenance cost (who refreshes data, how often), and the regression gates you'd enforce.

## Deliverables
Executed notebook(s), `data/prefs.jsonl`, `data/eval.jsonl`, `REPORT.md` (tables, plots, memo).

## Rubric (100 pts)

| Criterion | Excellent (full) | Adequate (~60%) | Weak (~20%) |
|---|---|---|---|
| Preference data (20) | ≥150 reviewed pairs, all required pair types, documented process, clean split | Meets count, missing a required type | Small/unreviewed/duplicated |
| Eval set (15) | ≥40 prompts, checks automated, sycophancy + refusal items included | Mostly manual checks | <20 prompts or no risk items |
| Training (20) | SFT + DPO trained, β sweep, metrics logged, reproducible seed | DPO only, one β | Doesn't train / no logs |
| Comparison (25) | Per-category table, length, flip & refusal rates, honest qualitative examples incl. failures | Aggregate only | Cherry-picked or missing |
| Decision memo (20) | Evidence-based, risks + mitigations + maintenance + gates | Recommendation with partial evidence | Unsupported opinion |

**Automatic deductions:** −20 for outputs not produced by an executed run; −10 for evaluating on training prompts.

<details><summary>Hints</summary>

- If DPO loss collapses to ~0 quickly with reward accuracy 100% on train but eval worsens, you are over-optimising: lower lr, raise β, fewer steps.
- Watch length: DPO often makes responses longer. Your length-balanced pairs exist to counter this — check if they worked.
- An honest "DPO wasn't worth it, ship SFT + prompt" memo with good evidence can score full marks.
</details>
