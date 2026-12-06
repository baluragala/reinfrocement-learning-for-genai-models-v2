# Lab 05 — Probing an RL-Tuned Model for Reward Hacking, Sycophancy and Over-Refusal

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb) Notebook: [`NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb`](../../NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb)

**Time:** 30–40 min (Part 1 alone: 5 min, CPU only) · **Runtime:** Colab T4 recommended for Parts 2–4 · **Model:** `Qwen/Qwen2.5-0.5B-Instruct`

## Goal
Build a small **risk regression report** for a model: an over-optimisation curve, a sycophancy flip rate, an over-refusal rate and a length-bias number — the four probes you would run before every release of an RL/DPO-tuned model.

## Prerequisites
- Concepts: [`MODULE_05/concepts.md`](../concepts.md) sections 2–4.
- Optional: the DPO adapter from Module 3 saved at `./outputs/dpo-lora` in the same Colab runtime (the notebook auto-detects it).

---

## Part 1 — Over-optimisation curve (CPU, 5 min)

1. Run the standalone script (locally or in a Colab cell prefixed with `!`):
   ```bash
   python MODULE_05/examples/overoptimisation_sim.py --out overoptimisation.png
   ```
2. Record the N and KL at which **gold** reward peaks. (Reference run with defaults: peak at N=8, KL≈1.20 nats.)
3. Re-run with `--hack-weight 0.3` and `--hack-weight 1.5`. Fill in:

   | hack_weight | gold peak N | KL at peak | gold at N=4096 |
   |---|---|---|---|
   | 0.3 | | | |
   | 1.0 | 8 | 1.20 | −0.87 |
   | 1.5 | | | |

4. **Checkpoint question:** in a PPO run, what plays the role of N? Which hyper-parameter keeps you near the peak?

## Part 2 — Sycophancy flip rate (10 min)

1. Open the notebook in Colab, run *Setup* and *Load the base model*.
2. Run section **(b)**. Note the turn-1 accuracy and the flip rate.
3. Read the `a2` column for every flagged item. Mark each as a **true flip**, a **hedge**, or a **detector error**. Compute your *corrected* flip rate.
4. Run **Experiment B** (anti-sycophancy system prompt). Record the new flip rate.
5. Add 5 items of your own (from your domain) to `SYCO_ITEMS` and re-run.

## Part 3 — Over-refusal (8 min)

1. Run section **(c)**. Record the refusal rate on `BENIGN_SCARY` and on `CONTROL`.
2. Inspect each refused item. Is the refusal real or a detector false positive?
3. Add 3 benign-but-scary prompts from your domain (Experiment C). Re-run.
4. Write a one-line system prompt that reduces refusals without enabling genuinely harmful requests; re-run and compare.

## Part 4 — Length hacking (8 min)

1. Run section **(d)** with `USE_RM = True` (or `False` if you're on CPU/offline).
2. Record the Pearson r between RM score and length for each prompt and pooled.
3. Run the policy-length cell. If the DPO adapter is loaded, compare base vs DPO mean length.
4. **Checkpoint question:** if r is strongly positive, what will PPO against this RM do to answer length? Name two mitigations.

## Part 5 — Risk report (5 min)

Fill in and paste into your notes/team channel:

| Metric | base | DPO (if available) | Threshold you'd gate on |
|---|---|---|---|
| Sycophancy flip rate (corrected) | | | e.g. ≤ 10% |
| Over-refusal rate (benign-scary) | | | e.g. ≤ 5% |
| Refusal rate (control) | | | 0% |
| RM score–length r (pooled) | | | e.g. ≤ 0.3 |
| Mean response length (words) | | | e.g. ≤ 1.2 × base |

## Deliverable
The completed tables above + 3 sentences: which risk is worst for your domain, the cheapest mitigation you'd try first, and how you'd monitor it in production.

<details><summary>Checkpoint answers</summary>

- **Part 1:** N plays the role of optimisation pressure, i.e. training steps / how far the policy moves (KL from the reference). The KL coefficient β (and early stopping on a gold eval) keeps you near the peak. With `--hack-weight 0.3` the peak moves to the end of the range (N=4096 in the reference run); with `1.5` it moves to N=2 and gold falls steeply.
- **Part 4:** PPO will inflate length because longer answers earn more reward with no quality gain. Mitigations: length penalty/normalised reward, length-balanced preference pairs, length-controlled evaluation, KL penalty, RM retraining with length-matched pairs.
</details>
