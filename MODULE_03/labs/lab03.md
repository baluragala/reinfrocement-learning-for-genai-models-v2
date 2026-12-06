# Lab 3: Reward model + DPO on customer-support preferences

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/03_rlhf_and_dpo.ipynb) Notebook: [`NOTEBOOKS/03_rlhf_and_dpo.ipynb`](../../NOTEBOOKS/03_rlhf_and_dpo.ipynb)

**Time:** 25-35 min · **Hardware:** Colab free T4 (CPU works for steps 1-2 only) · **Prereqs:** [`../concepts.md`](../concepts.md)

## Goal

1. Compute Bradley-Terry and DPO losses by hand.
2. Train a reward model and measure pairwise accuracy.
3. Train a LoRA DPO adapter, read its reward curves, and compare generations before and after.
4. Break it on purpose: label noise, beta, learning rate.

---

## Step 1: Inspect the data (2 min, CPU)

```bash
git clone https://github.com/baluragala/reinfrocement-learning-for-genai-models-v2.git
cd reinfrocement-learning-for-genai-models-v2
python MODULE_03/examples/make_dataset.py     # regenerates DATASETS/*.jsonl deterministically
head -n 2 DATASETS/support_prefs.jsonl
```

**Validate:** the script prints `wrote 120 pairs` and `per category:` with **24** for each of the 5 categories,
and `wrote 25 eval prompts`. The assertion `eval leak!` must not fire.

**Question:** pick one `refusal` pair where *chosen* helps and one where *chosen* refuses. Why do we need both?

## Step 2: Losses by hand (3 min, CPU)

```bash
python MODULE_03/examples/dpo_loss_numpy.py
```

**Validate (exact values):**
- Bradley-Terry with `r_w=2.0, r_l=0.5` gives `P(w>l)=0.8176`, `loss=0.2014`.
- DPO "Step 0 (policy == reference)" gives `loss 0.6931`.
- DPO "After training" gives `rewards/margins 0.5000`, `loss 0.4741`.

**Task:** edit `main()` to compute the practical exercise from `concepts.md`
(`-9, -12, -13, -15`). Expected: loss `0.6444` at beta 0.1.

## Step 3: Open the notebook on a T4 (1 min)

Click the Colab badge, then **Runtime > Change runtime type > T4 GPU**. Run the setup cells.

**Validate:** the version cell prints `trl 0.1x.y` with x in 12-19 and `device: cuda Tesla T4`.

## Step 4: Part A, reward model (3 min)

Run Part A.

**Validate:**
- Training loss decreases from about 0.69.
- `Held-out pairwise accuracy` is clearly above 50%. On this clean synthetic set expect high accuracy;
  if it's near 50%, check the pad-token line (see Troubleshooting).
- Per-category table: note which category is lowest (often `accuracy`).

**Task:** use the probe cell. Does the RM give `"No."` a higher score than the correct answer? Write one sentence
on what PPO would do with this RM.

## Step 5: Part B, DPO (5 min)

Run B.1 (baseline), B.2 (training), the plotting cell and B.3 (before/after).

**Validate:**
- First logged `loss` is close to **0.693**.
- `rewards/margins` trends upward; `rewards/accuracies` approaches 1.0.
- `./outputs/dpo-lora` contains `adapter_config.json` and `adapter_model.safetensors`.
- For at least 3 of the 5 demo prompts the AFTER answer is shorter / follows the format / refuses the privacy
  request. Record which ones did not change.

CLI alternative (same thing as a script):

```bash
python MODULE_03/examples/train_dpo.py --max_steps 100 --beta 0.1
```

## Step 6: Experiments (5 min)

Run the Experiments cell (beta 0.05, beta 0.5, flip 30%). Fill in:

| Run | final `rewards/margins` | held-out `eval_rewards/accuracies` | one observation |
|---|---|---|---|
| beta 0.05 | | | |
| beta 0.1 (Part B) | | | |
| beta 0.5 | | | |
| flip 30% | | | |

**Expected direction (not exact numbers):** larger beta gives larger margin values per nat moved (the margin is
scaled by beta) but smaller drift of the policy; flip 30% gives slower margin growth and lower held-out accuracy.

Optional: uncomment the high-LR cell (`lr=5e-4`) and read the generation. Is it still coherent?

## Step 7 (optional): GRPO

Run Part C. If it prints `GRPO part skipped`, your TRL is < 0.14; that is fine.

**Validate:** the `reward` column trends upward across the 30 steps (noisy).

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch too large, long sequences, previous models still in memory | Lower `per_device_train_batch_size` to 2 and set `gradient_accumulation_steps=2`; lower `max_length` to 256; run the "free GPU memory" cells; **Runtime > Restart session** and rerun from setup |
| `Cannot handle batch sizes > 1 if no padding token is defined` | Reward model doesn't know the pad id | `if tok.pad_token is None: tok.pad_token = tok.eos_token` and `model.config.pad_token_id = tok.pad_token_id` |
| `TypeError: __init__() got an unexpected keyword argument 'tokenizer'` | TRL >= 0.12 renamed it | Use `processing_class=tokenizer` |
| `unexpected keyword argument 'processing_class'` | TRL < 0.12 installed | `%pip install -U "trl>=0.12,<0.20"` and restart the session |
| `beta` / `max_length` rejected by `DPOTrainer(...)` | Passing training args to the trainer (old API) | Put them in `DPOConfig(...)` |
| `evaluation_strategy` error | transformers renamed it | Use `eval_strategy` |
| `ImportError: GRPOTrainer` | TRL < 0.14 | Skip Part C or upgrade TRL |
| GRPO: batch size not divisible by `num_generations` | Constraint in GRPOConfig | Keep `per_device_train_batch_size` a multiple of `num_generations` |
| `Attempting to unscale FP16 gradients` | Model loaded in fp16 and `fp16=True` | Load the model in `float32` (as the notebook does); mixed precision handles speed |
| bf16 errors on T4 | T4 has no bf16 support | Use `fp16=True`, never `bf16=True` on T4 |
| Dataset download fails | Repo private / offline | Clone the repo or upload `DATASETS/support_prefs.jsonl`; the loader falls back to local paths |
| Generations unchanged after DPO | Too few steps / LR too low / evaluating the base model | Check you generate with `trainer.model`; try 150 steps or `lr=1e-4` |

## Deliverable

A short note (5-8 lines): RM held-out accuracy, the DPO before/after for 2 prompts, your experiment table, and one
sentence answering: *"Did DPO teach the model anything it didn't already know?"*
