# Lab 04: Compare Base vs LoRA-SFT vs DPO, and Evaluate Them Properly

**Time:** 30-40 min (about 20 min of it is GPU runtime) · **Runtime:** Colab T4
Notebook: [`NOTEBOOKS/04_compare_base_lora_rl.ipynb`](../../NOTEBOOKS/04_compare_base_lora_rl.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/04_compare_base_lora_rl.ipynb)

## Goal
Produce a per-category scorecard for three models built from the same base, quantify judge position bias, and write a 5-line recommendation: ship SFT, ship DPO, or iterate.

## Step 1: Setup (2 min)
1. Open the notebook in Colab, then choose **Runtime -> Change runtime type -> T4 GPU**.
2. Run Section 0.
   - **Validate:** the output shows `device: cuda Tesla T4` and a trl version in `[0.12, 0.20)`.

## Step 2: Data (1 min)
Run Section 1.
- **Validate:** you see non-zero counts for preference pairs and eval prompts, and all 5 categories appear in `value_counts`. "train pairs after removing eval overlap" should be less than or equal to the total number of pairs.

## Step 3: Base outputs (2 min)
Before running Section 3, write your **prediction** for the base model's pass rate on `verbosity` prompts.
- **Validate:** `outputs["base"]` has one string per eval prompt (`len(outputs["base"]) == len(evals)`).

## Step 4: Train LoRA-SFT (3-5 min)
Run Section 4.
- **Validate:** `print_trainable_parameters` shows well under 1% of parameters trainable, the loss curve trends down, and `sft_lora/adapter/adapter_config.json` exists.

## Step 5: Train DPO from the SFT model (4-8 min)
Read the design-choice markdown, then predict the final `rewards/accuracies`. Run Section 5 and 5.1.
- **Validate:** `rewards/margins` ends above its starting value and `rewards/accuracies` is above 0.5 at the end. Note whether `rewards/chosen` went negative.

## Step 6: Compare side by side (3 min)
Run Section 6. For each category, decide which model you would send to a customer **before** looking at any scores.

## Step 7: Score (5 min)
Run Sections 7-9.
- **Validate:** `score` has rows for each category plus `OVERALL`. The judge prints the swap agreement and the slot-A rate. `outputs/comparison.csv` exists after Section 10.
- Record in a table: pass rate per category per model, mean words per model, refusal rate, swap agreement, slot-A rate, and longer-wins rate.

## Step 8: Reusable evaluator (2 min)
```bash
!git clone -q https://github.com/baluragala/reinfrocement-learning-for-genai-models-v2.git rlg
!python rlg/EVALUATION/evaluate.py --pred outputs/preds.jsonl --out outputs/metrics.json
```
- **Validate:** the pass rates in `metrics.json` are close to the notebook's `score` table. Small differences are expected, because the CLI's refusal regex and bullet rule are slightly stricter than the notebook's compact copy.

## Step 9: Recommendation (5 min)
Write 5 lines covering: (1) where DPO beat SFT, (2) where it did not, (3) side effects seen, (4) how much you trust the judge and why, and (5) your decision and the next data you would collect.

## Stretch
Do Experiment 1 (beta sweep) or Challenge 2 (judge on identical answers).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CUDA out of memory` | A previous model is still referenced. Run `x = None; free_gpu()`, or restart the runtime and re-run from Section 0. Lower `per_device_train_batch_size` to 2 and raise `gradient_accumulation_steps` to 4. |
| `ValueError: Attempting to unscale FP16 gradients` | You loaded the training model in fp16. Keep `torch_dtype=torch.float32` for training; fp16 is only for inference. |
| `TypeError: ... unexpected keyword argument 'max_seq_length'` / `'tokenizer'` | trl version mismatch. The notebook's `make_config` handles renamed config args, and the code uses `processing_class=`. Reinstall with the pinned range `trl>=0.12,<0.20`. |
| `HTTPError 404` loading datasets | The repo is not yet pushed. Upload `DATASETS/*.jsonl` to `/content/DATASETS/` (local fallback). |
| DPO accuracy stuck around 0.5 | Learning rate too low or very few pairs. Try `learning_rate=1e-4`, and check that chosen and rejected actually differ. |
| All three models give identical answers | The adapter was not applied. Check that `load_for_inference([...])` paths exist and that the adapters were saved after training. |
| Judge swap agreement below 50% | Expected for small judges. Report it, and do not draw conclusions from the judge alone. |
| Training is very slow | You are on CPU. Switch the runtime to T4. |
