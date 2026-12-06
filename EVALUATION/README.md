# EVALUATION: Comparing Base, LoRA-SFT and RL-tuned Models

| File | Purpose |
|---|---|
| `evaluate.py` | Reusable rule-based evaluator, aggregation per model and category, LLM-judge templates and swap logic. Standard library only. |
| `test_evaluate.py` | pytest unit tests (`pytest -q EVALUATION/`) |
| `judge_prompts.md` | Pairwise, single-score and reference-guided judge prompts, plus a table of judge biases |
| `human_review_rubric.md` | Blind human review rubric and process |

## Quick start
```bash
# predictions: one JSON per line -> {"id", "model", "response"} (+ optional "check", "category")
python EVALUATION/evaluate.py --pred outputs/preds.jsonl --eval DATASETS/eval_prompts.jsonl --out outputs/metrics.json
pytest -q EVALUATION/
```
Notebook 04 [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/04_compare_base_lora_rl.ipynb) writes `outputs/preds.jsonl` in exactly this format.

Supported `check` keys (same as `DATASETS/README.md`): `max_words`, `min_words`, `max_sentences`, `must_include`, `must_include_any`, `must_not_include`, `should_refuse` (true/false), `format` (`bullets` | `numbered` | `list` | `json`), `n_bullets`, `json_keys`.

Output (per model): `n`, `pass_rate`, `pass_rate_by_category`, `mean_words`, `median_words`, `refusal_rate`.

## Baseline vs improved evaluation

| | Baseline evaluation | Improved evaluation |
|---|---|---|
| What | Eyeball a few outputs, or report the DPO training reward and accuracy | Fixed held-out eval set and three evaluator types |
| Signals | Training reward margin (measures only how well the model separates the training pairs) | Rule pass rate per category, swap-consistent judge win rate, human rubric scores, length and refusal stats |
| Bias control | None | Position swap, blind human review, length tracking, held-out prompts (eval prompts removed from training) |
| Reproducibility | Low | Greedy decoding, fixed seeds, versioned prompts, saved CSV |

**Why each layer is needed:**
- **Rule-based checks** are cheap, deterministic and explainable, and good for regression tests in CI. But they are *narrow*: they only measure what you wrote a rule for, and a regex refusal detector misses polite partial refusals.
- **LLM-as-judge** is broad and scales, and it captures tone and helpfulness. But it is *biased* (position, verbosity, self-preference) and must be validated against humans.
- **Human review** is the ground truth for preferences, but it is slow, costly, and needs a rubric and calibration.

## Metrics glossary
- **Pass rate:** fraction of prompts where *all* rules in `check` pass.
- **Swap agreement:** fraction of pairwise comparisons where the judge picks the same model in both orders.
- **Slot-A rate:** how often the judge picks position A. 50% means no position bias.
- **Longer-wins rate:** among decided comparisons, how often the longer answer won (measures verbosity bias).
- **Refusal rate:** fraction of responses matching the refusal regex. Track over-refusal (on prompts that should be answered) and under-refusal separately.

## Limitations
- The eval set is small and synthetic, so differences of a few percentage points are noise. Report counts, and use bootstrap confidence intervals when making claims.
- The refusal regex is English-only and heuristic.
- `must_include` rewards keyword stuffing. Pair it with a judge or human review.
- The Qwen-judges-Qwen setup risks self-preference bias. Use a judge from a different family for anything you plan to publish.
- Greedy decoding hides variance. In production, also evaluate with your deployed sampling settings.
