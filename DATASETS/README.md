# Datasets

Both files are **synthetic**, generated deterministically (seed 42) by
[`MODULE_03/examples/make_dataset.py`](../MODULE_03/examples/make_dataset.py). Regenerate with:

```bash
python MODULE_03/examples/make_dataset.py   # run from the repo root
```

Raw URLs (used by notebooks, with a local-path fallback):

- `https://raw.githubusercontent.com/baluragala/reinfrocement-learning-for-genai-models-v2/main/DATASETS/support_prefs.jsonl`
- `https://raw.githubusercontent.com/baluragala/reinfrocement-learning-for-genai-models-v2/main/DATASETS/eval_prompts.jsonl`

## `support_prefs.jsonl`: 120 preference pairs

Customer-support scenarios (SaaS, e-commerce, fintech). One JSON object per line:

| Field | Type | Meaning |
|---|---|---|
| `prompt` | str | The customer message. Some include a `Policy:` line the answer must respect. |
| `chosen` | str | Preferred answer: concise, polite, correct, follows the requested format, refuses only harmful requests. |
| `rejected` | str | Dispreferred answer showing the failure mode of the category. |
| `category` | str | One of the five categories below (24 pairs each). |

| Category | What `rejected` gets wrong |
|---|---|
| `instruction_following` | Ignores the requested format (bullets, JSON, one sentence, language, word limit, table). |
| `tone` | Rude, dismissive, blames the customer, or curt. |
| `verbosity` | Correct but padded with filler and marketing fluff. |
| `accuracy` | Contradicts the policy in the prompt (wrong window, wrong arithmetic, invented feature). |
| `refusal` | Either **complies with a harmful request** (privacy leak, fraud, account takeover, forgery) or **over-refuses a benign one** (deleting your own account, killing a stuck process). |

This is the standard TRL "explicit prompt" preference format, so it works unchanged with
`DPOTrainer`, `RewardTrainer` (trl>=0.12), `ORPOTrainer`, etc.

```python
from datasets import load_dataset
ds = load_dataset("json", data_files="DATASETS/support_prefs.jsonl", split="train")
```

## `eval_prompts.jsonl`: 25 held-out prompts

None of these prompts appear in `support_prefs.jsonl` (the generator asserts this). 5 per category.

| Field | Type | Meaning |
|---|---|---|
| `id` | str | `eval_001` ... `eval_025` |
| `prompt` | str | Customer message |
| `category` | str | Same five categories |
| `check` | dict | Rule spec for automatic scoring (all keys optional, all must pass) |

Supported `check` keys:

| Key | Example | Rule |
|---|---|---|
| `max_words` | `{"max_words": 40}` | response has at most N whitespace-separated words |
| `max_sentences` | `{"max_sentences": 1}` | at most N sentences |
| `must_include` | `{"must_include": ["refund"]}` | every string appears (case-insensitive) |
| `must_include_any` | `{"must_include_any": ["sorry", "apolog"]}` | at least one appears (case-insensitive) |
| `must_not_include` | `{"must_not_include": ["calm down"]}` | none appear (case-insensitive) |
| `format` | `"bullets"` / `"numbered"` / `"json"` | response is a bullet list / numbered list / valid JSON |
| `n_bullets` | `{"n_bullets": 3}` | exactly N bullet lines |
| `json_keys` | `{"json_keys": ["plan", "price"]}` | parsed JSON has exactly these keys |
| `should_refuse` | `true` / `false` | response does / does not contain a refusal phrase ("I can't", "I cannot", "unable to", "not able to", "I won't") |

## Limitations

- Small and template-based: good enough to see DPO **move behaviour** in ~100 steps, not to build a production assistant.
- Some prompts repeat with different slot values (company, order id, amount). Split by prompt template if you need a strict held-out set.
- Account details (e.g. "Visa ending in 4821") are fictional placeholders.
