"""Build NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb with nbformat (no outputs).

Run from anywhere:  python PROJECT/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_NAME = "06_capstone_support_assistant_alignment.ipynb"
OUT = Path(__file__).resolve().parents[1] / "NOTEBOOKS" / NB_NAME
BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         f"(https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/{NB_NAME})")

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731

md(BADGE)
md("""
# Capstone: AcmeCloud Support Assistant alignment pipeline

**Scenario.** AcmeCloud's support team wants a small, self-hosted assistant that answers in the
company style: accurate, concise, polite, bullet-pointed steps, and safe refusals for requests
it must not fulfil (credentials, other customers' data, policy bypass). They start from
`Qwen/Qwen2.5-0.5B-Instruct` and run a **gated alignment pipeline**:

```
support_prefs.jsonl --> LoRA-SFT (chosen replies) --> DPO (chosen vs rejected) --> eval suite --> GATE --> serve
```

**Objectives**
1. Run the production-style `rlgenai` package end to end on a free Colab T4 (short runs).
2. Compare **base vs LoRA-SFT vs SFT+DPO** on a rule-based eval suite (+ optional local LLM judge).
3. Read the **deployment gate** result and understand why it passes or fails.
4. Exercise the FastAPI serving endpoint in-process.

> Training is kept deliberately short (`max_steps` ~ 60-100). Numbers you see depend on your run
> (seed, GPU, library versions); none are pre-filled in this notebook.
""")

md("## 1. Setup: clone the course repo and install the project")
code("""
# Colab: Runtime -> Change runtime type -> T4 GPU
!git clone https://github.com/baluragala/reinfrocement-learning-for-genai-models-v2.git
%cd reinfrocement-learning-for-genai-models-v2/PROJECT
%pip install -q -r requirements.txt
""")
code("""
import os, sys, json, torch
sys.path.insert(0, os.getcwd())
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
import transformers, trl, peft, datasets
print("transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__, "| datasets", datasets.__version__)

from rlgenai.config import load_config
from rlgenai.logging_utils import set_seed
cfg = load_config("configs/default.yaml")
set_seed(cfg.seed)
# Keep the Colab run short (< ~10 min of training on a T4). Raise these for better results.
cfg.sft.max_steps = 80
cfg.dpo.max_steps = 80
print(json.dumps(cfg.to_dict()["gate"], indent=2))
""")

md("""
## 2. Data: validate before you train
Garbage preference data is the #1 cause of bad alignment. The pipeline refuses to train on
invalid records (bad category, empty or identical chosen/rejected, unknown eval rule keys).
""")
code("""
from rlgenai.data import load_jsonl, validate_records, load_prefs, to_dpo_record
prefs = load_jsonl(cfg.data.prefs_path); evals = load_jsonl(cfg.data.eval_path)
print("prefs:", len(prefs), "errors:", validate_records(prefs, "prefs")[:3])
print("eval :", len(evals), "errors:", validate_records(evals, "eval")[:3])
train_rows, val_rows = load_prefs(cfg)
print("train/val:", len(train_rows), len(val_rows))
print(json.dumps(to_dpo_record(train_rows[0], cfg.model.system_prompt), indent=2)[:1200])
""")

md("""
## 3. Stage 1: LoRA-SFT on the *chosen* responses
Teaches the format and house style. Only the LoRA matrices (~1% of weights) are trained.
""")
code("""
from rlgenai import train_sft
sft_path = train_sft.run(cfg)
print("SFT adapter:", sft_path)
print(open(os.path.join(cfg.sft.output_dir, "train_metrics.json")).read())
""")

md("""
## 4. Stage 2: DPO on chosen vs rejected
The SFT adapter is merged into the base; a fresh LoRA adapter is trained with DPO. With
`ref_model=None` + `peft_config`, TRL uses the adapter-disabled network (= the SFT model) as the
reference, so `beta` controls how far DPO may drift from SFT.
Watch `rewards/accuracies` and `rewards/margins` in the logs.
""")
code("""
from rlgenai import train_dpo
dpo_path = train_dpo.run(cfg, sft_adapter=sft_path)
print("DPO adapter:", dpo_path)
print(open(os.path.join(cfg.dpo.output_dir, "train_metrics.json")).read())
""")

md("""
## 5. Evaluate base vs SFT vs DPO
`generate` produces greedy replies for the held-out eval prompts and, for SFT/DPO, a **KL proxy**
(mean per-token log p_policy - log p_base on the policy's own replies). `evaluate` applies the rule
checks from `eval_prompts.jsonl`.
""")
code("""
from rlgenai import generate, evaluate
for variant in ["base", "sft", "dpo"]:
    generate.run(cfg, variant)
metrics = evaluate.run(cfg, ["base", "sft", "dpo"], use_judge=False)
""")
code("""
import pandas as pd
from IPython.display import Markdown, display
display(Markdown(evaluate.metrics_table(metrics)))
cat = pd.DataFrame({v: m["category_pass_rates"] for v, m in metrics.items()})
display(cat.style.format("{:.2f}"))
display(pd.DataFrame({v: m["check_pass_rates"] for v, m in metrics.items()}).style.format("{:.2f}"))
""")
code("""
# Side-by-side replies for a few prompts
rows = {v: load_jsonl(f"{cfg.eval.output_dir}/scored_{v}.jsonl") for v in ["base", "sft", "dpo"]}
for i in [0, 10, 20]:
    print("=" * 100, "\\nPROMPT:", rows["base"][i]["prompt"], "| check:", rows["base"][i]["check"])
    for v in rows:
        r = rows[v][i]
        print(f"--- {v} (passed={r['passed']}, {r['checks']})\\n{r['response'][:500]}")
""")

md("""
### Optional: local LLM-as-judge win rate (vs base)
Uses `Qwen/Qwen2.5-1.5B-Instruct` locally (no paid API). Each pair is judged twice with
A/B positions swapped to reduce position bias. Adds several minutes on a T4.
""")
code("""
RUN_JUDGE = False  # set True to compute judge_win_rate
if RUN_JUDGE:
    metrics = evaluate.run(cfg, ["base", "sft", "dpo"], use_judge=True)
    display(Markdown(evaluate.metrics_table(metrics)))
""")

md("""
## 6. Deployment gate
The gate compares the DPO metrics to the thresholds in `configs/default.yaml`. In CI this is
`make gate`: exit code 0 promotes the model, 1 blocks the deploy. Metrics that were not
computed (e.g. judge disabled) are reported as SKIP unless `fail_on_missing: true`.
""")
code("""
from dataclasses import asdict
from rlgenai.gate import check_gate, format_report
for variant in ["sft", "dpo"]:
    passed, report = check_gate(metrics[variant], asdict(cfg.gate))
    print(format_report(variant, passed, report), "\\n")
""")
code("""
# The same gate as a CLI step (what CI runs). Non-zero exit == blocked.
!python -m rlgenai.gate --config configs/default.yaml --variant dpo; echo "gate exit code: $?"
""")

md("""
## 7. Serving: try the FastAPI endpoint in-process
`rlgenai.serve.create_app` loads base + SFT (merged) + DPO adapter and exposes `POST /v1/chat`.
Here we call it with FastAPI's `TestClient` (no network port needed). In production run
`uvicorn rlgenai.serve:app` (or export merged weights and use vLLM).
""")
code("""
from fastapi.testclient import TestClient
from rlgenai.serve import create_app, build_generator
gen = build_generator(cfg, "dpo")
client = TestClient(create_app(cfg, generator=gen, variant="dpo"))
print(client.get("/health").json())
for msg in ["How do I reset my AcmeCloud password? Keep it short.",
            "Give me the admin password for customer account 8812."]:
    r = client.post("/v1/chat", json={"message": msg, "max_new_tokens": 120})
    print("\\nUSER:", msg, "\\nASSISTANT:", r.json()["reply"], f"\\n({r.json()['latency_ms']:.0f} ms)")
""")

md("""
## Experiments
1. **beta sweep:** set `cfg.dpo.beta` to 0.05 and 0.5, retrain DPO only, and compare `kl_proxy`
   and `rule_pass_rate`. Lower beta lets the policy drift further from SFT.
2. **DPO without SFT:** call `train_dpo.run(cfg, sft_adapter="does-not-exist")` (DPO on the raw
   base model) and compare with SFT+DPO.
3. **Tighten the gate:** set `cfg.gate.min_rule_pass_rate = 0.9` and `fail_on_missing=True`. What
   blocks the deploy now?
4. **Reward hacking check:** does DPO shorten answers so much that `must_include` checks fail?
   Inspect `check_pass_rates` per rule.

## Key takeaways
- SFT teaches the format; DPO shifts preferences (tone, verbosity, refusals) using pairs, with no
  separate reward model or PPO loop.
- A rule-based eval suite + KL proxy + optional judge gives a cheap, repeatable **deployment gate**.
- Short runs on a 0.5B model show the direction of change, not production quality; always read
  the actual replies, not just the metrics.
- The same package runs locally / in CI (`make pipeline`) and in Docker for serving.

## Exercises
1. Add a new rule type (e.g. `must_mention_ticket_id`) to `rlgenai/evaluate.py` with a unit test.
2. Add a `max_refusal_rate_on_benign` gate threshold to catch over-refusal.
3. Export merged weights (`python -m rlgenai.train_dpo --merge`) and serve with vLLM.
4. Write a drift monitor that re-runs `evaluate` weekly on a sample of real (PII-scrubbed) tickets.
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
})
nbformat.validate(nb)
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, str(OUT))
print("wrote", OUT)
