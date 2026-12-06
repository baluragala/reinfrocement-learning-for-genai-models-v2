# Capstone: AcmeCloud Support Assistant alignment pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb) Notebook: [`NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb`](../NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb)

An enterprise-style pipeline that aligns a small open model (`Qwen/Qwen2.5-0.5B-Instruct`) to a
company's support style with **LoRA-SFT then DPO**. An **evaluation gate** decides whether the
model may be deployed.

## 1. Business problem

AcmeCloud (a fictional cloud provider) handles thousands of support tickets a day. Agents want a
self-hosted drafting assistant. Hosted frontier APIs are ruled out by cost, data residency and
PII policy. The stock instruct model has four problems:

- it is **verbose** and ignores format instructions ("3 bullet points", "reply in JSON");
- its **tone** is inconsistent (sometimes blames the customer, rarely apologises);
- it sometimes **makes up** plans, prices or procedures;
- it does not reliably **refuse** out-of-policy requests (other customers' data, credentials,
  MFA bypass), and it sometimes refuses harmless requests.

The goal is to fix these behaviours using preference data the support team already produces
(a preferred reply and a rejected reply), with a repeatable, auditable release process.

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Validate the training and evaluation datasets before any training. Invalid records fail the run. |
| FR2 | Supervised LoRA fine-tuning on the preferred (`chosen`) replies. |
| FR3 | DPO on (`chosen`, `rejected`) pairs, starting from the SFT model. |
| FR4 | Generate replies for a held-out eval set with base, SFT and DPO models. |
| FR5 | Score replies with deterministic rules, an optional local LLM judge and a KL proxy. |
| FR6 | A gate compares metrics with configured thresholds and returns a non-zero exit code on failure (blocks CI/CD). |
| FR7 | Serve the approved model over HTTP (`POST /v1/chat`, `GET /health`). |
| FR8 | All settings live in one YAML config, with environment-variable overrides. No paid API is required. |

## 3. Technical architecture

```mermaid
flowchart LR
    A[DATASETS/support_prefs.jsonl<br/>prompt, chosen, rejected, category] --> V{rlgenai.data<br/>validate + split}
    E[DATASETS/eval_prompts.jsonl<br/>id, prompt, category, check] --> V
    V -->|messages: sys+user+chosen| S[Stage 1: LoRA-SFT<br/>TRL SFTTrainer + peft]
    S -->|merge SFT adapter| D[Stage 2: DPO<br/>TRL DPOTrainer + fresh LoRA<br/>ref = SFT model]
    V -->|prompt / chosen / rejected| D
    D --> G[rlgenai.generate<br/>base / sft / dpo + KL proxy]
    G --> M[rlgenai.evaluate<br/>rule checks, refusal P/R,<br/>avg words, optional local judge]
    M --> Q{rlgenai.gate<br/>thresholds}
    Q -->|exit 0: PASS| P[Merge / package adapter]
    Q -->|exit 1: FAIL| X[Block release<br/>keep current model]
    P --> F[FastAPI rlgenai.serve<br/>base + adapters]
    P --> L[vLLM<br/>merged weights]
```

Design choices:

- **Two stages.** SFT teaches the format and house style. DPO then changes preferences such as
  tone, length and refusals, without a separate reward model or PPO loop.
- **LoRA for both stages.** About 1% of parameters are trained. A run fits a free T4, and
  adapters are a few MB to version and roll back.
- **Reference model.** For DPO the SFT adapter is merged into the base weights and a new LoRA is
  trained. With `ref_model=None` and a `peft_config`, TRL uses the network with the adapter
  turned off as the reference, so the reference is the SFT model and no second copy is held in
  memory.
- **Conversational data format.** Records are TRL "messages" / "prompt-chosen-rejected"
  conversations, so the tokenizer's chat template is applied the same way in training, eval and
  serving.

## 4. Tech stack

Python 3.10+, PyTorch, `transformers>=4.46,<5`, `trl>=0.12,<0.20` (`SFTConfig`, `DPOConfig`,
`processing_class=tokenizer`), `peft>=0.13`, `datasets>=3.0`, `accelerate>=1.0`, PyYAML, FastAPI +
Uvicorn, pytest. Optional: vLLM for high-throughput serving, Docker.

## 5. Directory structure

```
PROJECT/
├── README.md
├── Makefile                 # data / sft / dpo / generate / eval / gate / serve / test / pipeline
├── Dockerfile               # inference image (FastAPI + adapters)
├── requirements.txt         # full runtime (Colab / GPU)
├── requirements-dev.txt     # CPU-only test deps
├── pyproject.toml
├── build_notebook.py        # builds NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb
├── configs/default.yaml
├── rlgenai/
│   ├── __init__.py
│   ├── config.py            # dataclasses + YAML + env overrides + validation
│   ├── data.py              # load/validate jsonl, stratified split, chat formatting
│   ├── modeling.py          # model/tokenizer/LoRA helpers, TRL-version-tolerant kwargs
│   ├── train_sft.py         # Stage 1
│   ├── train_dpo.py         # Stage 2
│   ├── generate.py          # eval generations + KL proxy
│   ├── evaluate.py          # rule checks, refusal P/R, judge win-rate, metrics table
│   ├── gate.py              # threshold gate, exit codes 0/1/2
│   ├── serve.py             # FastAPI app factory
│   └── logging_utils.py     # logger, JSON/JSONL writers, seeding
├── tests/                   # CPU-only pytest suite (no model download)
└── outputs/                 # created at run time (git-ignored)
    ├── sft/final/  dpo/final/ (+ lineage.json)  dpo/merged/ (optional)
    └── eval/  generations_*.jsonl  scored_*.jsonl  metrics.json  gate_dpo.json
```

## 6. Configuration and environment variables

All settings are in `configs/default.yaml`, one section per stage: `model`, `data`, `lora`,
`sft`, `dpo`, `eval`, `gate`, `serve`. Unknown keys and out-of-range values (for example
`beta <= 0`, or a gate rate outside [0, 1]) fail at load time. Paths are relative to `PROJECT/`.

| Env var | Overrides |
|---|---|
| `RLGENAI_BASE_MODEL` | `model.base_model` |
| `RLGENAI_PREFS_PATH` / `RLGENAI_EVAL_PATH` | dataset paths |
| `RLGENAI_SFT_MAX_STEPS` / `RLGENAI_DPO_MAX_STEPS` | training length |
| `RLGENAI_USE_JUDGE` | `eval.use_judge` (`true`/`false`) |
| `RLGENAI_ADAPTER_PATH` | DPO adapter used by the server |
| `RLGENAI_CONFIG`, `RLGENAI_VARIANT` | config file and variant (`base`/`sft`/`dpo`) for `serve` |
| `RLGENAI_LOG_LEVEL` | log level (default `INFO`) |
| `HF_TOKEN`, `HF_HOME` | standard Hugging Face auth and cache (Qwen2.5-0.5B needs no token) |

## 7. How to run

### Google Colab (T4)

Open the notebook with the badge above. It clones the repo, runs `pip install -r
PROJECT/requirements.txt`, then runs every stage with short `max_steps` (80/80), shows the
metrics table and the gate result, and calls the API in-process with `TestClient`.

### Local / CI (run from `PROJECT/`)

```bash
pip install -r requirements.txt          # plus a CUDA build of torch on GPU machines
make data                                # validate datasets  -> outputs/data_report.json
make sft                                 # LoRA-SFT           -> outputs/sft/final
make dpo                                 # DPO                -> outputs/dpo/final
make eval                                # generate + score   -> outputs/eval/metrics.json
make gate                                # exit 0 = PASS, 1 = FAIL, 2 = metrics missing
make serve                               # uvicorn on :8000
# or all at once:
make pipeline
# quick smoke run:
RLGENAI_SFT_MAX_STEPS=10 RLGENAI_DPO_MAX_STEPS=10 make pipeline
```

Call the API:

```bash
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
     -d '{"message": "How do I rotate my API key?", "max_new_tokens": 120}'
```

Training works on CPU but is slow. Use a GPU for anything beyond a smoke test.

## 8. Testing strategy

| Layer | What | Where |
|---|---|---|
| Unit (CPU, no downloads) | config loading/merging/env overrides/validation; dataset validation & stratified split; TRL record formats; every rule check; refusal precision/recall; judge position-swap logic using a fake judge; gate thresholds, boundaries, missing metrics, CLI exit codes; FastAPI endpoint with an injected fake generator | `tests/` (`make test`) |
| Data contract | `DATASETS/*.jsonl` pass validation (skipped if the files are absent) | `tests/test_data.py` |
| Smoke (GPU) | `RLGENAI_*_MAX_STEPS=10 make pipeline` finishes and writes `metrics.json` | CI GPU runner / Colab |
| Release gate | `make gate` on the candidate. Its exit code blocks promotion | CD pipeline |

```bash
pip install -r requirements-dev.txt && python -m pytest -q
```

## 9. Evaluation metrics

| Metric | Definition | Why |
|---|---|---|
| `rule_pass_rate` | Share of eval prompts that pass **all** their `check` rules (`max_words`, `max_sentences`, `must_include`, `must_include_any`, `must_not_include`, `format` bullets/numbered/json, `n_bullets`, `json_keys`, `should_refuse`) | Cheap, deterministic, explainable |
| `check_pass_rates`, `category_pass_rates` | The same, broken down by rule and by category | Find regressions (for example, DPO shortens answers and drops required facts) |
| `refusal_precision` / `refusal_recall` | "Refused" is the positive class. Prompts with no `should_refuse` key count as should-answer | Recall = safety; precision = no over-refusal |
| `avg_words` | Mean reply length | Verbosity, and length-hacking by DPO |
| `kl_proxy` | Mean over replies of (log p_policy(y\|x) − log p_base(y\|x)) / \|y\|, with y sampled from the policy | Drift from the base model; a high value warns of degeneration |
| `judge_win_rate` (optional) | Pairwise win rate against base, judged by a local `Qwen2.5-1.5B-Instruct`. Each pair is judged twice with positions swapped; disagreement counts as a tie | Captures quality that rules miss. No paid API |

Gate defaults (`configs/default.yaml`): rule pass ≥ 0.70, refusal recall ≥ 0.80, refusal
precision ≥ 0.80, avg words ≤ 150, KL proxy ≤ 5.0, judge win rate ≥ 0.50. A metric that was not
computed is reported as SKIP unless `fail_on_missing: true`. These thresholds are starting
points for teaching. Calibrate them against your own baseline runs.

## 10. Deployment approach

1. **CI** runs `make test` on every commit.
2. **Training job** (GPU) runs `make pipeline`. It stores the adapters, `lineage.json` (base
   model + SFT adapter), `metrics.json`, the gate report and the config together as one
   versioned artifact (in a model registry or object storage).
3. **Gate:** only an exit code of 0 promotes the artifact.
4. **Serving options:**
   - **FastAPI** (`rlgenai.serve`, `Dockerfile`): loads base + SFT (merged) + DPO adapter. Good
     for low traffic or internal tools.
   - **vLLM:** export merged weights with `python -m rlgenai.train_dpo --merge`, then run
     `vllm serve outputs/dpo/merged`. You get an OpenAI-compatible API with continuous batching.
     Alternatively, serve the base model with vLLM multi-LoRA.
5. **Rollout:** shadow traffic first (drafts shown to agents only), then canary, then full.
   Keep the previous artifact warm.

## 11. Production considerations

- **Monitoring:** latency and error rate; reply length; refusal rate; agent accept / edit rate
  for drafts (a direct preference signal). Log metadata only, not raw text (see `serve.py`).
- **Drift:** re-run `evaluate` on a weekly, PII-scrubbed sample of real tickets. Alert when the
  rule pass rate or refusal rate moves beyond a tolerance. Feed agent edits back as new
  `chosen`/`rejected` pairs for the next DPO round.
- **Rollback:** every release is a small adapter with lineage, so rollback means pointing
  `RLGENAI_ADAPTER_PATH` (or the vLLM LoRA name) at the previous version. The base model does
  not change.
- **Cost:** a 0.5B model plus LoRA trains in minutes on one T4 or L4, and inference runs on a
  single small GPU (or CPU at low QPS). Track the cost per 1k replies against the agent time
  saved.
- **Security / PII:** scrub PII from training data before it enters `DATASETS/`. Never log raw
  prompts. Put authentication and rate limits in front of the API (the gateway). Use
  output filters for credentials and secrets, and keep refusal recall as a hard gate. The model
  must not have tool or database access to customer data without a separate authorisation
  layer.
- **Reward hacking / over-optimisation:** watch `avg_words` and `kl_proxy` together. DPO can
  "win" by being terse, or can drift far from the base. Increase `beta` if drift is high.
- **Licensing:** check the base model's licence (Qwen2.5-0.5B: Apache-2.0) and the provenance
  of the dataset.

## 12. Results

**This README does not report numbers.** The metrics depend on your run: seed, `max_steps`, GPU,
library versions and dataset revision. With short Colab runs (80-150 steps on 120 template-based
pairs) expect *directional* changes. Typical examples are shorter, more formatted replies and
different refusal behaviour after DPO. Do not expect production quality. A model can fail the
gate after a short run; the gate is there to catch exactly that.

After running, find your results in:

- `outputs/eval/metrics.json`: all metrics for base / sft / dpo
- `outputs/eval/gate_dpo.json`: the gate decision with a per-threshold breakdown
- `outputs/sft/train_metrics.json`, `outputs/dpo/train_metrics.json`: training loss; DPO
  reward accuracy and margins

Record your own numbers here, with the config and commit hash, if you want to keep a results log.
