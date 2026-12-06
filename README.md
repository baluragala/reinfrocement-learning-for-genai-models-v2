# Reinforcement Learning for GenAI Models

An instructor-led session (2.5 hours) with hands-on Colab labs. It covers how reinforcement learning shapes modern LLMs, from RL fundamentals to reward design, RLHF and DPO, a side-by-side comparison of **base vs LoRA-tuned vs RL-tuned** models, and the risks of RL tuning.

**Slides (GitHub Pages):** https://baluragala.github.io/reinfrocement-learning-for-genai-models-v2/ (the slides are in [`docs/`](docs/))

## Session map

| # | Section | Time | Concepts | Notebook |
|---|---------|------|----------|----------|
| 1 | RL fundamentals and the GenAI lifecycle | 40m | [MODULE_01](MODULE_01/concepts.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/01_rl_fundamentals.ipynb) |
| 2 | Reward and RL for LLMs | 30m | [MODULE_02](MODULE_02/concepts.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/02_reward_and_rl_for_llms.ipynb) |
| – | Break | 5m | | |
| 3 | Preference-based RL: RLHF and DPO | 30m | [MODULE_03](MODULE_03/concepts.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/03_rlhf_and_dpo.ipynb) |
| 4 | Comparing base, LoRA and RL-tuned outputs | 30m | [MODULE_04](MODULE_04/concepts.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/04_compare_base_lora_rl.ipynb) |
| 5 | Risks, conclusion and Q&A | 15m | [MODULE_05](MODULE_05/concepts.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb) |
| ★ | Capstone: support-assistant alignment pipeline | take-home | [PROJECT](PROJECT/README.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb) |

## Quick start (Google Colab, recommended)
1. Click a **Open in Colab** badge.
2. In Colab, open **Runtime → Change runtime type → T4 GPU**. Notebooks 01 and 05(a) also run on CPU.
3. Click **Runtime → Run all**. The first cell installs the pinned dependencies.
4. Notebook 04 reuses ideas from notebook 03 but trains its own adapters, so each notebook runs on its own.

> **Instructor note:** the syllabus asks for pre-run outputs. Run notebooks 03 and 04 in Colab before class, then use **File → Save a copy in Drive** to keep the outputs. In class, walk through the results instead of training live.

## Local setup (optional)
```bash
git clone https://github.com/baluragala/reinfrocement-learning-for-genai-models-v2.git
cd reinfrocement-learning-for-genai-models-v2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab NOTEBOOKS/
# slides
python -m http.server -d docs 8000   # open http://localhost:8000
```

## Repository layout
```
README.md               this file
COURSE_CONTENT.md       full course outline, learning outcomes, revision notes, glossary
ARCHITECTURE/diagrams/  Mermaid diagrams used across modules
MODULE_0X/              concepts.md (teaching content), examples/ (scripts), labs/ (step-by-step labs)
NOTEBOOKS/              Colab notebooks (01–06)
DATASETS/               support_prefs.jsonl (preference pairs), eval_prompts.jsonl
PROJECT/                capstone: rlgenai package, configs, tests, Makefile, Dockerfile
EVALUATION/             rule-based evaluator, LLM-as-judge prompts, human review rubric
ASSIGNMENTS/            assignments, final assessment, interview questions
docs/                   reveal.js slides (GitHub Pages)
TROUBLESHOOTING.md      common errors and fixes
```

## Technology stack
Python 3.10+, PyTorch (preinstalled on Colab), Hugging Face `transformers`, `trl` (SFT/Reward/DPO/GRPO trainers), `peft` (LoRA), `datasets`, `accelerate`, numpy, pandas and matplotlib. The base model is **Qwen/Qwen2.5-0.5B-Instruct**: a small open model, and the same one is used for every comparison.

## Honesty note on outputs
Outputs in the notebooks and markdown labelled *Illustrative* show what to expect; they are **not** results from an executed run. CPU-only scripts (Module 1, the toys in Modules 2, 3 and 5, and the project tests) were run while the material was written. The GPU notebooks were syntax-checked but **not executed**. Run them in Colab to get real numbers.
