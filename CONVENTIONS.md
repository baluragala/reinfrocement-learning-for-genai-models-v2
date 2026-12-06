# Shared conventions (all contributors MUST follow)

- GitHub repo: https://github.com/baluragala/reinfrocement-learning-for-genai-models-v2  (branch `main`)
- Repo root == this `course-material/` folder's CONTENTS are pushed at the repo root.
  So a notebook at `course-material/NOTEBOOKS/01_rl_fundamentals.ipynb` lives at `NOTEBOOKS/01_rl_fundamentals.ipynb` in GitHub.
- Colab badge (put as the FIRST markdown cell of every notebook AND next to every notebook link in .md files):
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/<file>.ipynb)
- Slides: reveal.js HTML in `docs/` (served via GitHub Pages at https://baluragala.github.io/reinfrocement-learning-for-genai-models-v2/). Load reveal.js + mermaid + KaTeX from CDN; no build step.
- ALL code must run on Google Colab (free T4 GPU, Python 3.10/3.11). Each notebook starts with a `%pip install -q ...` cell with pinned ranges.
- Pinned stack: torch (Colab preinstalled), transformers>=4.46,<5, trl>=0.12,<0.20, peft>=0.13, datasets>=3.0, accelerate>=1.0, bitsandbytes (optional), matplotlib, pandas, numpy, gymnasium>=0.29 (Module 1 only).
- Base model everywhere (same model for fair comparison, per syllabus): `Qwen/Qwen2.5-0.5B-Instruct` (small, open, runs on T4 and CPU). Reward model for RLHF demos: `OpenAssistant/reward-model-deberta-v3-large-v2` OR a reward model trained in Module 3 on top of `Qwen/Qwen2.5-0.5B`.
- Keep the session provider-agnostic: no paid API required. LLM-as-judge uses a local open model (e.g. `Qwen/Qwen2.5-1.5B-Instruct`); optional OpenAI-compatible endpoint via env var only.
- Shared dataset: `DATASETS/support_prefs.jsonl` — customer-support preference pairs, fields: `prompt`, `chosen`, `rejected`, `category` (one of: instruction_following, tone, verbosity, accuracy, refusal). `DATASETS/eval_prompts.jsonl` — fields: `id`, `prompt`, `category`, `check` (rule spec dict).
- Shared Python helper package: `PROJECT/rlgenai/` (importable after `!git clone` in Colab). Notebooks must be self-contained though (do not require the package except in PROJECT notebooks).
- Notebooks: build them with a Python script using `nbformat` (v4) so the JSON is valid; validate with `nbformat.validate`. Do NOT fabricate outputs. Where you describe expected output, label it "Illustrative expected output (not from an executed run)".
- Every notebook: Colab badge → title/objectives → setup (pip, GPU check, seed) → sections with markdown explanation then code → "Experiment" cells → "Key takeaways" → exercises.
- Syllabus note: instructor treats training as intuition; notebooks are the pre-run demos. Keep training runs short (< 10 min on T4): small subsets, max_steps ~100-200, LoRA.
