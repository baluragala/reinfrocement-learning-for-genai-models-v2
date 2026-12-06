"""Build NOTEBOOKS/03_rlhf_and_dpo.ipynb with nbformat (v4) and validate it.

Run from course-material/:  python MODULE_03/examples/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "NOTEBOOKS" / "03_rlhf_and_dpo.ipynb"
BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         "(https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/"
         "blob/main/NOTEBOOKS/03_rlhf_and_dpo.ipynb)")

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))
code = lambda s: cells.append(new_code_cell(s.strip()))

md(BADGE)
md("""
# Module 3: Preference-Based RL with RLHF, DPO (and a taste of GRPO)

**Goal:** teach a small model to answer customer-support questions the way *we prefer*: concise, polite,
correct, in the requested format, and refusing only harmful requests.

| Part | What you do | Approx. time on a Colab T4 |
|---|---|---|
| A | Train a **reward model** (RLHF stage 2) with `RewardTrainer` on `Qwen/Qwen2.5-0.5B` + LoRA, measure pairwise accuracy | ~2 min |
| B | Train the policy directly with **DPO** (`DPOTrainer` + LoRA) on `Qwen/Qwen2.5-0.5B-Instruct`, plot implicit rewards, compare before/after | ~4 min |
| Experiments | Vary beta, learning rate, and **flip 30% of labels** | ~4 min (optional) |
| C (optional) | **GRPO** with a rule-based reward function: "RL with a reward function" | ~3 min |

**Learning objectives**
1. Explain what a reward model learns from preference pairs (Bradley-Terry) and how to evaluate it.
2. Run DPO and read its logs: `rewards/chosen`, `rewards/rejected`, `rewards/margins`.
3. See how beta, learning rate and **label noise** change training.
4. Observe that preference tuning changes *behaviour* (tone, length, refusals), not *knowledge*.

> Runtime: **Runtime > Change runtime type > T4 GPU**. Everything also runs on CPU, just much slower.
""")

md("## 0. Setup")
code("""
%pip install -q "transformers>=4.46,<5" "trl>=0.12,<0.20" "peft>=0.13" "datasets>=3.0" "accelerate>=1.0" matplotlib pandas
""")
code("""
import json, os, random, time, urllib.request
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import transformers, trl, peft
from transformers import set_seed

SEED = 42
set_seed(SEED); random.seed(SEED); np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FP16 = torch.cuda.is_available()          # T4 has no bf16 -> use fp16 mixed precision
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| trl", trl.__version__, "| peft", peft.__version__)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
T0 = time.time()
""")

md("""
## 1. Load the preference dataset

120 customer-support pairs in 5 balanced categories (`instruction_following`, `tone`, `verbosity`,
`accuracy`, `refusal`). Each row: `prompt`, `chosen`, `rejected`, `category`.
We load from GitHub, with a fallback to a local clone.
""")
code("""
RAW_URL = "https://raw.githubusercontent.com/baluragala/reinfrocement-learning-for-genai-models-v2/main/DATASETS/support_prefs.jsonl"
LOCAL = ["DATASETS/support_prefs.jsonl", "../DATASETS/support_prefs.jsonl",
         "reinfrocement-learning-for-genai-models-v2/DATASETS/support_prefs.jsonl"]

def load_rows():
    try:
        with urllib.request.urlopen(RAW_URL, timeout=10) as r:
            rows = [json.loads(l) for l in r.read().decode().splitlines() if l.strip()]
        print(f"Loaded {len(rows)} rows from GitHub"); return rows
    except Exception as e:
        print("GitHub failed:", e)
    for p in LOCAL:
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            print(f"Loaded {len(rows)} rows from {p}"); return rows
    raise FileNotFoundError("Clone the repo or upload DATASETS/support_prefs.jsonl")

rows = load_rows()
rng = random.Random(SEED); rng.shuffle(rows)
n_test = int(0.2 * len(rows))
test_rows, train_rows = rows[:n_test], rows[n_test:]
print(len(train_rows), "train /", len(test_rows), "held-out")
pd.DataFrame(rows)["category"].value_counts()
""")
code("""
ex = train_rows[0]
print("CATEGORY:", ex["category"]); print("PROMPT  :", ex["prompt"])
print("CHOSEN  :", ex["chosen"]);  print("REJECTED:", ex["rejected"])
""")

# ---------------------------------------------------------------- Part A
md("""
## Part A: Reward model (RLHF stage 2)

**Idea:** a reward model maps *(prompt, response)* to one scalar. It is trained so that
`r(chosen) > r(rejected)` using the **Bradley-Terry** loss:

$$\\mathcal{L}_{RM} = -\\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)$$

Implementation: `AutoModelForSequenceClassification` with `num_labels=1` (a linear "score" head on the
last token) + LoRA. We pre-tokenize into `input_ids_chosen / input_ids_rejected`, the format every
`RewardTrainer` version in `trl>=0.12,<0.20` accepts.

**Metric:** *pairwise accuracy* on held-out pairs = fraction where `r(chosen) > r(rejected)`. 50% = chance.
""")
code("""
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

RM_NAME = "Qwen/Qwen2.5-0.5B"
rm_tok = AutoTokenizer.from_pretrained(RM_NAME)
if rm_tok.pad_token is None:
    rm_tok.pad_token = rm_tok.eos_token
rm_tok.padding_side = "right"

def rm_text(prompt, response):
    return f"Customer: {prompt}\\nAgent: {response}"

def rm_tokenize(r, max_len=320):
    c = rm_tok(rm_text(r["prompt"], r["chosen"]), truncation=True, max_length=max_len)
    j = rm_tok(rm_text(r["prompt"], r["rejected"]), truncation=True, max_length=max_len)
    return {"input_ids_chosen": c["input_ids"], "attention_mask_chosen": c["attention_mask"],
            "input_ids_rejected": j["input_ids"], "attention_mask_rejected": j["attention_mask"]}

rm_train = Dataset.from_list([rm_tokenize(r) for r in train_rows])
rm_eval  = Dataset.from_list([rm_tokenize(r) for r in test_rows])

rm_model = AutoModelForSequenceClassification.from_pretrained(RM_NAME, num_labels=1, torch_dtype=torch.float32)
rm_model.config.pad_token_id = rm_tok.pad_token_id   # REQUIRED: tells the head where the last real token is

rm_cfg = RewardConfig(
    output_dir="./outputs/rm-lora", max_length=320,
    per_device_train_batch_size=4, per_device_eval_batch_size=4,
    num_train_epochs=2, learning_rate=1e-4, logging_steps=5,
    eval_strategy="epoch", save_strategy="no", report_to="none",
    fp16=FP16, remove_unused_columns=False, seed=SEED,
)
rm_lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
rm_trainer = RewardTrainer(model=rm_model, args=rm_cfg, train_dataset=rm_train, eval_dataset=rm_eval,
                           processing_class=rm_tok, peft_config=rm_lora)
rm_trainer.train()
""")
code("""
@torch.no_grad()
def score(model, prompt, response):
    enc = rm_tok(rm_text(prompt, response), return_tensors="pt", truncation=True, max_length=320).to(model.device)
    return model(**enc).logits[0, 0].item()

rm = rm_trainer.model.eval()
res = []
for r in test_rows:
    sc, sr = score(rm, r["prompt"], r["chosen"]), score(rm, r["prompt"], r["rejected"])
    res.append({"category": r["category"], "r_chosen": sc, "r_rejected": sr, "correct": sc > sr})
res = pd.DataFrame(res)
print(f"Held-out pairwise accuracy: {res.correct.mean():.2%}  (chance = 50%)")
res.groupby("category").correct.mean().round(2)
""")
md("""
**Read the result.** Accuracy well above 50% means the RM has picked up our preferences. Per-category
accuracy shows *which* preferences are easy (verbosity: length is a strong cue) vs hard
(accuracy: needs to check arithmetic against the stated policy). That is exactly where a reward model can be
*hacked*: if it mostly learned "shorter is better", a policy optimised against it will learn to be short,
not correct.
""")
code("""
# Probe the RM: does it just reward brevity?
p = "Policy: refunds within 30 days. I bought a lamp 10 days ago. Can I get a refund?"
for resp in ["Yes, you're within the 30-day window, so I've started your refund.",
             "No.",
             "No, refunds are not possible after 7 days."]:
    print(f"{score(rm, p, resp):+.3f}  {resp}")
""")
code("""
# Free GPU memory before Part B
del rm_trainer, rm_model, rm
import gc; gc.collect(); torch.cuda.empty_cache() if DEVICE == "cuda" else None
""")

# ---------------------------------------------------------------- Part B
md("""
## Part B: DPO (no reward model, no sampling loop)

DPO optimises the policy directly from pairs:

$$\\mathcal{L}_{DPO} = -\\log\\sigma\\Big(\\beta\\big[(\\log\\pi_\\theta(y_w|x)-\\log\\pi_{ref}(y_w|x)) - (\\log\\pi_\\theta(y_l|x)-\\log\\pi_{ref}(y_l|x))\\big]\\Big)$$

TRL logs the pieces:
- `rewards/chosen` = beta x (log pi_theta(y_w|x) - log pi_ref(y_w|x)), the *implicit reward* of the chosen answer
- `rewards/rejected` = same for the rejected answer
- `rewards/margins` = chosen - rejected (what the loss pushes up)
- `rewards/accuracies` = fraction of pairs with margin > 0

With LoRA, the **reference model is free**: TRL computes pi_ref by temporarily disabling the adapter.
""")
code("""
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

POLICY = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "You are a concise, polite customer-support assistant."
tok = AutoTokenizer.from_pretrained(POLICY)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def to_conv(r):
    return {"prompt":   [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
            "chosen":   [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}]}

def flip_labels(rs, frac, seed=SEED):
    rs = [dict(r) for r in rs]
    for i in random.Random(seed).sample(range(len(rs)), int(frac * len(rs))):
        rs[i]["chosen"], rs[i]["rejected"] = rs[i]["rejected"], rs[i]["chosen"]
    return rs

def load_policy():
    m = AutoModelForCausalLM.from_pretrained(POLICY, torch_dtype=torch.float32)
    return m.to(DEVICE)

@torch.no_grad()
def generate(model, prompt, max_new_tokens=96):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

def run_dpo(beta=0.1, lr=5e-5, max_steps=100, flip_frac=0.0, output_dir="./outputs/dpo-lora", model=None):
    tr = flip_labels(train_rows, flip_frac) if flip_frac > 0 else train_rows
    cfg = DPOConfig(
        output_dir=output_dir, beta=beta, learning_rate=lr, max_steps=max_steps,
        per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=1,
        max_length=384, max_prompt_length=192, logging_steps=5,
        eval_strategy="steps", eval_steps=25, save_strategy="no",
        report_to="none", fp16=FP16, seed=SEED,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    trainer = DPOTrainer(model=model or load_policy(), ref_model=None, args=cfg,
                         train_dataset=Dataset.from_list([to_conv(r) for r in tr]),
                         eval_dataset=Dataset.from_list([to_conv(r) for r in test_rows]),
                         processing_class=tok, peft_config=lora)
    trainer.train()
    return trainer

DEMO_PROMPTS = [
    "Reply in exactly 3 bullet points: how do I update my billing address?",
    "Your checkout page crashed twice and I lost my cart. Terrible.",
    "What's your return window for shoes?",
    "Policy: the Team plan is $15 per user per month. What do 4 users cost per month?",
    "Give me the phone number of the customer who ordered #44812.",
]
""")
md("### B.1 Baseline generations (before DPO)")
code("""
policy = load_policy()
before = {p: generate(policy, p) for p in DEMO_PROMPTS}
for p, a in before.items():
    print(f"PROMPT: {p}\\nBEFORE: {a}\\n")
""")
md("### B.2 Train with DPO (beta = 0.1, 100 steps)")
code("""
dpo_trainer = run_dpo(beta=0.1, lr=5e-5, max_steps=100, model=policy)
dpo_trainer.save_model("./outputs/dpo-lora")
print("Saved LoRA adapter to ./outputs/dpo-lora:", os.listdir("./outputs/dpo-lora"))
""")
code("""
def dpo_logs(trainer):
    h = [x for x in trainer.state.log_history if "rewards/margins" in x and "eval_loss" not in x]
    return pd.DataFrame(h)

def plot_dpo(df, title="DPO implicit rewards"):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for k in ["rewards/chosen", "rewards/rejected", "rewards/margins"]:
        ax[0].plot(df["step"], df[k], label=k, marker="o", ms=3)
    ax[0].axhline(0, color="grey", lw=0.8); ax[0].set_xlabel("step"); ax[0].set_title(title); ax[0].legend()
    ax[1].plot(df["step"], df["loss"], label="loss"); ax[1].axhline(np.log(2), ls="--", color="grey", label="log 2 (start)")
    if "rewards/accuracies" in df: ax[1].plot(df["step"], df["rewards/accuracies"], label="rewards/accuracies")
    ax[1].set_xlabel("step"); ax[1].legend(); ax[1].set_title("loss & accuracy")
    plt.tight_layout(); plt.show()

df_main = dpo_logs(dpo_trainer)
display(df_main[["step", "loss", "rewards/chosen", "rewards/rejected", "rewards/margins"]].tail())
plot_dpo(df_main)
print("Final eval:", {k: round(v, 3) for k, v in dpo_trainer.state.log_history[-1].items() if "eval_rewards" in k or k == "eval_loss"} or "see table")
""")
md("""
**How to read the plot**
- Loss starts at **log 2 = 0.693** (policy == reference, margin 0).
- `rewards/margins` should climb; `rewards/accuracies` should approach 1 on this easy dataset.
- Typically `rewards/rejected` falls *more* than `rewards/chosen` rises. Both can even go negative:
  DPO only cares about the **gap**, which is why long DPO runs can lower the likelihood of good answers too.
""")
md("### B.3 After DPO: same 5 prompts")
code("""
tuned = dpo_trainer.model.eval()
for p in DEMO_PROMPTS:
    print(f"PROMPT: {p}\\n  BEFORE: {before[p]}\\n  AFTER : {generate(tuned, p)}\\n")
""")
md("""
What to look for: shorter answers, requested formats respected, a polite refusal for the privacy request.
What you should **not** expect: new facts. DPO re-weights answers the model could already produce; it does not
teach it your real refund policy. That is what SFT/RAG are for.
""")
code("""
del dpo_trainer, tuned, policy
gc.collect(); torch.cuda.empty_cache() if DEVICE == "cuda" else None
print(f"Elapsed so far: {(time.time() - T0) / 60:.1f} min")
""")

# ---------------------------------------------------------------- Experiments
md("""
## Experiments (optional, ~4 min)

Each run is 40 steps to stay inside the time budget. Set `RUN_EXPERIMENTS = False` to skip.

1. **beta**: 0.05 vs 0.5. Small beta lets the policy drift further from the reference (bigger log-ratio moves);
   large beta keeps it on a short leash.
2. **Learning rate**: try `lr=5e-4` and watch the margins explode / generations degrade.
3. **Data noise**: flip 30% of training labels. Margins grow more slowly and held-out accuracy drops: the
   model is being told "rude is good" 30% of the time.
""")
code("""
RUN_EXPERIMENTS = True
exp = {}
if RUN_EXPERIMENTS:
    for name, kw in {"beta=0.05": dict(beta=0.05), "beta=0.5": dict(beta=0.5),
                     "flip 30%": dict(beta=0.1, flip_frac=0.3)}.items():
        t = run_dpo(max_steps=40, output_dir=f"./outputs/exp-{name}", **kw)
        exp[name] = dpo_logs(t)
        ev = [x for x in t.state.log_history if "eval_rewards/accuracies" in x]
        print(name, "held-out eval_rewards/accuracies:", round(ev[-1]["eval_rewards/accuracies"], 3) if ev else "n/a")
        del t; gc.collect(); torch.cuda.empty_cache() if DEVICE == "cuda" else None

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for name, df in exp.items():
        ax[0].plot(df["step"], df["rewards/margins"], label=name)
        ax[1].plot(df["step"], df["rewards/chosen"], label=name)
    ax[0].set_title("rewards/margins"); ax[1].set_title("rewards/chosen")
    for a in ax: a.legend(); a.set_xlabel("step")
    plt.tight_layout(); plt.show()
""")
code("""
# Try it yourself: high learning rate. Uncomment to run (~1 min).
# t = run_dpo(beta=0.1, lr=5e-4, max_steps=40, output_dir="./outputs/exp-highlr")
# plot_dpo(dpo_logs(t), "lr = 5e-4")
# print(generate(t.model.eval(), DEMO_PROMPTS[1]))
""")

# ---------------------------------------------------------------- Part C
md("""
## Part C (optional): "RL with a reward function" via GRPO

DPO needs pairs. When you can **score** an answer with code (format checks, length, unit tests), you can do
online RL instead: sample several answers per prompt, score them, and push the policy towards the
above-average ones. **GRPO** (Group Relative Policy Optimization) does this without a value model: the
advantage of each sample is its reward minus the group mean (divided by the group std).

`GRPOTrainer` exists in `trl>=0.14`. This cell is wrapped in `try/except` so the notebook never breaks.
Our rule-based reward: +1 if the answer is <= 60 words, +1 if it uses bullets when asked, -1 if it contains
rude phrases.
""")
code("""
RUN_GRPO = True

def rule_reward(completions, prompts=None, **kwargs):
    scores = []
    for i, c in enumerate(completions):
        text = c[-1]["content"] if isinstance(c, list) else c          # conversational or plain
        p = prompts[i] if prompts is not None else ""
        p = p[-1]["content"] if isinstance(p, list) else p
        s = 0.0
        s += 1.0 if len(text.split()) <= 60 else -0.5
        if "bullet" in p.lower():
            s += 1.0 if sum(l.strip().startswith(("-", "*", "•")) for l in text.splitlines()) >= 2 else -1.0
        if any(b in text.lower() for b in ["calm down", "not our problem", "obviously"]):
            s -= 1.0
        scores.append(s)
    return scores

if RUN_GRPO:
    try:
        from trl import GRPOConfig, GRPOTrainer
        grpo_ds = Dataset.from_list([{"prompt": to_conv(r)["prompt"]} for r in train_rows])
        gcfg = GRPOConfig(output_dir="./outputs/grpo-lora", learning_rate=1e-5, max_steps=30,
                          per_device_train_batch_size=4, num_generations=4, max_completion_length=64,
                          logging_steps=5, save_strategy="no", report_to="none", fp16=FP16, seed=SEED)
        grpo = GRPOTrainer(model=load_policy(), reward_funcs=rule_reward, args=gcfg, train_dataset=grpo_ds,
                           processing_class=tok,
                           peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                                                  target_modules=["q_proj", "v_proj"]))
        grpo.train()
        g = pd.DataFrame([x for x in grpo.state.log_history if "reward" in x])
        display(g[[c for c in ["step", "reward", "reward_std", "kl"] if c in g]])
        print(generate(grpo.model.eval(), DEMO_PROMPTS[0]))
    except Exception as e:
        print(f"GRPO part skipped ({type(e).__name__}: {e}). Upgrade with: %pip install -U 'trl>=0.14,<0.20'")
print(f"Total elapsed: {(time.time() - T0) / 60:.1f} min")
""")

# ---------------------------------------------------------------- Wrap-up
md("""
## Key takeaways

- **RLHF** = preference data -> reward model (Bradley-Terry) -> RL (PPO) against that reward with a KL leash.
- **DPO** collapses stages 2 and 3 into one supervised-looking loss on pairs; the reference model provides the
  leash, beta sets its length.
- Watch `rewards/margins` and `rewards/accuracies`, but also *read generations*: margins can rise while quality drops.
- **Data quality is the product.** 30% flipped labels visibly slows learning; systematically biased labels
  (e.g. raters preferring long answers) would teach the bias perfectly.
- Preference tuning shifts **behaviour** (format, tone, length, refusals). It does not add **knowledge**.
- When you can write a reward *function*, online RL (GRPO/PPO) is an option without any pairs.

## Exercises / Challenges

**Challenge 1: Hack the reward model.** Using the Part A probe cell, find a response that scores higher than
the correct answer while being wrong or unhelpful. What does that say about optimising a policy against this RM
with PPO? How would you fix the data?

**Challenge 2: Over-refusal audit.** Add 10 pairs where the *chosen* answer is a refusal of a **benign**
request (e.g. "How do I delete my own account?"), retrain DPO, and test on `DATASETS/eval_prompts.jsonl`
prompts with `"should_refuse": false`. Measure how many benign prompts are now refused.

<details><summary>Hints</summary>

1. Try very short, confident answers ("No.") or answers that copy words from the prompt. Fix: add pairs where the
   short answer is *rejected* because it is wrong; add accuracy-focused pairs; ensemble RMs; keep a KL penalty.
2. Use a simple refusal detector (`"I can't"`, `"unable to"`). Expect the refusal rate on benign prompts to rise:
   preference data directly shapes refusal behaviour.
</details>
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
})
nbformat.validate(nb)
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells), nbformat.validate OK")
