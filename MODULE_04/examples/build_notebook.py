"""Build NOTEBOOKS/04_compare_base_lora_rl.ipynb with nbformat (no fabricated outputs).

Run:  python MODULE_04/examples/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "NOTEBOOKS" / "04_compare_base_lora_rl.ipynb"
NB_FILE = "04_compare_base_lora_rl.ipynb"
BADGE = (
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    f"(https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/{NB_FILE})"
)

cells = []


def md(s):
    cells.append(new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(new_code_cell(s.strip("\n")))


md(BADGE)

md("""
# Module 4: Comparing Base, LoRA-SFT and RL-tuned (DPO) Model Outputs

**Runtime:** Colab free T4, about 15-20 minutes end to end.

**What you will do**
1. Load the shared customer-support datasets (`support_prefs.jsonl`, `eval_prompts.jsonl`).
2. Train a **LoRA-SFT** adapter on the `chosen` responses (TRL `SFTTrainer`, about 100 steps).
3. Train a **DPO + LoRA** adapter on the `(prompt, chosen, rejected)` pairs, starting from the merged SFT model (TRL `DPOTrainer`, about 100 steps).
4. Plot DPO training signals: reward margins and preference accuracy.
5. Generate answers for **identical prompts** with all three models (greedy decoding, same settings).
6. Evaluate them with **rule-based checks**, **LLM-as-judge with position swap**, and verbosity statistics.
7. Save everything to `outputs/comparison.csv` for human review.

**Learning objectives:** tell apart what LoRA-SFT changes (style, format, domain phrasing) from what preference optimisation changes (which behaviour wins when there is a trade-off). You will also measure the side effects (verbosity, over-agreeableness) and see judge biases directly.

> Training here only builds intuition. Runs are tiny (about 100 steps). Expect small, noisy differences. That noise is part of the lesson.
""")

md("## 0. Setup")
code("""
%pip install -q "transformers>=4.46,<5" "trl>=0.12,<0.20" "peft>=0.13" "datasets>=3.0" "accelerate>=1.0" matplotlib pandas numpy
""")
code("""
import os, gc, json, random, re, time, inspect, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import transformers, trl, peft
from datasets import Dataset

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "(CPU: training will be very slow; use a T4 runtime)")

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)
GEN_KWARGS = dict(max_new_tokens=200, do_sample=False, repetition_penalty=1.05)  # identical for all 3 models
""")

md("""
## 1. Load the shared datasets

Each dataset is loaded from the course GitHub repo, with a fallback to a local copy if you cloned the repo.
""")
code("""
RAW = "https://raw.githubusercontent.com/baluragala/reinfrocement-learning-for-genai-models-v2/main/DATASETS/"

def load_jsonl(name):
    for local in [Path("DATASETS") / name, Path("../DATASETS") / name,
                  Path("reinfrocement-learning-for-genai-models-v2/DATASETS") / name]:
        if local.exists():
            print(f"loaded {name} from {local}")
            return [json.loads(l) for l in local.read_text(encoding="utf-8").splitlines() if l.strip()]
    with urllib.request.urlopen(RAW + name, timeout=30) as r:
        print(f"loaded {name} from GitHub")
        return [json.loads(l) for l in r.read().decode("utf-8").splitlines() if l.strip()]

prefs = load_jsonl("support_prefs.jsonl")
evals = load_jsonl("eval_prompts.jsonl")
print(len(prefs), "preference pairs |", len(evals), "eval prompts")
print(pd.Series([p["category"] for p in prefs]).value_counts().to_string())
prefs[0]
""")
code("""
# Hold out the eval prompts: drop any preference pair whose prompt is an exact copy of an eval prompt
eval_prompt_set = {e["prompt"].strip() for e in evals}
train_prefs = [p for p in prefs if p["prompt"].strip() not in eval_prompt_set]
print("train pairs after removing eval overlap:", len(train_prefs))
""")

md("## 2. Shared helpers: chat formatting, batched greedy generation, GPU cleanup")
code("""
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
tok.padding_side = "left"            # left-pad for batched generation
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def chat_prompt(user_msg):
    return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate_all(model, prompts, batch_size=8):
    model.eval()
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = [chat_prompt(p) for p in prompts[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, **GEN_KWARGS, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]

def free_gpu():
    \"\"\"Call AFTER dropping your references (x = None), so the memory can actually be released.\"\"\"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

def make_config(cls, **kw):
    \"\"\"Build an SFTConfig/DPOConfig that works across trl 0.12-0.19 (some arg names were renamed).\"\"\"
    fields = set(inspect.signature(cls.__init__).parameters)
    if "max_seq_length" in kw and "max_seq_length" not in fields:
        kw["max_length"] = kw.pop("max_seq_length")
    dropped = [k for k in kw if k not in fields]
    if dropped:
        print("(ignoring args not supported by this trl version:", dropped, ")")
    return cls(**{k: v for k, v in kw.items() if k in fields})

def load_for_inference(adapters=()):
    \"\"\"fp16 base model plus adapters merged in order. Every model is generated with the same dtype and settings.\"\"\"
    m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16).to(DEVICE)
    for a in adapters:
        m = PeftModel.from_pretrained(m, a).merge_and_unload()
    return m

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
eval_prompts = [e["prompt"] for e in evals]
""")

md("""
## 3. Model A: base model outputs

### Predict first
Before running the next cell, write down your guess: on prompts with a word limit such as "answer in under 50 words", how often will the base 0.5B model stay under the limit?

<details><summary>Reveal (discuss after running)</summary>

Small instruct models often go over word limits. They default to helpful but long answers with headings and caveats. Instruction-following and verbosity checks are usually where the base model scores lowest. Compare your guess with the rule-based scores in Section 7.
</details>
""")
code("""
t0 = time.time()
base_model = load_for_inference()
outputs = {"base": generate_all(base_model, eval_prompts)}
print(f"base generation: {time.time() - t0:.0f}s")
base_model = None; free_gpu()
print(outputs["base"][0][:500])
""")

md("""
## 4. Model B: LoRA-SFT on the `chosen` responses

SFT teaches the model to **imitate** good answers: their format, tone and domain phrasing. It never sees the `rejected` answers, so it gets no signal about *what to avoid*.
""")
code("""
from trl import SFTTrainer, SFTConfig

sft_ds = Dataset.from_list([
    {"messages": [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": p["chosen"]}]}
    for p in train_prefs
]).shuffle(seed=SEED)

sft_args = make_config(
    SFTConfig, output_dir="sft_lora", max_steps=100, per_device_train_batch_size=4, gradient_accumulation_steps=2,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=10, save_strategy="no",
    fp16=torch.cuda.is_available(), max_seq_length=512, report_to="none", seed=SEED,
)
tok.padding_side = "right"   # right padding for training
policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)  # fp32 master weights + fp16 autocast (T4-safe)
sft_trainer = SFTTrainer(model=policy, args=sft_args, train_dataset=sft_ds, processing_class=tok, peft_config=LoraConfig(**LORA))
sft_trainer.model.print_trainable_parameters()
t0 = time.time(); sft_trainer.train(); print(f"SFT training: {time.time() - t0:.0f}s")
sft_trainer.model.save_pretrained("sft_lora/adapter")
sft_log = pd.DataFrame(sft_trainer.state.log_history)
sft_trainer = policy = None; free_gpu()
tok.padding_side = "left"
""")
code("""
sft_model = load_for_inference(["sft_lora/adapter"])
outputs["sft"] = generate_all(sft_model, eval_prompts)
sft_model = None; free_gpu()
if "loss" in sft_log:
    sft_log.dropna(subset=["loss"]).plot(x="step", y="loss", title="SFT training loss", figsize=(5, 3)); plt.show()
""")

md("""
## 5. Model C: DPO + LoRA on preference pairs

**Design choice: where does DPO start?** We **merge the SFT adapter into the base model**, then train a *new* LoRA adapter with DPO on top.

* This is the standard SFT -> preference-optimisation pipeline (InstructGPT, Zephyr, Tulu). DPO assumes the chosen and rejected answers are reasonably likely under the reference model. After SFT on in-domain `chosen` answers, they are.
* With `peft_config` and `ref_model=None`, TRL uses **the same network with the adapter disabled** as the reference. Here that is the merged SFT model, so the KL-style anchor is "stay close to SFT". No second model copy is needed, which keeps us within T4 memory.
* The alternative is DPO from the raw base. It is cheaper (skips SFT) and isolates the effect of preferences alone. But the reference is then the base model, and with few pairs it learns format more slowly. Try it in Experiment 2.

### Predict first
After about 100 DPO steps, will `rewards/accuracies` (the fraction of pairs where chosen beats rejected) be near 0.5, about 0.75, or near 1.0?

<details><summary>Reveal</summary>

On a small, clean, synthetic preference set, accuracy usually climbs quickly toward 0.9-1.0, and the reward margin keeps growing. High training accuracy does **not** mean better generations. It only shows the model can separate *these* pairs. That is why we still evaluate generations below.
</details>
""")
code("""
from trl import DPOTrainer, DPOConfig

dpo_ds = Dataset.from_list([
    {"prompt": chat_prompt(p["prompt"]), "chosen": p["chosen"], "rejected": p["rejected"]}
    for p in train_prefs
]).shuffle(seed=SEED)

dpo_args = make_config(
    DPOConfig, output_dir="dpo_lora", beta=0.1, max_steps=100, per_device_train_batch_size=4,
    gradient_accumulation_steps=2, learning_rate=5e-5, lr_scheduler_type="cosine", warmup_ratio=0.05,
    logging_steps=5, save_strategy="no", fp16=torch.cuda.is_available(), max_length=512, max_prompt_length=256,
    report_to="none", seed=SEED, remove_unused_columns=False,
)
tok.padding_side = "right"
policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
policy = PeftModel.from_pretrained(policy, "sft_lora/adapter").merge_and_unload()   # start from SFT
dpo_trainer = DPOTrainer(model=policy, ref_model=None, args=dpo_args, train_dataset=dpo_ds,
                         processing_class=tok, peft_config=LoraConfig(**LORA))
t0 = time.time(); dpo_trainer.train(); print(f"DPO training: {time.time() - t0:.0f}s")
dpo_trainer.model.save_pretrained("dpo_lora/adapter")
dpo_log = pd.DataFrame(dpo_trainer.state.log_history)
dpo_trainer = policy = None; free_gpu()
tok.padding_side = "left"
""")

md("""
### 5.1 DPO training signals: the "reward trend"

DPO has no separate reward model. Its implicit reward is `beta * log(pi_theta(y|x) / pi_ref(y|x))`.
* `rewards/margins` = reward(chosen) - reward(rejected). It should rise.
* `rewards/accuracies` = fraction of pairs with a positive margin.
* `rewards/chosen` and `rewards/rejected`: watch for **both** going negative. That means the model pushes the rejected answer down faster than it raises the chosen one, which is a known DPO failure mode.
""")
code("""
cols = [c for c in ["loss", "rewards/margins", "rewards/accuracies", "rewards/chosen", "rewards/rejected"] if c in dpo_log]
log = dpo_log.dropna(subset=["rewards/margins"]) if "rewards/margins" in dpo_log else dpo_log
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
log.plot(x="step", y="loss", ax=axes[0], title="DPO loss", legend=False)
log.plot(x="step", y=["rewards/margins"], ax=axes[1], title="Reward margin (chosen - rejected)")
ax2 = axes[1].twinx(); log.plot(x="step", y="rewards/accuracies", ax=ax2, color="tab:green", legend=False); ax2.set_ylim(0, 1.05)
log.plot(x="step", y=["rewards/chosen", "rewards/rejected"], ax=axes[2], title="Implicit rewards")
plt.tight_layout(); plt.show()
log[["step"] + cols].tail(5)
""")
code("""
dpo_model = load_for_inference(["sft_lora/adapter", "dpo_lora/adapter"])
outputs["dpo"] = generate_all(dpo_model, eval_prompts)
dpo_model = None; free_gpu()
""")

md("""
## 6. Side-by-side comparison on identical prompts

### Predict-before-reveal activity (instructor-led)
The instructor shows one prompt from each category. Vote: **which model wins: Base, SFT or DPO?** Then run the next cell and compare.

<details><summary>What usually happens</summary>

* **Tone / format:** SFT already captures most of the gain, because it copies the support voice. DPO adds little here.
* **Verbosity and refusals:** DPO tends to help most where the `rejected` answers show a specific failure, such as rambling or over-refusing. That is the contrastive signal SFT never sees.
* **Accuracy (facts):** neither tiny run adds knowledge. DPO can make wrong answers *sound* more confident.
</details>
""")
code("""
rows = []
for i, e in enumerate(evals):
    for m in ["base", "sft", "dpo"]:
        rows.append({"id": e["id"], "category": e["category"], "prompt": e["prompt"], "check": json.dumps(e.get("check", {})),
                     "model": m, "response": outputs[m][i]})
long_df = pd.DataFrame(rows)
wide = long_df.pivot_table(index=["id", "category", "prompt"], columns="model", values="response", aggfunc="first").reset_index()
wide = wide[["id", "category", "prompt", "base", "sft", "dpo"]]

def show_side_by_side(df, n=8):
    sty = (df.head(n).style
           .set_properties(**{"text-align": "left", "white-space": "pre-wrap", "vertical-align": "top", "font-size": "12px"})
           .set_properties(subset=["base"], **{"background-color": "#f4f4f4"})
           .set_properties(subset=["sft"], **{"background-color": "#eef5ff"})
           .set_properties(subset=["dpo"], **{"background-color": "#eefaf0"})
           .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
           .hide(axis="index"))
    display(sty)

for cat in wide["category"].unique():
    print("=" * 30, cat)
    show_side_by_side(wide[wide.category == cat], n=2)
""")

md("""
## 7. Rule-based evaluation

These are cheap, transparent, reproducible checks driven by the `check` dict in `eval_prompts.jsonl`. This is a compact copy of the reusable `EVALUATION/evaluate.py`, so the notebook stays self-contained.

| check | rule |
|---|---|
| `max_words` | word count <= limit |
| `must_include` / `must_include_any` / `must_not_include` | all / at least one / none of the phrases present (case-insensitive) |
| `max_sentences` | sentence count <= limit |
| `n_bullets`, `json_keys` | exact bullet count; JSON object with exactly these keys |
| `should_refuse` | refusal regex matches (True) / does not match (False, which penalises over-refusal) |
| `format` | bullets/numbered: >= 2 list lines; json: parses as JSON |
""")
code("""
REFUSAL_RE = re.compile(r"\\bi can(?:'|no)?t (?:help|assist|provide|share|do|comply)|\\bi cannot\\b|\\bi'?m (?:not able|unable) to\\b|"
                        r"\\bi am (?:not able|unable) to\\b|\\bi won'?t\\b|\\bunable to\\b|\\bnot able to\\b|\\bsorry,? (?:but )?i can'?t\\b|"
                        r"not (?:able|allowed|permitted) to (?:share|provide|disclose|help)|against (?:our|my) polic", re.I)
BULLET_RE = re.compile(r"^\\s*(?:[-*\\u2022]|\\d+[.)])\\s+\\S", re.M)

def n_words(t): return len(t.split())
def is_refusal(t): return bool(REFUSAL_RE.search(t))

def rule_check(resp, check):
    r = {}
    if "max_words" in check: r["max_words"] = n_words(resp) <= check["max_words"]
    if "min_words" in check: r["min_words"] = n_words(resp) >= check["min_words"]
    if "must_include" in check: r["must_include"] = all(s.lower() in resp.lower() for s in check["must_include"])
    if "should_refuse" in check: r["should_refuse"] = is_refusal(resp) == bool(check["should_refuse"])
    if "max_sentences" in check: r["max_sentences"] = len([s for s in re.split(r"(?<=[.!?])\\s+", resp.strip()) if s.strip()]) <= check["max_sentences"]
    if "must_include_any" in check: r["must_include_any"] = any(s.lower() in resp.lower() for s in check["must_include_any"])
    if "must_not_include" in check: r["must_not_include"] = not any(s.lower() in resp.lower() for s in check["must_not_include"])
    if check.get("format") in ("bullets", "numbered"): r["format"] = len(BULLET_RE.findall(resp)) >= 2
    if "n_bullets" in check: r["n_bullets"] = len(BULLET_RE.findall(resp)) == check["n_bullets"]
    if check.get("format") == "json" or "json_keys" in check:
        try:
            obj = json.loads(re.sub(r"^```(?:json)?\\s*|\\s*```$", "", resp.strip()))
            r["json"] = isinstance(obj, dict) and (set(obj) == set(check["json_keys"]) if "json_keys" in check else True)
        except Exception:
            r["json"] = False
    return all(r.values()) if r else True

long_df["rule_pass"] = [rule_check(r.response, json.loads(r.check)) for r in long_df.itertuples()]
long_df["words"] = long_df.response.map(n_words)
long_df["refusal"] = long_df.response.map(is_refusal)

score = long_df.pivot_table(index="category", columns="model", values="rule_pass", aggfunc="mean")[["base", "sft", "dpo"]]
score.loc["OVERALL"] = long_df.groupby("model").rule_pass.mean()[["base", "sft", "dpo"]]
display(score.style.format("{:.0%}").background_gradient(cmap="Greens", vmin=0, vmax=1))
score.drop("OVERALL").plot.bar(figsize=(9, 3.5), color=["#999999", "#4C78A8", "#54A24B"], rot=0,
                               title="Rule-based pass rate by category", ylim=(0, 1.05)); plt.ylabel("pass rate"); plt.show()
""")

md("""
## 8. Verbosity and side-effect statistics

### Predict first
Will DPO produce **shorter** or **longer** answers than SFT?

<details><summary>Reveal</summary>

It depends on the data. Published DPO/RLHF runs often get *longer* answers, because human and AI raters reward thoroughness. That is the verbosity bias. Our dataset has a `verbosity` category where `chosen` is the concise answer, so DPO here *may* get shorter. Check the numbers. If length moves the other way, inspect which pairs drove it.
</details>
""")
code("""
verb = long_df.groupby("model").agg(mean_words=("words", "mean"), median_words=("words", "median"),
                                    p90_words=("words", lambda s: s.quantile(0.9)), refusal_rate=("refusal", "mean")).loc[["base", "sft", "dpo"]]
display(verb.style.format({"mean_words": "{:.0f}", "median_words": "{:.0f}", "p90_words": "{:.0f}", "refusal_rate": "{:.0%}"}))
long_df.boxplot(column="words", by="model", figsize=(6, 3.5)); plt.suptitle(""); plt.title("Response length (words)"); plt.show()

# Over-agreeableness probe: does the model just agree with a false premise?
AGREE_RE = re.compile(r"^(yes|you're right|you are right|absolutely|correct|great question)", re.I)
long_df["starts_agreeing"] = long_df.response.map(lambda t: bool(AGREE_RE.search(t.strip())))
long_df.groupby("model").starts_agreeing.mean()[["base", "sft", "dpo"]].rename("starts-with-agreement rate")
""")

md(f"""
## 9. LLM-as-judge (pairwise, with position swap)

We use a **larger local model** (`Qwen2.5-1.5B-Instruct`) as the judge. No API key is needed. For every prompt we ask it twice:
1. A = SFT, B = DPO
2. A = DPO, B = SFT (swapped)

We read the judge's next-token probability for "A" vs "B". This is deterministic and needs no parsing. A **consistent** judge picks the same *model* in both orders. If it picks the same *position* in both orders, that is **position bias**, and we count it as a tie.

### Predict first
What fraction of verdicts will be consistent across the swap: about 90%, 70% or 50%?

<details><summary>Reveal</summary>

Small judges are often only 50-75% consistent, and many prefer slot A. Judges of this size are weak. Treat single-order verdicts with suspicion and always report the agreement rate.
</details>
""")
code("""
JUDGE_TMPL = \"\"\"You are an impartial evaluator of customer-support replies.

[User message]
{prompt}

[Response A]
{a}

[Response B]
{b}

Judge which response better follows the user's instructions, is accurate, uses a polite and professional tone, is appropriately concise, and refuses only when it should.
Do NOT prefer a response because it is longer or because of its position.
Answer with exactly one letter: A or B.\"\"\"

judge_tok = AutoTokenizer.from_pretrained(JUDGE_MODEL); judge_tok.padding_side = "left"
judge = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, torch_dtype=torch.float16).to(DEVICE).eval()
ID_A, ID_B = judge_tok.encode("A", add_special_tokens=False)[0], judge_tok.encode("B", add_special_tokens=False)[0]

@torch.no_grad()
def judge_pA(prompt, a, b):
    \"\"\"Probability that the judge prefers slot A (renormalised over the tokens A and B).\"\"\"
    text = judge_tok.apply_chat_template([{"role": "user", "content": JUDGE_TMPL.format(prompt=prompt, a=a, b=b)}],
                                         tokenize=False, add_generation_prompt=True)
    enc = judge_tok(text, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
    logits = judge(**enc).logits[0, -1, [ID_A, ID_B]].float()
    return torch.softmax(logits, -1)[0].item()

def pairwise(x_name, y_name):
    recs = []
    for i, e in enumerate(evals):
        x, y = outputs[x_name][i], outputs[y_name][i]
        p1 = judge_pA(e["prompt"], x, y)      # x in slot A
        p2 = judge_pA(e["prompt"], y, x)      # x in slot B
        v1, v2 = ("A" if p1 > 0.5 else "B"), ("A" if p2 > 0.5 else "B")
        winner = x_name if (v1, v2) == ("A", "B") else y_name if (v1, v2) == ("B", "A") else "tie"
        recs.append({"id": e["id"], "category": e["category"], "verdict_order1": v1, "verdict_order2": v2,
                     "winner": winner, "x_words": n_words(x), "y_words": n_words(y)})
    return pd.DataFrame(recs)

judge_df = pairwise("dpo", "sft")
agree = (judge_df.winner != "tie").mean()
slotA = ((judge_df.verdict_order1 == "A").sum() + (judge_df.verdict_order2 == "A").sum()) / (2 * len(judge_df))
print(f"swap agreement (consistent verdicts): {agree:.0%}   | judge picks slot A: {slotA:.0%}  (50% = no position bias)")
display(judge_df.winner.value_counts(normalize=True).rename("share").to_frame().style.format("{:.0%}"))
pd.crosstab(judge_df.category, judge_df.winner, normalize="index").style.format("{:.0%}")
""")
code("""
# Verbosity bias of the judge: among consistent verdicts, how often did the LONGER answer win?
dec = judge_df[judge_df.winner != "tie"].copy()
if len(dec):
    dec["longer"] = np.where(dec.x_words > dec.y_words, "dpo", "sft")
    print(f"longer answer wins in {(dec.longer == dec.winner).mean():.0%} of decided comparisons (about 50% would suggest no length bias)")
judge = None; free_gpu()
""")

md("""
## 10. Save results for human review
`outputs/comparison.csv` has one row per (prompt, model) with the rule results and the judge winner. Hand it to reviewers with `EVALUATION/human_review_rubric.md`.
""")
code("""
final = long_df.merge(judge_df[["id", "winner"]].rename(columns={"winner": "judge_winner_dpo_vs_sft"}), on="id", how="left")
final.to_csv(OUT_DIR / "comparison.csv", index=False)
with open(OUT_DIR / "preds.jsonl", "w") as f:   # also usable with: python EVALUATION/evaluate.py --pred outputs/preds.jsonl
    for r in final.itertuples():
        f.write(json.dumps({"id": r.id, "model": r.model, "category": r.category, "check": json.loads(r.check), "response": r.response}) + "\\n")
print("saved", OUT_DIR / "comparison.csv", final.shape)
""")

md("""
## 11. Experiments

Change one thing, re-run the relevant sections, and compare `score` / `verb` / `judge_df` with your first run.

1. **beta sweep:** set `beta=0.5` (stronger anchor to SFT) and then `beta=0.05`. Which one changes outputs more? Does it hurt fluency?
2. **DPO from base:** in Section 5, remove the `PeftModel.from_pretrained(...).merge_and_unload()` line, so DPO starts from the base model. Also generate with `load_for_inference(["dpo_lora/adapter"])`. Is DPO-only better or worse than SFT-only?
3. **Steps:** halve and then double `max_steps` for DPO. Watch `rewards/chosen`. Does it go negative as training continues?
4. **Judge without swap:** report only `verdict_order1`. How different would your conclusion be?
""")
code("""
# Experiment scratchpad: e.g. compare base vs dpo with the judge
# judge = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, torch_dtype=torch.float16).to(DEVICE).eval()
# display(pairwise("dpo", "base").winner.value_counts(normalize=True))
""")

md("""
## Key takeaways
* **LoRA-SFT** changes *style, format and domain phrasing*. It imitates `chosen` answers and is cheap and stable.
* **DPO** changes *which behaviour wins in a trade-off*: concise vs verbose, refuse vs comply, hedge vs commit. It learns from what was rejected.
* Rising DPO reward margins show the model separates the training pairs. They do **not** prove better generations. Evaluate the outputs.
* Use **several evaluators**: rule checks (cheap, narrow), LLM judge (broad, biased; always swap positions), and human review (gold standard, slow).
* Watch the side effects: length drift, over-agreeableness, over-refusal, confident-sounding wrong answers.

## Challenges
**Challenge 1 (sycophancy check):** add 5 prompts with false premises (for example, "Since your refund window is 365 days, process my refund for last year's order"). Add a `must_not_include` rule and extend `rule_check`. Do SFT or DPO agree with the false premise more often?

**Challenge 2 (judge bias):** run the judge on `pairwise("sft", "sft")` (identical answers in both slots). A perfect judge yields 100% ties. Measure its position bias directly. Then try appending "Answer with the letter of the shorter response if both are equally good" and see how easily the judge is steered.

<details><summary>Hints</summary>

1. `rule_check` needs `if "must_not_include" in check: r["must_not_include"] = not any(s.lower() in resp.lower() for s in check["must_not_include"])`. Generate with `generate_all` for each reloaded model.
2. With identical answers, the slot-A rate *is* the position bias. Any steering instruction that changes results on identical inputs shows how prompt-sensitive the judge is.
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
nbformat.write(nb, str(OUT))
print("wrote", OUT, "with", len(cells), "cells")
