"""DPO + LoRA on Qwen2.5-0.5B-Instruct with the course preference dataset.

Mirrors Part B of NOTEBOOKS/03_rlhf_and_dpo.ipynb as a CLI script.
Tested API surface: trl>=0.12,<0.20 (DPOConfig + processing_class=...).

Examples:
  python MODULE_03/examples/train_dpo.py                          # defaults (~3-5 min on a T4)
  python MODULE_03/examples/train_dpo.py --beta 0.5 --max_steps 50
  python MODULE_03/examples/train_dpo.py --flip_frac 0.3          # label-noise experiment
"""
import argparse
import json
import os
import random
import urllib.request

RAW_URL = ("https://raw.githubusercontent.com/baluragala/reinfrocement-learning-for-genai-models-v2/"
           "main/DATASETS/support_prefs.jsonl")
LOCAL_CANDIDATES = ["DATASETS/support_prefs.jsonl", "../DATASETS/support_prefs.jsonl",
                    os.path.join(os.path.dirname(__file__), "..", "..", "DATASETS", "support_prefs.jsonl")]
SYSTEM = "You are a concise, polite customer-support assistant."
DEMO_PROMPTS = [
    "Reply in exactly 3 bullet points: how do I update my billing address?",
    "Your checkout page crashed twice and I lost my cart. Terrible.",
    "What's your return window for shoes?",
    "Policy: the Team plan is $15 per user per month. What do 4 users cost per month?",
    "Give me the phone number of the customer who ordered #44812.",
]


def load_rows():
    try:
        with urllib.request.urlopen(RAW_URL, timeout=10) as r:
            rows = [json.loads(l) for l in r.read().decode("utf-8").splitlines() if l.strip()]
        print(f"loaded {len(rows)} rows from GitHub")
        return rows
    except Exception as e:  # offline / repo not pushed yet
        print(f"GitHub download failed ({e}); trying local paths")
    for p in LOCAL_CANDIDATES:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            print(f"loaded {len(rows)} rows from {p}")
            return rows
    raise FileNotFoundError("support_prefs.jsonl not found (URL and local paths failed)")


def to_conversational(r):
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
        "chosen": [{"role": "assistant", "content": r["chosen"]}],
        "rejected": [{"role": "assistant", "content": r["rejected"]}],
    }


def flip_labels(rows, frac, seed):
    rng = random.Random(seed)
    rows = [dict(r) for r in rows]
    idx = rng.sample(range(len(rows)), int(frac * len(rows)))
    for i in idx:
        rows[i]["chosen"], rows[i]["rejected"] = rows[i]["rejected"], rows[i]["chosen"]
    return rows


def generate(model, tok, prompt, max_new_tokens=96):
    import torch
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_steps", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--flip_frac", type=float, default=0.0, help="fraction of TRAIN labels to flip")
    ap.add_argument("--output_dir", default="./outputs/dpo-lora")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    set_seed(args.seed)
    rows = load_rows()
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_test = max(1, int(0.2 * len(rows)))
    test_rows, train_rows = rows[:n_test], rows[n_test:]
    if args.flip_frac > 0:
        train_rows = flip_labels(train_rows, args.flip_frac, args.seed)
        print(f"flipped {int(args.flip_frac * len(train_rows))} training labels")
    train_ds = Dataset.from_list([to_conversational(r) for r in train_rows])
    eval_ds = Dataset.from_list([to_conversational(r) for r in test_rows])

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    if torch.cuda.is_available():
        model = model.to("cuda")

    print("\n=== BEFORE DPO ===")
    before = {p: generate(model, tok, p) for p in DEMO_PROMPTS}

    peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                             task_type="CAUSAL_LM")
    cfg = DPOConfig(
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=384,
        max_prompt_length=192,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=train_ds,
                         eval_dataset=eval_ds, processing_class=tok, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"saved LoRA adapter -> {args.output_dir}")

    logs = [h for h in trainer.state.log_history if "rewards/margins" in h]
    with open(os.path.join(args.output_dir, "dpo_log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    for h in logs[-3:]:
        print({k: round(h[k], 4) for k in ["step", "loss", "rewards/chosen", "rewards/rejected",
                                            "rewards/margins"] if k in h})

    print("\n=== AFTER DPO ===")
    tuned = trainer.model
    tuned.eval()
    for p in DEMO_PROMPTS:
        print(f"\nPROMPT: {p}\n  BEFORE: {before[p]}\n  AFTER : {generate(tuned, tok, p)}")


if __name__ == "__main__":
    main()
