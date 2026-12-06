"""Generate responses to the eval prompts for a model variant (base | sft | dpo).

Also computes a per-response KL proxy vs the frozen base model:
    kl_proxy = (log p_policy(y|x) - log p_base(y|x)) / len(y)   for y ~ policy
averaged over the eval set, this is a Monte-Carlo estimate of per-token KL(policy || base).

Usage: python -m rlgenai.generate --config configs/default.yaml --variant dpo
Output: <eval.output_dir>/generations_<variant>.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_config
from .data import format_chat_prompt, load_jsonl, validate_records
from .logging_utils import get_logger, set_seed, write_jsonl

VARIANTS = ("base", "sft", "dpo")


def load_policy(cfg, variant: str, sft_adapter: Optional[str] = None, dpo_adapter: Optional[str] = None):
    """Rebuild a policy: base | base+SFT(merged) | base+SFT(merged)+DPO adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from .modeling import load_tokenizer, torch_dtype

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    tok = load_tokenizer(cfg.model.base_model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, torch_dtype=torch_dtype(cfg.model.dtype))
    if variant in ("sft", "dpo"):
        sft_adapter = sft_adapter or str(Path(cfg.sft.output_dir) / "final")
        dpo_adapter = dpo_adapter or str(Path(cfg.dpo.output_dir) / "final")
        lineage = Path(dpo_adapter) / "lineage.json"
        if variant == "dpo" and lineage.exists():
            sft_adapter = json.loads(lineage.read_text()).get("sft_adapter") or sft_adapter
        if Path(sft_adapter).exists():
            model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
        elif variant == "sft":
            raise FileNotFoundError(f"SFT adapter not found: {sft_adapter}")
        if variant == "dpo":
            if not Path(dpo_adapter).exists():
                raise FileNotFoundError(f"DPO adapter not found: {dpo_adapter}")
            model = PeftModel.from_pretrained(model, dpo_adapter).merge_and_unload()
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model, tok


def generate_batch(model, tok, prompts: List[str], system_prompt: str, max_new_tokens: int = 200,
                   temperature: float = 0.0, batch_size: int = 8) -> List[str]:
    import torch

    tok.padding_side = "left"
    outs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        texts = [format_chat_prompt(tok, p, system_prompt) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        gen_kwargs: Dict[str, Any] = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
    return [o.strip() for o in outs]


def sequence_logprob(model, tok, prompt_text: str, response: str) -> tuple[float, int]:
    """Sum of log-probs of response tokens given the prompt, and the number of tokens."""
    import torch

    p_ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
    r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
    if r_ids.shape[1] == 0:
        return 0.0, 0
    ids = torch.cat([p_ids, r_ids], dim=1).to(model.device)
    with torch.no_grad():
        logits = model(ids).logits[:, :-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    targets = ids[:, 1:]
    tok_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    resp_lp = tok_lp[:, p_ids.shape[1] - 1:]
    return float(resp_lp.sum()), int(r_ids.shape[1])


def add_kl_proxy(rows: List[Dict], policy, ref, tok, system_prompt: str) -> None:
    for row in rows:
        pt = format_chat_prompt(tok, row["prompt"], system_prompt)
        lp_pol, n = sequence_logprob(policy, tok, pt, row["response"])
        lp_ref, _ = sequence_logprob(ref, tok, pt, row["response"])
        row["kl_proxy"] = (lp_pol - lp_ref) / n if n else 0.0


def run(cfg, variant: str, limit: Optional[int] = None) -> Path:
    import torch

    log = get_logger("rlgenai.generate")
    set_seed(cfg.seed)
    items = load_jsonl(cfg.data.eval_path)
    errs = validate_records(items, "eval")
    if errs:
        raise ValueError("Invalid eval set:\n" + "\n".join(errs[:10]))
    if limit:
        items = items[:limit]
    model, tok = load_policy(cfg, variant)
    responses = generate_batch(model, tok, [it["prompt"] for it in items], cfg.model.system_prompt,
                               cfg.eval.max_new_tokens, cfg.eval.temperature)
    rows = [dict(id=it["id"], category=it["category"], prompt=it["prompt"], check=it["check"],
                 variant=variant, response=r) for it, r in zip(items, responses)]
    if cfg.eval.compute_kl and variant != "base":
        ref, _ = load_policy(cfg, "base")
        add_kl_proxy(rows, model, ref, tok, cfg.model.system_prompt)
        del ref
    out = write_jsonl(Path(cfg.eval.output_dir) / f"generations_{variant}.jsonl", rows)
    log.info("Wrote %d generations to %s", len(rows), out)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--variant", choices=VARIANTS, default="dpo")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.variant, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
