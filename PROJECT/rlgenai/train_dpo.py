"""Stage 2: DPO on preference pairs, starting from the SFT model (TRL DPOTrainer + LoRA).

The SFT adapter is merged into the base weights; a *fresh* LoRA adapter is trained with
DPO on top. With ref_model=None and a peft_config, TRL uses the same network with the
adapter disabled as the reference policy, i.e. the reference == the SFT model.

Usage: python -m rlgenai.train_dpo --config configs/default.yaml [--sft-adapter outputs/sft/final]
Output: <dpo.output_dir>/final  (LoRA adapter; apply on top of the SFT-merged model)
        <dpo.output_dir>/merged (optional full merged weights with --merge)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import load_prefs, to_dpo_record
from .logging_utils import get_logger, set_seed, write_json
from .modeling import filter_kwargs, load_tokenizer, mixed_precision_flags, peft_lora_config, torch_dtype


def load_sft_merged(cfg, sft_adapter: str | None):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, torch_dtype=torch_dtype(cfg.model.dtype))
    if sft_adapter and Path(sft_adapter).exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
    return model


def run(cfg, sft_adapter: str | None = None, merge: bool = False) -> str:
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    log = get_logger("rlgenai.dpo")
    set_seed(cfg.seed)
    sft_adapter = sft_adapter or str(Path(cfg.sft.output_dir) / "final")
    if not Path(sft_adapter).exists():
        log.warning("SFT adapter %s not found: running DPO directly on the base model", sft_adapter)

    train_rows, val_rows = load_prefs(cfg)
    sys_prompt = cfg.model.system_prompt
    train_ds = Dataset.from_list([to_dpo_record(r, sys_prompt) for r in train_rows])
    val_ds = Dataset.from_list([to_dpo_record(r, sys_prompt) for r in val_rows]) if val_rows else None

    tok = load_tokenizer(cfg.model.base_model)
    model = load_sft_merged(cfg, sft_adapter)

    d = cfg.dpo
    args = DPOConfig(**filter_kwargs(DPOConfig, dict(
        output_dir=d.output_dir,
        max_steps=d.max_steps,
        learning_rate=d.learning_rate,
        beta=d.beta,
        per_device_train_batch_size=d.per_device_train_batch_size,
        per_device_eval_batch_size=d.per_device_train_batch_size,
        gradient_accumulation_steps=d.gradient_accumulation_steps,
        max_length=d.max_length,
        max_prompt_length=d.max_prompt_length,
        logging_steps=d.logging_steps,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=cfg.seed,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        remove_unused_columns=False,
        **mixed_precision_flags(),
    )))
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=peft_lora_config(cfg),
    )
    result = trainer.train()
    metrics = dict(result.metrics)
    if val_ds is not None:
        # eval_rewards/accuracies, eval_rewards/margins etc. on held-out pairs
        metrics.update(trainer.evaluate())
    out = Path(d.output_dir) / "final"
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    # Record which SFT adapter this DPO adapter sits on (needed to rebuild the policy).
    write_json(out / "lineage.json", {"base_model": cfg.model.base_model, "sft_adapter": sft_adapter})
    write_json(Path(d.output_dir) / "train_metrics.json", metrics)
    log.info("Saved DPO adapter to %s ; metrics=%s", out, metrics)
    if merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(Path(d.output_dir) / "merged"))
        tok.save_pretrained(str(Path(d.output_dir) / "merged"))
        log.info("Saved merged model to %s", Path(d.output_dir) / "merged")
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return str(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--sft-adapter", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--merge", action="store_true", help="also save fully merged weights (for vLLM)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.max_steps:
        cfg.dpo.max_steps = a.max_steps
    run(cfg, a.sft_adapter, a.merge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
