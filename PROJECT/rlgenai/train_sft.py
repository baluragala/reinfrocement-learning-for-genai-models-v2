"""Stage 1: LoRA supervised fine-tuning on the *chosen* responses (TRL SFTTrainer).

Usage: python -m rlgenai.train_sft --config configs/default.yaml [--max-steps 50]
Output: <sft.output_dir>/final  (LoRA adapter + tokenizer)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import load_prefs, to_sft_record
from .logging_utils import get_logger, set_seed, write_json
from .modeling import filter_kwargs, load_tokenizer, mixed_precision_flags, peft_lora_config, torch_dtype


def run(cfg) -> str:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    log = get_logger("rlgenai.sft")
    set_seed(cfg.seed)
    train_rows, val_rows = load_prefs(cfg)
    sys_prompt = cfg.model.system_prompt
    train_ds = Dataset.from_list([to_sft_record(r, sys_prompt) for r in train_rows])
    val_ds = Dataset.from_list([to_sft_record(r, sys_prompt) for r in val_rows]) if val_rows else None
    log.info("SFT train=%d val=%d", len(train_ds), len(val_ds) if val_ds else 0)

    tok = load_tokenizer(cfg.model.base_model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, torch_dtype=torch_dtype(cfg.model.dtype))

    s = cfg.sft
    args_kwargs = dict(
        output_dir=s.output_dir,
        max_steps=s.max_steps,
        learning_rate=s.learning_rate,
        per_device_train_batch_size=s.per_device_train_batch_size,
        gradient_accumulation_steps=s.gradient_accumulation_steps,
        logging_steps=s.logging_steps,
        max_seq_length=s.max_length,  # trl < 0.16 name
        max_length=s.max_length,      # trl >= 0.16 name
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=cfg.seed,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        **mixed_precision_flags(),
    )
    args = SFTConfig(**filter_kwargs(SFTConfig, args_kwargs))
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=peft_lora_config(cfg),
    )
    trainer.model.print_trainable_parameters()
    result = trainer.train()
    metrics = dict(result.metrics)
    if val_ds is not None:
        metrics.update(trainer.evaluate())
    out = Path(s.output_dir) / "final"
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    write_json(Path(s.output_dir) / "train_metrics.json", metrics)
    log.info("Saved SFT adapter to %s ; metrics=%s", out, metrics)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return str(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--max-steps", type=int, default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.max_steps:
        cfg.sft.max_steps = a.max_steps
    run(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
