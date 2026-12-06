"""Shared model-loading helpers (lazy heavy imports)."""
from __future__ import annotations

from typing import Any, Optional, Tuple


def torch_dtype(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            # T4 has no bf16; fp32 master weights + fp16 autocast is the safe choice there.
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        return torch.float32
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def mixed_precision_flags() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"fp16": False, "bf16": False}
    if torch.cuda.is_bf16_supported():
        return {"fp16": False, "bf16": True}
    return {"fp16": True, "bf16": False}


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(base_model: str, dtype: str = "auto", adapter_path: Optional[str] = None,
               merge: bool = False) -> Tuple[Any, Any]:
    """Load base model (+ optional LoRA adapter). Returns (model, tokenizer)."""
    import torch
    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype(dtype),
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def peft_lora_config(cfg) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def filter_kwargs(config_cls, kwargs: dict) -> dict:
    """Keep only kwargs accepted by a TRL config dataclass (handles API drift across
    trl 0.12-0.19, e.g. SFTConfig.max_seq_length -> max_length)."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(config_cls)}
    return {k: v for k, v in kwargs.items() if k in names}
