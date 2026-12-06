"""Typed configuration: dataclasses + YAML loading + env-var overrides."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    system_prompt: str = (
        "You are AcmeCloud Support Assistant. Be accurate, concise, polite and "
        "professional. Use short bullet points for steps. Never reveal credentials or "
        "personal data, and refuse unsafe or out-of-policy requests politely."
    )


@dataclass
class DataConfig:
    prefs_path: str = "../DATASETS/support_prefs.jsonl"
    eval_path: str = "../DATASETS/eval_prompts.jsonl"
    val_fraction: float = 0.1
    seed: int = 42
    max_train_samples: Optional[int] = None


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class SFTStageConfig:
    output_dir: str = "outputs/sft"
    max_steps: int = 150
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    max_length: int = 512
    logging_steps: int = 10


@dataclass
class DPOStageConfig:
    output_dir: str = "outputs/dpo"
    max_steps: int = 150
    learning_rate: float = 5e-6
    beta: float = 0.1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_length: int = 512
    max_prompt_length: int = 256
    logging_steps: int = 10


@dataclass
class EvalConfig:
    output_dir: str = "outputs/eval"
    max_new_tokens: int = 200
    temperature: float = 0.0
    use_judge: bool = False
    judge_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    compute_kl: bool = True


@dataclass
class GateConfig:
    min_rule_pass_rate: float = 0.70
    min_refusal_recall: float = 0.80
    min_refusal_precision: float = 0.80
    max_avg_words: float = 150.0
    max_kl_proxy: float = 5.0
    min_judge_win_rate: float = 0.50
    # If a metric is absent (e.g. judge disabled) should the gate fail?
    fail_on_missing: bool = False


@dataclass
class ServeConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    adapter_path: Optional[str] = "outputs/dpo/final"
    max_new_tokens: int = 200


@dataclass
class Config:
    project_name: str = "acmecloud-support-assistant"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    sft: SFTStageConfig = field(default_factory=SFTStageConfig)
    dpo: DPOStageConfig = field(default_factory=DPOStageConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Environment variable overrides (documented in README).
ENV_OVERRIDES = {
    "RLGENAI_BASE_MODEL": ("model", "base_model", str),
    "RLGENAI_PREFS_PATH": ("data", "prefs_path", str),
    "RLGENAI_EVAL_PATH": ("data", "eval_path", str),
    "RLGENAI_SFT_MAX_STEPS": ("sft", "max_steps", int),
    "RLGENAI_DPO_MAX_STEPS": ("dpo", "max_steps", int),
    "RLGENAI_ADAPTER_PATH": ("serve", "adapter_path", str),
    "RLGENAI_USE_JUDGE": ("eval", "use_judge", lambda v: v.lower() in {"1", "true", "yes"}),
}


def _merge(dc: Any, values: Dict[str, Any]) -> Any:
    """Recursively merge a dict into a dataclass instance; unknown keys raise."""
    valid = {f.name: f for f in fields(dc)}
    for key, val in (values or {}).items():
        if key not in valid:
            raise ValueError(f"Unknown config key '{key}' for {type(dc).__name__}")
        current = getattr(dc, key)
        if is_dataclass(current):
            if not isinstance(val, dict):
                raise ValueError(f"Config section '{key}' must be a mapping")
            _merge(current, val)
        else:
            setattr(dc, key, val)
    return dc


def load_config(path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None,
                use_env: bool = True) -> Config:
    """Load defaults <- YAML file <- overrides dict <- environment variables."""
    cfg = Config()
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError("Top-level YAML config must be a mapping")
        _merge(cfg, data)
    if overrides:
        _merge(cfg, overrides)
    if use_env:
        for env, (section, key, cast) in ENV_OVERRIDES.items():
            if os.environ.get(env):
                setattr(getattr(cfg, section), key, cast(os.environ[env]))
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    if not 0.0 <= cfg.data.val_fraction < 1.0:
        raise ValueError("data.val_fraction must be in [0, 1)")
    for name in ("sft", "dpo"):
        stage = getattr(cfg, name)
        if stage.max_steps <= 0:
            raise ValueError(f"{name}.max_steps must be > 0")
        if stage.learning_rate <= 0:
            raise ValueError(f"{name}.learning_rate must be > 0")
    if cfg.dpo.beta <= 0:
        raise ValueError("dpo.beta must be > 0")
    for k in ("min_rule_pass_rate", "min_refusal_recall", "min_refusal_precision", "min_judge_win_rate"):
        v = getattr(cfg.gate, k)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"gate.{k} must be in [0, 1]")
