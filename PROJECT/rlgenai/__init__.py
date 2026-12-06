"""rlgenai: AcmeCloud Support Assistant alignment pipeline (LoRA-SFT -> DPO -> eval gate -> serve).

Heavy dependencies (torch, transformers, trl, peft) are imported lazily inside the
training / generation modules so that config, data, evaluate and gate stay CPU-only
and importable in tests without a model download.
"""

__version__ = "0.1.0"

from .config import Config, load_config  # noqa: F401
