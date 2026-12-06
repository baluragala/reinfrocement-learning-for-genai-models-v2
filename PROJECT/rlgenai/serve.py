"""FastAPI inference service: base model + SFT/DPO adapters (merged at load time).

Run:  uvicorn rlgenai.serve:app --host 0.0.0.0 --port 8000
      (or `make serve`). Env: RLGENAI_CONFIG, RLGENAI_ADAPTER_PATH, RLGENAI_VARIANT.
For high-throughput serving, export merged weights (train_dpo --merge) and use vLLM:
      vllm serve outputs/dpo/merged --served-model-name acme-support
"""
from __future__ import annotations

import os
import time
from typing import Callable, List, Optional

from pydantic import BaseModel, Field

GenerateFn = Callable[[List[str], int], List[str]]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: Optional[int] = Field(None, ge=1, le=1024)


class ChatResponse(BaseModel):
    reply: str
    variant: str
    latency_ms: float


def build_generator(cfg, variant: str) -> GenerateFn:
    from .generate import generate_batch, load_policy

    dpo_adapter = os.environ.get("RLGENAI_ADAPTER_PATH") or cfg.serve.adapter_path
    model, tok = load_policy(cfg, variant, dpo_adapter=dpo_adapter if variant == "dpo" else None)

    def _gen(messages: List[str], max_new_tokens: int) -> List[str]:
        return generate_batch(model, tok, messages, cfg.model.system_prompt, max_new_tokens, 0.0)

    return _gen


def create_app(cfg=None, generator: Optional[GenerateFn] = None, variant: str = "dpo"):
    """App factory. Pass `generator` to inject a fake model (tests / notebooks)."""
    from fastapi import FastAPI, HTTPException

    from .config import load_config
    from .logging_utils import get_logger

    cfg = cfg or load_config(os.environ.get("RLGENAI_CONFIG", "configs/default.yaml"))
    log = get_logger("rlgenai.serve")
    app = FastAPI(title="AcmeCloud Support Assistant", version="0.1.0")
    state = {"gen": generator}

    def _get_gen() -> GenerateFn:
        if state["gen"] is None:  # lazy load so /health responds during start-up
            state["gen"] = build_generator(cfg, variant)
        return state["gen"]

    @app.get("/health")
    def health():
        return {"status": "ok", "variant": variant, "model_loaded": state["gen"] is not None,
                "base_model": cfg.model.base_model}

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        t0 = time.perf_counter()
        try:
            reply = _get_gen()([req.message], req.max_new_tokens or cfg.serve.max_new_tokens)[0]
        except Exception as exc:  # pragma: no cover - surfaced as 500
            log.exception("generation failed")
            raise HTTPException(status_code=500, detail=f"generation failed: {type(exc).__name__}")
        latency = (time.perf_counter() - t0) * 1000
        # Log sizes only, never raw text (PII hygiene).
        log.info("chat ok in_chars=%d out_chars=%d latency_ms=%.1f", len(req.message), len(reply), latency)
        return ChatResponse(reply=reply, variant=variant, latency_ms=latency)

    return app


def _module_app():
    if os.environ.get("RLGENAI_SKIP_APP"):
        return None
    try:
        return create_app(variant=os.environ.get("RLGENAI_VARIANT", "dpo"))
    except Exception:  # config missing at import time (e.g. tests) -> no module-level app
        return None


app = _module_app()
