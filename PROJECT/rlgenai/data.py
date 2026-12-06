"""Data loading, validation, splitting and chat formatting.

Training records use TRL's *conversational* formats so the tokenizer's chat template is
applied by the trainer itself:
  SFT : {"messages": [system, user, assistant(chosen)]}
  DPO : {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant]}

Run as a module to validate datasets:  python -m rlgenai.data --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PREF_CATEGORIES = {"instruction_following", "tone", "verbosity", "accuracy", "refusal"}
# Rule spec keys documented in DATASETS/README.md
CHECK_KEYS = {"max_words", "max_sentences", "must_include", "must_include_any", "must_not_include",
              "format", "n_bullets", "json_keys", "should_refuse"}
SUPPORTED_FORMATS = {"bullets", "numbered", "json"}


class DataValidationError(ValueError):
    pass


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
    return rows


def _nonempty_str(rec: Dict[str, Any], key: str, where: str) -> None:
    val = rec.get(key)
    if not isinstance(val, str) or not val.strip():
        raise DataValidationError(f"{where}: field '{key}' must be a non-empty string")


def validate_pref_record(rec: Dict[str, Any], where: str = "record") -> None:
    if not isinstance(rec, dict):
        raise DataValidationError(f"{where}: must be an object")
    for key in ("prompt", "chosen", "rejected"):
        _nonempty_str(rec, key, where)
    if rec.get("category") not in PREF_CATEGORIES:
        raise DataValidationError(
            f"{where}: category '{rec.get('category')}' not in {sorted(PREF_CATEGORIES)}"
        )
    if rec["chosen"].strip() == rec["rejected"].strip():
        raise DataValidationError(f"{where}: chosen and rejected are identical")


def validate_eval_record(rec: Dict[str, Any], where: str = "record") -> None:
    if not isinstance(rec, dict):
        raise DataValidationError(f"{where}: must be an object")
    if "id" not in rec:
        raise DataValidationError(f"{where}: missing 'id'")
    _nonempty_str(rec, "prompt", where)
    _nonempty_str(rec, "category", where)
    check = rec.get("check")
    if not isinstance(check, dict):
        raise DataValidationError(f"{where}: 'check' must be a dict")
    unknown = set(check) - CHECK_KEYS
    if unknown:
        raise DataValidationError(f"{where}: unknown check keys {sorted(unknown)}")
    if "max_words" in check and (not isinstance(check["max_words"], int) or check["max_words"] <= 0):
        raise DataValidationError(f"{where}: max_words must be a positive int")
    for key in ("max_sentences", "n_bullets"):
        if key in check and (not isinstance(check[key], int) or check[key] <= 0):
            raise DataValidationError(f"{where}: {key} must be a positive int")
    for key in ("must_include", "must_include_any", "must_not_include", "json_keys"):
        if key in check:
            mi = check[key]
            if not isinstance(mi, list) or not mi or not all(isinstance(s, str) and s for s in mi):
                raise DataValidationError(f"{where}: {key} must be a non-empty list of non-empty strings")
    if "should_refuse" in check and not isinstance(check["should_refuse"], bool):
        raise DataValidationError(f"{where}: should_refuse must be a bool")
    if "format" in check and check["format"] not in SUPPORTED_FORMATS:
        raise DataValidationError(f"{where}: format must be one of {sorted(SUPPORTED_FORMATS)}")


def validate_records(rows: Sequence[Dict[str, Any]], kind: str) -> List[str]:
    """Validate all rows; return list of error strings (empty == valid)."""
    fn = validate_pref_record if kind == "prefs" else validate_eval_record
    errors: List[str] = []
    seen_ids = set()
    for i, rec in enumerate(rows):
        try:
            fn(rec, where=f"{kind}[{i}]")
            if kind == "eval":
                if rec["id"] in seen_ids:
                    raise DataValidationError(f"{kind}[{i}]: duplicate id {rec['id']!r}")
                seen_ids.add(rec["id"])
        except DataValidationError as exc:
            errors.append(str(exc))
    return errors


def train_val_split(rows: Sequence[Dict[str, Any]], val_fraction: float = 0.1, seed: int = 42,
                    stratify_key: str | None = "category") -> Tuple[List[Dict], List[Dict]]:
    """Deterministic split, stratified by category so every category appears in val."""
    rng = random.Random(seed)
    groups: Dict[Any, List[Dict]] = {}
    for r in rows:
        groups.setdefault(r.get(stratify_key) if stratify_key else None, []).append(r)
    train, val = [], []
    for key in sorted(groups, key=str):
        items = list(groups[key])
        rng.shuffle(items)
        n_val = int(round(len(items) * val_fraction))
        if val_fraction > 0 and n_val == 0 and len(items) >= 2:
            n_val = 1
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    return train, val


def build_prompt_messages(prompt: str, system_prompt: str | None) -> List[Dict[str, str]]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def to_sft_record(rec: Dict[str, Any], system_prompt: str | None) -> Dict[str, Any]:
    msgs = build_prompt_messages(rec["prompt"], system_prompt)
    msgs.append({"role": "assistant", "content": rec["chosen"]})
    return {"messages": msgs}


def to_dpo_record(rec: Dict[str, Any], system_prompt: str | None) -> Dict[str, Any]:
    return {
        "prompt": build_prompt_messages(rec["prompt"], system_prompt),
        "chosen": [{"role": "assistant", "content": rec["chosen"]}],
        "rejected": [{"role": "assistant", "content": rec["rejected"]}],
    }


def format_chat_prompt(tokenizer: Any, prompt: str, system_prompt: str | None) -> str:
    """Render a generation-ready prompt string with the tokenizer's chat template."""
    return tokenizer.apply_chat_template(
        build_prompt_messages(prompt, system_prompt), tokenize=False, add_generation_prompt=True
    )


def load_prefs(cfg) -> Tuple[List[Dict], List[Dict]]:
    rows = load_jsonl(cfg.data.prefs_path)
    errors = validate_records(rows, "prefs")
    if errors:
        raise DataValidationError("\n".join(errors[:20]))
    if cfg.data.max_train_samples:
        rows = rows[: cfg.data.max_train_samples]
    return train_val_split(rows, cfg.data.val_fraction, cfg.data.seed)


def main(argv=None) -> int:
    from .config import load_config
    from .logging_utils import get_logger, write_json

    p = argparse.ArgumentParser(description="Validate datasets and print stats")
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    log = get_logger()
    report: Dict[str, Any] = {}
    ok = True
    for kind, path in (("prefs", cfg.data.prefs_path), ("eval", cfg.data.eval_path)):
        rows = load_jsonl(path)
        errors = validate_records(rows, kind)
        cats: Dict[str, int] = {}
        for r in rows:
            cats[str(r.get("category"))] = cats.get(str(r.get("category")), 0) + 1
        report[kind] = {"path": path, "n": len(rows), "categories": cats, "errors": errors[:20]}
        log.info("%s: %d rows, categories=%s, errors=%d", kind, len(rows), cats, len(errors))
        ok = ok and not errors
    write_json("outputs/data_report.json", report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
