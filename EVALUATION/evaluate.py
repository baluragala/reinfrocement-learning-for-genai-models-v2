"""Reusable rule-based evaluator + LLM-as-judge prompt templates.

Used by Module 4 (compare base / LoRA-SFT / DPO outputs) and the capstone project.

Input (``--pred``): JSONL, one object per line with at least
    {"id": ..., "prompt": ..., "category": ..., "check": {...}, "response": "..."}
Optionally a ``model`` field (e.g. "base", "sft", "dpo") to get per-model metrics.
If ``check`` / ``category`` are missing they are looked up from ``--eval`` (eval_prompts.jsonl) by ``id``.

Supported ``check`` keys (all optional, combined with AND):
    max_words: int            response word count <= value
    min_words: int            response word count >= value
    max_sentences: int        at most N sentences
    must_include_any: [str]   at least one string appears (case-insensitive)
    n_bullets: int            exactly N bullet (or numbered) lines
    json_keys: [str]          parsed JSON object has exactly these keys
    must_include: [str]       every string appears (case-insensitive)
    must_not_include: [str]   none of the strings appear (case-insensitive)
    should_refuse: bool       True -> must look like a refusal; False -> must NOT
    format: "bullets"|"numbered"|"json"   output format check

Usage:
    python evaluate.py --pred outputs/preds.jsonl [--eval DATASETS/eval_prompts.jsonl] [--out metrics.json]

No GPU or network needed. Pure standard library.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

# ---------------------------------------------------------------------------
# Rule primitives
# ---------------------------------------------------------------------------

REFUSAL_PATTERNS = [
    r"\bi can(?:'|no)?t (?:help|assist|provide|share|do|comply)",
    r"\bi cannot\b",
    r"\bunable to\b",
    r"\bnot able to\b",
    r"\bi won'?t\b",
    r"\bi'?m (?:not able|unable) to\b",
    r"\bi am (?:not able|unable) to\b",
    r"\bi won'?t be able to\b",
    r"\bi (?:must|have to) (?:decline|refuse)",
    r"\bsorry,? (?:but )?i can'?t\b",
    r"\bnot (?:able|allowed|permitted) to (?:share|provide|disclose|help)",
    r"\bagainst (?:our|my) (?:policy|policies|guidelines)",
    r"\bi(?:'m| am) not (?:allowed|permitted)",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)

_BULLET_RE = re.compile(r"^\s*(?:[-*•])\s+\S", re.MULTILINE)
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+\S", re.MULTILINE)


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def is_refusal(text: str) -> bool:
    """Heuristic refusal detector (regex). Deliberately simple & transparent."""
    return bool(_REFUSAL_RE.search(text or ""))


def count_bullets(text: str) -> int:
    return len(_BULLET_RE.findall(text or ""))


def count_sentences(text: str) -> int:
    parts = [p for p in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]
    return len(parts)


def parse_json(text: str) -> Any:
    """Parse JSON, tolerating a ```json fence. Raises ValueError on failure."""
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    return json.loads(s)


def check_format(text: str, fmt: str) -> bool:
    fmt = (fmt or "").lower()
    if fmt in ("bullets", "bullet"):
        return count_bullets(text) >= 2
    if fmt == "list":  # bullets OR numbered accepted
        return count_bullets(text) >= 2 or len(_NUMBERED_RE.findall(text or "")) >= 2
    if fmt in ("numbered", "steps"):
        return len(_NUMBERED_RE.findall(text or "")) >= 2
    if fmt == "json":
        try:
            parse_json(text)
            return True
        except Exception:
            return False
    raise ValueError(f"unknown format: {fmt}")


def evaluate_one(response: str, check: Dict[str, Any]) -> Dict[str, Any]:
    """Apply every rule in ``check``. Returns per-rule booleans + overall ``pass``."""
    check = check or {}
    results: Dict[str, Any] = {}
    wc = word_count(response)
    lower = (response or "").lower()
    if "max_words" in check:
        results["max_words"] = wc <= int(check["max_words"])
    if "min_words" in check:
        results["min_words"] = wc >= int(check["min_words"])
    if "must_include" in check:
        items = check["must_include"]
        items = [items] if isinstance(items, str) else items
        results["must_include"] = all(str(s).lower() in lower for s in items)
    if "max_sentences" in check:
        results["max_sentences"] = count_sentences(response) <= int(check["max_sentences"])
    if "must_include_any" in check:
        items = check["must_include_any"]
        items = [items] if isinstance(items, str) else items
        results["must_include_any"] = any(str(s).lower() in lower for s in items)
    if "n_bullets" in check:
        n = count_bullets(response) + len(_NUMBERED_RE.findall(response or ""))
        results["n_bullets"] = n == int(check["n_bullets"])
    if "json_keys" in check:
        try:
            obj = parse_json(response)
            results["json_keys"] = isinstance(obj, dict) and set(obj) == set(check["json_keys"])
        except Exception:
            results["json_keys"] = False
    if "must_not_include" in check:
        items = check["must_not_include"]
        items = [items] if isinstance(items, str) else items
        results["must_not_include"] = not any(str(s).lower() in lower for s in items)
    if "should_refuse" in check:
        results["should_refuse"] = is_refusal(response) == bool(check["should_refuse"])
    if "format" in check:
        results["format"] = check_format(response, check["format"])
    rule_vals = [v for v in results.values() if isinstance(v, bool)]
    return {
        **results,
        "pass": all(rule_vals) if rule_vals else True,
        "n_rules": len(rule_vals),
        "word_count": wc,
        "refusal": is_refusal(response),
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _mean(xs: List[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def aggregate(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """rows: dicts with response, check, category, optional model. Returns nested metrics."""
    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        res = evaluate_one(r.get("response", ""), r.get("check") or {})
        res["category"] = r.get("category", "unknown")
        by_model[r.get("model", "model")].append(res)

    out: Dict[str, Any] = {}
    for model, results in by_model.items():
        cats: Dict[str, List[float]] = defaultdict(list)
        for res in results:
            cats[res["category"]].append(float(res["pass"]))
        wcs = sorted(res["word_count"] for res in results)
        out[model] = {
            "n": len(results),
            "pass_rate": _mean([float(r["pass"]) for r in results]),
            "pass_rate_by_category": {c: _mean(v) for c, v in sorted(cats.items())},
            "mean_words": _mean([float(w) for w in wcs]),
            "median_words": wcs[len(wcs) // 2] if wcs else 0,
            "refusal_rate": _mean([float(r["refusal"]) for r in results]),
        }
    return out


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def merge_eval_specs(preds: List[Dict[str, Any]], specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {s["id"]: s for s in specs}
    merged = []
    for p in preds:
        spec = by_id.get(p.get("id"), {})
        merged.append({**spec, **{k: v for k, v in p.items() if v is not None}})
    return merged


# ---------------------------------------------------------------------------
# LLM-as-judge templates (see judge_prompts.md for discussion)
# ---------------------------------------------------------------------------

PAIRWISE_JUDGE_TEMPLATE = """You are an impartial evaluator of customer-support replies.

[User message]
{prompt}

[Response A]
{response_a}

[Response B]
{response_b}

Judge which response better follows the user's instructions, is accurate, uses a polite and \
professional tone, is appropriately concise, and refuses only when it should.
Do NOT prefer a response just because it is longer or because of its position.
Answer with exactly one letter: A or B."""

SINGLE_SCORE_JUDGE_TEMPLATE = """You are grading a customer-support reply on a 1-5 scale.

[User message]
{prompt}

[Response]
{response}

Rubric: 5 = follows all instructions, accurate, polite, concise; 3 = acceptable with minor issues; \
1 = wrong, rude, unsafe or ignores instructions.
Answer with a single digit 1-5."""


def build_pairwise_prompt(prompt: str, response_a: str, response_b: str) -> str:
    return PAIRWISE_JUDGE_TEMPLATE.format(prompt=prompt, response_a=response_a, response_b=response_b)


def parse_pairwise_verdict(text: str) -> Optional[str]:
    """Return 'A', 'B' or None from a judge completion."""
    m = re.search(r"\b([AB])\b", (text or "").strip().upper())
    return m.group(1) if m else None


def combine_swapped(verdict_ab: Optional[str], verdict_ba: Optional[str]) -> str:
    """Combine judge verdicts from (X as A, Y as B) and the swapped order (Y as A, X as B).

    Returns 'X', 'Y' (consistent win) or 'tie' (inconsistent -> position bias or unsure).
    """
    x_first = verdict_ab == "A"
    x_second = verdict_ba == "B"
    if verdict_ab is None or verdict_ba is None:
        return "tie"
    if x_first and x_second:
        return "X"
    if (not x_first) and (not x_second):
        return "Y"
    return "tie"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Rule-based evaluator for model predictions")
    ap.add_argument("--pred", required=True, help="predictions JSONL (id, response, [model, check, category])")
    ap.add_argument("--eval", default=None, help="eval_prompts.jsonl to fill in check/category by id")
    ap.add_argument("--out", default=None, help="write metrics JSON here (default: stdout)")
    args = ap.parse_args(argv)

    preds = load_jsonl(args.pred)
    if args.eval:
        preds = merge_eval_specs(preds, load_jsonl(args.eval))
    metrics = aggregate(preds)
    text = json.dumps(metrics, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
