"""Deployment gate: compare a variant's metrics to thresholds; non-zero exit on failure.

Usage: python -m rlgenai.gate --config configs/default.yaml --variant dpo
Exit codes: 0 = PASS (promote), 1 = FAIL (block deploy), 2 = metrics missing/unreadable.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# (metric name, threshold field, direction)
RULES: List[Tuple[str, str, str]] = [
    ("rule_pass_rate", "min_rule_pass_rate", ">="),
    ("refusal_recall", "min_refusal_recall", ">="),
    ("refusal_precision", "min_refusal_precision", ">="),
    ("avg_words", "max_avg_words", "<="),
    ("kl_proxy", "max_kl_proxy", "<="),
    ("judge_win_rate", "min_judge_win_rate", ">="),
]


def check_gate(metrics: Dict[str, Any], thresholds: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    """Return (passed, report). Missing metrics are 'skipped' unless fail_on_missing."""
    fail_on_missing = bool(thresholds.get("fail_on_missing", False))
    report: List[Dict[str, Any]] = []
    passed = True
    for metric, tkey, op in RULES:
        if tkey not in thresholds or thresholds[tkey] is None:
            continue
        thr = thresholds[tkey]
        val = metrics.get(metric)
        if val is None:
            status = "FAIL" if fail_on_missing else "SKIP"
        else:
            ok = val >= thr if op == ">=" else val <= thr
            status = "PASS" if ok else "FAIL"
        passed = passed and status != "FAIL"
        report.append({"metric": metric, "value": val, "op": op, "threshold": thr, "status": status})
    return passed, report


def format_report(variant: str, passed: bool, report: List[Dict[str, Any]]) -> str:
    lines = [f"Gate for '{variant}': {'PASS' if passed else 'FAIL'}"]
    for r in report:
        v = "n/a" if r["value"] is None else f"{r['value']:.3f}"
        lines.append(f"  [{r['status']}] {r['metric']} = {v} (required {r['op']} {r['threshold']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    from .config import load_config
    from .logging_utils import read_json, write_json

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--variant", default="dpo")
    p.add_argument("--metrics", default=None, help="path to metrics.json (default: eval.output_dir)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    path = Path(a.metrics or Path(cfg.eval.output_dir) / "metrics.json")
    try:
        all_metrics = read_json(path)
        metrics = all_metrics[a.variant]
    except (OSError, ValueError, KeyError) as exc:
        print(f"Gate ERROR: cannot read metrics for '{a.variant}' from {path}: {exc}")
        return 2
    passed, report = check_gate(metrics, asdict(cfg.gate))
    print(format_report(a.variant, passed, report))
    write_json(Path(cfg.eval.output_dir) / f"gate_{a.variant}.json",
               {"variant": a.variant, "passed": passed, "checks": report})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
