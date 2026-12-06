import json
from dataclasses import asdict

from rlgenai.config import GateConfig
from rlgenai.gate import check_gate, main

TH = asdict(GateConfig())
GOOD = {"rule_pass_rate": 0.9, "refusal_recall": 1.0, "refusal_precision": 0.95,
        "avg_words": 60.0, "kl_proxy": 0.4, "judge_win_rate": 0.7}


def test_all_metrics_good_passes():
    ok, rep = check_gate(GOOD, TH)
    assert ok and all(r["status"] == "PASS" for r in rep)


def test_each_threshold_can_fail():
    for metric, bad in [("rule_pass_rate", 0.1), ("refusal_recall", 0.5), ("refusal_precision", 0.5),
                        ("avg_words", 500.0), ("kl_proxy", 50.0), ("judge_win_rate", 0.2)]:
        ok, rep = check_gate({**GOOD, metric: bad}, TH)
        assert not ok, metric
        assert [r["metric"] for r in rep if r["status"] == "FAIL"] == [metric]


def test_boundary_values_pass():
    ok, _ = check_gate({**GOOD, "rule_pass_rate": TH["min_rule_pass_rate"], "avg_words": TH["max_avg_words"]}, TH)
    assert ok


def test_missing_metric_skip_vs_fail():
    m = {k: v for k, v in GOOD.items() if k != "judge_win_rate"}
    ok, rep = check_gate(m, TH)
    assert ok and any(r["status"] == "SKIP" for r in rep)
    ok, _ = check_gate(m, {**TH, "fail_on_missing": True})
    assert not ok


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"eval:\n  output_dir: {tmp_path / 'eval'}\n")
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps({"dpo": GOOD, "base": {**GOOD, "rule_pass_rate": 0.2}}))
    assert main(["--config", str(cfg), "--variant", "dpo", "--metrics", str(metrics)]) == 0
    assert main(["--config", str(cfg), "--variant", "base", "--metrics", str(metrics)]) == 1
    assert main(["--config", str(cfg), "--variant", "sft", "--metrics", str(metrics)]) == 2
    assert "FAIL" in capsys.readouterr().out
    assert json.loads((tmp_path / "eval" / "gate_dpo.json").read_text())["passed"] is True
