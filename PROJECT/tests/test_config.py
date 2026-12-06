from pathlib import Path

import pytest

from rlgenai.config import Config, load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_defaults_load_without_file():
    cfg = load_config(None, use_env=False)
    assert isinstance(cfg, Config)
    assert cfg.model.base_model == "Qwen/Qwen2.5-0.5B-Instruct"


def test_default_yaml_loads_and_matches_course_conventions():
    cfg = load_config(DEFAULT, use_env=False)
    assert cfg.model.base_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.data.prefs_path.endswith("support_prefs.jsonl")
    assert cfg.sft.max_steps <= 200 and cfg.dpo.max_steps <= 200  # T4-friendly
    assert 0 < cfg.dpo.beta < 1
    assert "q_proj" in cfg.lora.target_modules


def test_overrides_and_nested_merge(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("sft:\n  max_steps: 7\ngate:\n  min_rule_pass_rate: 0.9\n")
    cfg = load_config(p, overrides={"dpo": {"beta": 0.2}}, use_env=False)
    assert cfg.sft.max_steps == 7
    assert cfg.sft.learning_rate == pytest.approx(2e-4)  # untouched default kept
    assert cfg.gate.min_rule_pass_rate == 0.9
    assert cfg.dpo.beta == 0.2


def test_env_override(monkeypatch):
    monkeypatch.setenv("RLGENAI_DPO_MAX_STEPS", "11")
    monkeypatch.setenv("RLGENAI_USE_JUDGE", "true")
    cfg = load_config(DEFAULT)
    assert cfg.dpo.max_steps == 11
    assert cfg.eval.use_judge is True


@pytest.mark.parametrize("yaml_text", [
    "unknown_section: 1\n",
    "sft:\n  not_a_key: 1\n",
    "dpo:\n  beta: 0\n",
    "gate:\n  min_rule_pass_rate: 1.5\n",
    "data:\n  val_fraction: 1.0\n",
])
def test_invalid_configs_raise(tmp_path, yaml_text):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml_text)
    with pytest.raises(ValueError):
        load_config(p, use_env=False)
