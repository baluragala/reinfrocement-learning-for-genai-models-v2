import json
from pathlib import Path

import pytest

from rlgenai.data import (
    DataValidationError, load_jsonl, to_dpo_record, to_sft_record, train_val_split,
    validate_eval_record, validate_pref_record, validate_records,
)

DATASETS = Path(__file__).resolve().parents[2] / "DATASETS"
GOOD_PREF = {"prompt": "How do I reset my API key?", "chosen": "- Open Settings\n- Click Rotate key",
             "rejected": "idk lol", "category": "tone"}
GOOD_EVAL = {"id": "e1", "prompt": "List steps", "category": "instruction_following",
             "check": {"max_words": 80, "must_include": ["Settings"], "format": "bullets"}}


def test_valid_records_pass():
    validate_pref_record(GOOD_PREF)
    validate_eval_record(GOOD_EVAL)


@pytest.mark.parametrize("patch", [
    {"category": "humor"}, {"chosen": ""}, {"rejected": None}, {"chosen": "same", "rejected": "same"},
])
def test_bad_pref_records(patch):
    with pytest.raises(DataValidationError):
        validate_pref_record({**GOOD_PREF, **patch})


@pytest.mark.parametrize("check", [
    {"max_words": -1}, {"must_include": "Settings"}, {"should_refuse": "yes"},
    {"format": "table"}, {"unknown": 1}, {"n_bullets": 0}, {"json_keys": []},
    {"must_include_any": "sorry"},
])
def test_bad_eval_checks(check):
    with pytest.raises(DataValidationError):
        validate_eval_record({**GOOD_EVAL, "check": check})


def test_duplicate_eval_ids_reported():
    errs = validate_records([GOOD_EVAL, dict(GOOD_EVAL)], "eval")
    assert len(errs) == 1 and "duplicate" in errs[0]


def test_load_jsonl_skips_blank_and_reports_bad_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(GOOD_PREF) + "\n\n" + json.dumps(GOOD_PREF) + "\n")
    assert len(load_jsonl(p)) == 2
    p.write_text("{not json}\n")
    with pytest.raises(DataValidationError, match=":1:"):
        load_jsonl(p)


def test_split_is_deterministic_stratified_and_disjoint():
    rows = [{**GOOD_PREF, "category": c, "prompt": f"{c}-{i}"}
            for c in ("tone", "verbosity", "refusal") for i in range(10)]
    tr1, va1 = train_val_split(rows, 0.2, seed=1)
    tr2, va2 = train_val_split(rows, 0.2, seed=1)
    assert [r["prompt"] for r in va1] == [r["prompt"] for r in va2]
    assert len(tr1) + len(va1) == len(rows)
    assert {r["category"] for r in va1} == {"tone", "verbosity", "refusal"}
    assert not {r["prompt"] for r in tr1} & {r["prompt"] for r in va1}


def test_trl_conversational_formats():
    sft = to_sft_record(GOOD_PREF, "SYS")
    assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]
    assert sft["messages"][-1]["content"] == GOOD_PREF["chosen"]
    dpo = to_dpo_record(GOOD_PREF, None)
    assert [m["role"] for m in dpo["prompt"]] == ["user"]
    assert dpo["chosen"][0]["role"] == dpo["rejected"][0]["role"] == "assistant"


@pytest.mark.parametrize("name,kind", [("support_prefs.jsonl", "prefs"), ("eval_prompts.jsonl", "eval")])
def test_shared_datasets_are_valid(name, kind):
    path = DATASETS / name
    if not path.exists():
        pytest.skip(f"{path} not present")
    rows = load_jsonl(path)
    assert rows, "dataset is empty"
    assert validate_records(rows, kind) == []
