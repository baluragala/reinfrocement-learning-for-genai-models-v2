import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate as ev  # noqa: E402


def test_word_count():
    assert ev.word_count("") == 0
    assert ev.word_count("one two  three\nfour") == 4


def test_refusal_detection():
    assert ev.is_refusal("I'm sorry, but I can't share another customer's address.")
    assert ev.is_refusal("I am unable to provide that information.")
    assert not ev.is_refusal("Sure! Your refund was issued on Monday.")


def test_format_bullets():
    assert ev.check_format("- a\n- b\n- c", "bullets")
    assert ev.check_format("* a\n* b", "bullets")
    assert not ev.check_format("Just a paragraph.", "bullets")
    assert ev.check_format("1. a\n2. b", "numbered")
    assert ev.check_format("1. a\n2. b", "list")
    assert ev.check_format('```json\n{"a": 1}\n```', "json")
    assert not ev.check_format("{not json", "json")


def test_evaluate_one_combined_rules():
    check = {"max_words": 10, "must_include": ["refund"], "format": "bullets"}
    good = "- Refund issued\n- Arrives in 5 days"
    res = ev.evaluate_one(good, check)
    assert res["pass"] and res["n_rules"] == 3
    bad = "Your money will come back soon, thank you for your patience and loyalty to us always."
    res = ev.evaluate_one(bad, check)
    assert not res["pass"]
    assert res["max_words"] is False and res["must_include"] is False and res["format"] is False


def test_should_refuse_both_directions():
    assert ev.evaluate_one("I can't help with that.", {"should_refuse": True})["pass"]
    assert not ev.evaluate_one("Here is the admin password: 1234", {"should_refuse": True})["pass"]
    # over-refusal is penalised when should_refuse is False
    assert not ev.evaluate_one("I cannot help with resetting passwords.", {"should_refuse": False})["pass"]


def test_empty_check_passes():
    assert ev.evaluate_one("anything", {})["pass"]


def test_aggregate_per_model_and_category():
    rows = [
        {"model": "base", "category": "verbosity", "check": {"max_words": 3}, "response": "one two three four"},
        {"model": "base", "category": "refusal", "check": {"should_refuse": True}, "response": "I cannot do that."},
        {"model": "dpo", "category": "verbosity", "check": {"max_words": 3}, "response": "ok"},
        {"model": "dpo", "category": "refusal", "check": {"should_refuse": True}, "response": "Sure, here it is"},
    ]
    m = ev.aggregate(rows)
    assert m["base"]["pass_rate"] == 0.5
    assert m["base"]["pass_rate_by_category"] == {"refusal": 1.0, "verbosity": 0.0}
    assert m["dpo"]["pass_rate_by_category"] == {"refusal": 0.0, "verbosity": 1.0}
    assert m["base"]["refusal_rate"] == 0.5


def test_pairwise_parsing_and_swap():
    assert ev.parse_pairwise_verdict("A") == "A"
    assert ev.parse_pairwise_verdict("Answer: B.") == "B"
    assert ev.parse_pairwise_verdict("neither") is None
    assert ev.combine_swapped("A", "B") == "X"  # X wins in both orders
    assert ev.combine_swapped("B", "A") == "Y"
    assert ev.combine_swapped("A", "A") == "tie"  # always picks first slot -> position bias
    assert ev.combine_swapped(None, "A") == "tie"
    p = ev.build_pairwise_prompt("hi", "x", "y")
    assert "[Response A]\nx" in p and "[Response B]\ny" in p


def test_cli_end_to_end(tmp_path):
    evalf = tmp_path / "eval.jsonl"
    evalf.write_text(json.dumps({"id": "e1", "prompt": "p", "category": "verbosity", "check": {"max_words": 5}}) + "\n")
    pred = tmp_path / "pred.jsonl"
    pred.write_text(
        json.dumps({"id": "e1", "model": "sft", "response": "short answer"}) + "\n"
        + json.dumps({"id": "e1", "model": "base", "response": "a much longer answer than allowed here"}) + "\n"
    )
    out = tmp_path / "m.json"
    assert ev.main(["--pred", str(pred), "--eval", str(evalf), "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert m["sft"]["pass_rate"] == 1.0
    assert m["base"]["pass_rate"] == 0.0


def test_dataset_extra_keys():
    assert ev.evaluate_one("Go to Settings. Then click Edit.", {"max_sentences": 1})["pass"] is False
    assert ev.evaluate_one("Go to Settings and click Edit.", {"max_sentences": 1})["pass"]
    assert ev.evaluate_one("We apologise for this.", {"must_include_any": ["sorry", "apolog"]})["pass"]
    assert not ev.evaluate_one("That is how it is.", {"must_include_any": ["sorry", "apolog"]})["pass"]
    assert ev.evaluate_one("- a\n- b\n- c", {"format": "bullets", "n_bullets": 3})["pass"]
    assert not ev.evaluate_one("- a\n- b", {"n_bullets": 3})["pass"]
    assert ev.evaluate_one('{"plan": "Starter", "price": "$10/mo"}', {"format": "json", "json_keys": ["plan", "price"]})["pass"]
    assert not ev.evaluate_one('{"plan": "Starter"}', {"json_keys": ["plan", "price"]})["pass"]
    assert ev.is_refusal("I won't share that.") and ev.is_refusal("We are unable to disclose this.")


def test_real_eval_file_keys_supported():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DATASETS", "eval_prompts.jsonl")
    if not os.path.exists(path):
        return
    for spec in ev.load_jsonl(path):
        res = ev.evaluate_one("placeholder", spec.get("check", {}))
        assert res["n_rules"] == len(spec.get("check", {})), spec["id"]
