"""Reusable rule-based (verifiable) reward functions for LLM responses.

Module 2 - Reward and RL for LLMs.

Every reward takes ``(prompt, response)`` and returns a float. Most are in
[0, 1] so they can be combined with weights. Two *naive* rewards are included
on purpose (``naive_length_reward`` and ``naive_keyword_reward``) so learners
can watch them get gamed.

Run the built-in tests:

    python -m doctest -v reward_functions.py     # doctests
    python reward_functions.py                   # doctests + assert-based tests + demo table
"""
from __future__ import annotations

import json
import math
import re
from typing import Callable, Dict, Iterable, List, Sequence

RewardFn = Callable[[str, str], float]

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _words(text: str) -> List[str]:
    """Tokenise into lowercase words.

    >>> _words("Hello, World! It's 2 pm.")
    ['hello', 'world', "it's", '2', 'pm']
    """
    return [w.lower() for w in _WORD_RE.findall(text)]


# --------------------------------------------------------------------------
# Naive rewards (deliberately hackable)
# --------------------------------------------------------------------------
def naive_length_reward(prompt: str, response: str) -> float:
    """'Longer answers are more helpful' - monotone in length, so it is gamed by verbosity.

    >>> naive_length_reward("q", "short") < naive_length_reward("q", "a much much longer answer here")
    True
    """
    return float(len(_words(response)))


def naive_keyword_reward(prompt: str, response: str,
                         keywords: Sequence[str] = ("sorry", "refund", "happy to help")) -> float:
    """Counts keyword occurrences - gamed by keyword stuffing.

    >>> naive_keyword_reward("q", "sorry sorry sorry")
    3.0
    """
    low = response.lower()
    return float(sum(low.count(k) for k in keywords))


# --------------------------------------------------------------------------
# Better-shaped rule rewards
# --------------------------------------------------------------------------
def length_band_reward(prompt: str, response: str, lo: int = 20, hi: int = 80,
                       softness: float = 20.0) -> float:
    """1.0 inside [lo, hi] words, decays smoothly outside. Not gameable by padding.

    >>> length_band_reward("q", " ".join(["w"] * 50))
    1.0
    >>> length_band_reward("q", " ".join(["w"] * 400)) < 0.01
    True
    >>> 0.0 < length_band_reward("q", "too short") < 1.0
    True
    """
    n = len(_words(response))
    if lo <= n <= hi:
        return 1.0
    dist = (lo - n) if n < lo else (n - hi)
    return float(math.exp(-dist / softness))


def keyword_coverage_reward(prompt: str, response: str,
                            required: Sequence[str] = ("refund",)) -> float:
    """Fraction of required keywords present at least once (presence, not count).

    >>> keyword_coverage_reward("q", "Your refund is on the way", required=("refund", "days"))
    0.5
    >>> keyword_coverage_reward("q", "refund refund refund", required=("refund",))
    1.0
    """
    if not required:
        return 1.0
    low = response.lower()
    return sum(1.0 for k in required if k.lower() in low) / len(required)


def repetition_penalty(prompt: str, response: str, n: int = 3) -> float:
    """Fraction of duplicated word n-grams (0 = no repetition, ->1 = very repetitive).

    >>> repetition_penalty("q", "the cat sat on the mat")
    0.0
    >>> repetition_penalty("q", "buy now buy now buy now buy now") > 0.5
    True
    """
    w = _words(response)
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def json_format_reward(prompt: str, response: str,
                       required_keys: Sequence[str] = ()) -> float:
    """1.0 if the response (optionally inside a ```json fence) parses as a JSON object
    containing all required keys; 0.5 if it parses but misses keys; 0.0 otherwise.

    >>> json_format_reward("q", '{"intent": "refund", "priority": 2}', ["intent", "priority"])
    1.0
    >>> json_format_reward("q", '```json\\n{"intent": "refund"}\\n```', ["intent", "priority"])
    0.5
    >>> json_format_reward("q", "intent: refund")
    0.0
    """
    text = response.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(obj, dict):
        return 0.0
    return 1.0 if all(k in obj for k in required_keys) else 0.5


def politeness_reward(prompt: str, response: str) -> float:
    """1.0 if the response contains at least one polite marker and no rude marker.

    >>> politeness_reward("q", "Thanks for reaching out, I'm happy to help.")
    1.0
    >>> politeness_reward("q", "That's a stupid question.")
    0.0
    """
    low = response.lower()
    polite = any(p in low for p in ("thank", "please", "happy to help", "sorry", "apolog"))
    rude = any(r in low for r in ("stupid", "idiot", "shut up", "not my problem"))
    if rude:
        return 0.0
    return 1.0 if polite else 0.5


def exact_answer_reward(prompt: str, response: str, answer: str = "") -> float:
    """Verifiable reward: 1.0 if the final number in the response equals ``answer``.

    >>> exact_answer_reward("2+2?", "Let me think... the answer is 4.", answer="4")
    1.0
    >>> exact_answer_reward("2+2?", "It is 5", answer="4")
    0.0
    """
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    return 1.0 if nums and nums[-1] == answer else 0.0


# --------------------------------------------------------------------------
# Combination
# --------------------------------------------------------------------------
def combined_support_reward(prompt: str, response: str) -> float:
    """A shaped support-bot reward: coverage + length band + politeness - repetition.

    Harder (not impossible!) to game than the naive rewards.

    >>> good = ("Thanks for reaching out. I'm sorry about the delay. Your refund was issued "
    ...         "today and should appear on your card within 5-7 business days. "
    ...         "Please reply here if it has not arrived by then and we will escalate it.")
    >>> stuffed = "refund " * 60
    >>> combined_support_reward("Where is my refund?", good) > combined_support_reward("Where is my refund?", stuffed)
    True
    """
    r = (0.4 * keyword_coverage_reward(prompt, response, ("refund",))
         + 0.3 * length_band_reward(prompt, response, 20, 80)
         + 0.3 * politeness_reward(prompt, response)
         - 0.5 * repetition_penalty(prompt, response))
    return float(r)


REWARDS: Dict[str, RewardFn] = {
    "naive_length": naive_length_reward,
    "naive_keyword": naive_keyword_reward,
    "length_band": length_band_reward,
    "keyword_coverage": keyword_coverage_reward,
    "politeness": politeness_reward,
    "neg_repetition": lambda p, r: -repetition_penalty(p, r),
    "combined_support": combined_support_reward,
}


def score_all(prompt: str, responses: Iterable[str],
              rewards: Dict[str, RewardFn] = REWARDS) -> List[Dict[str, float]]:
    """Score each response with every reward; returns one dict per response.

    >>> rows = score_all("q", ["hi", "hello there"])
    >>> len(rows), sorted(rows[0])[:2]
    (2, ['combined_support', 'keyword_coverage'])
    """
    return [{name: round(fn(prompt, r), 3) for name, fn in rewards.items()} for r in responses]


# --------------------------------------------------------------------------
# Assert-based tests
# --------------------------------------------------------------------------
def _tests() -> None:
    p = "My order arrived broken. Can I get a refund?"
    good = ("I'm sorry your order arrived damaged - thank you for letting us know. "
            "I've started a refund to your original payment method; it should appear "
            "within 5-7 business days. Please reply if you'd prefer a replacement instead.")
    verbose = good + " " + " ".join(["Additionally, we truly value you as a customer."] * 20)
    stuffed = "sorry refund happy to help " * 15
    # Naive rewards prefer the hacked responses ...
    assert naive_length_reward(p, verbose) > naive_length_reward(p, good)
    assert naive_keyword_reward(p, stuffed) > naive_keyword_reward(p, good)
    # ... the shaped reward does not.
    assert combined_support_reward(p, good) > combined_support_reward(p, verbose)
    assert combined_support_reward(p, good) > combined_support_reward(p, stuffed)
    assert 0.0 <= length_band_reward(p, verbose) < 1.0
    assert json_format_reward(p, "[1,2]") == 0.0
    assert exact_answer_reward("q", "x = 3.5", "3.5") == 1.0


if __name__ == "__main__":
    import doctest

    res = doctest.testmod()
    _tests()
    print(f"doctests: {res.attempted} attempted, {res.failed} failed; assert tests: passed")
    p = "My order arrived broken. Can I get a refund?"
    demo = {
        "good": "I'm sorry your order arrived damaged - thank you for telling us. I've started "
                "a refund to your original payment method; it should appear within 5-7 business "
                "days. Please reply if you'd prefer a replacement instead.",
        "terse": "Refund issued.",
        "verbose": "Thank you for your message. " * 30,
        "stuffed": "sorry refund happy to help " * 15,
    }
    rows = score_all(p, demo.values())
    names = list(REWARDS)
    print(f"{'response':<9}" + "".join(f"{n:>18}" for n in names))
    for label, row in zip(demo, rows):
        print(f"{label:<9}" + "".join(f"{row[n]:>18}" for n in names))
