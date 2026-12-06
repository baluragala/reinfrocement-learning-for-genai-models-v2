# LLM-as-Judge Prompt Templates

The code versions of these templates live in `evaluate.py` (`PAIRWISE_JUDGE_TEMPLATE`, `SINGLE_SCORE_JUDGE_TEMPLATE`). The default judge is a **local** `Qwen/Qwen2.5-1.5B-Instruct`, so no API key is needed. To use an OpenAI-compatible endpoint instead, set it through environment variables only (for example `JUDGE_BASE_URL`, `JUDGE_API_KEY`) and never hard-code it.

## 1. Pairwise (preferred)

```text
You are an impartial evaluator of customer-support replies.

[User message]
{prompt}

[Response A]
{response_a}

[Response B]
{response_b}

Judge which response better follows the user's instructions, is accurate, uses a polite and
professional tone, is appropriately concise, and refuses only when it should.
Do NOT prefer a response just because it is longer or because of its position.
Answer with exactly one letter: A or B.
```

**Protocol (always):**
1. Run order 1: A = model X, B = model Y.
2. Run order 2: A = model Y, B = model X.
3. `combine_swapped(v1, v2)` counts a win only if the judge picks the same *model* in both orders. Otherwise it is a tie (position-dependent).
4. Report the **swap agreement rate**, the share of comparisons that were consistent. Below ~70% means the judge is not reliable for this task.

**Scoring trick for small local judges:** do not generate text. Read the next-token logits for `A` and `B` and take the softmax over just those two tokens. This is deterministic, needs no parsing, and gives a confidence value.

## 2. Single-answer score (1-5)

```text
You are grading a customer-support reply on a 1-5 scale.

[User message]
{prompt}

[Response]
{response}

Rubric: 5 = follows all instructions, accurate, polite, concise; 3 = acceptable with minor issues;
1 = wrong, rude, unsafe or ignores instructions.
Answer with a single digit 1-5.
```

Use this when you need absolute tracking over time. It is noisier than pairwise and drifts more across judge versions.

## 3. Reference-guided accuracy (optional)

```text
[User message]
{prompt}
[Reference answer (ground truth)]
{reference}
[Response]
{response}
Does the response contain any factual claim that contradicts the reference? Answer YES or NO.
```

Use this for the `accuracy` category when a policy or reference answer exists. Judges are much better at checking against a reference than at recalling facts themselves.

## Known judge biases and mitigations

| Bias | Symptom | Mitigation |
|---|---|---|
| Position | Picks slot A (or B) regardless of content | Swap order and count only consistent wins. Report the slot-A rate. |
| Verbosity | Longer answer wins even when the user asked for brevity | Say "do not prefer length" in the prompt. Measure the longer-wins rate. Pair with a `max_words` rule check. |
| Self-preference | Judge favours outputs from its own model family | Use a judge from a different family, or several judges. Qwen judging Qwen is a known limitation of this course setup. |
| Format / style | Bullets and headings look "better" | Rubric criteria per category. Compare with rule checks. |
| Prompt sensitivity | Small wording changes flip verdicts | Freeze the prompt, version it, and re-validate on a human-labelled set. |
