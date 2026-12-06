# Module 4: Comparing Base, LoRA and RL-Tuned Model Outputs (30 min)

Notebook: `NOTEBOOKS/04_compare_base_lora_rl.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/04_compare_base_lora_rl.ipynb)
Lab: [`labs/lab04.md`](labs/lab04.md) · Evaluator: [`../EVALUATION/`](../EVALUATION/README.md)

| Time | Segment |
|---|---|
| 0-5 | WHY: "it trained, so it is better?" and the comparison setup |
| 5-12 | Predict-before-reveal activity on 4 prompts |
| 12-20 | What LoRA changes vs what RL changes; DPO reward trend; side effects |
| 20-28 | Evaluation: rules, LLM-as-judge with swap, human rubric, judge bias |
| 28-30 | Cost table and takeaways |

---

## 1. WHY: you cannot improve what you have not compared

After Modules 2-3 we can fine-tune with LoRA and optimise preferences with DPO/PPO. Teams then ship whatever "looks better in a few chats". That is how regressions reach production: an RL-tuned support bot that became chattier, agreed with customers who were wrong, or started refusing password-reset questions.

The questions this module answers:
1. **Did RL help over plain LoRA-SFT, and on which behaviours?**
2. **What did it break?** (verbosity, sycophancy, over-refusal)
3. **Can we trust our evaluator?** (judge biases)

## 2. WHAT: the controlled comparison

Three models with the same base, same tokenizer, same prompts, and same decoding:

| Model | Training data | Trainer | Learns from |
|---|---|---|---|
| **Base** `Qwen/Qwen2.5-0.5B-Instruct` | none | n/a | n/a |
| **LoRA-SFT** | `chosen` responses only | TRL `SFTTrainer` + LoRA (r=16) | Imitation: "say it like this" |
| **RL-tuned (DPO + LoRA)** | `(prompt, chosen, rejected)` pairs | TRL `DPOTrainer` + LoRA, starting from merged SFT | Contrast: "this over that" |

```mermaid
flowchart LR
    D[(support_prefs.jsonl<br/>prompt, chosen, rejected, category)] --> S[SFT data<br/>prompt -> chosen]
    D --> P[Preference pairs]
    B[Qwen2.5-0.5B-Instruct<br/>base] --> M1[Model A: Base]
    B --> T1[SFTTrainer + LoRA<br/>~100 steps]
    S --> T1 --> M2[Model B: LoRA-SFT]
    M2 -- merge adapter --> R[SFT-merged weights<br/>= DPO reference]
    R --> T2[DPOTrainer + new LoRA<br/>beta=0.1, ~100 steps]
    P --> T2 --> M3[Model C: DPO]
    E[(eval_prompts.jsonl<br/>held out)] --> G{Greedy generation<br/>identical settings}
    M1 --> G
    M2 --> G
    M3 --> G
    G --> EV[Evaluation pipeline]
```

### Why DPO starts from the merged SFT adapter
- **Standard pipeline** (InstructGPT, Zephyr, Tulu): SFT first, then preference optimisation. DPO's loss compares log-probabilities relative to a reference. If the reference already puts reasonable probability on in-domain `chosen` answers, the gradients are informative instead of fighting distribution shift.
- **Memory trick:** with `peft_config` and `ref_model=None`, TRL computes reference log-probs by *disabling the adapter*. Because the SFT adapter is already merged into the weights, "adapter off" means the SFT model. You get the correct reference for free, with one model copy on a T4.
- **Alternative (DPO from base):** cheaper, and it isolates the preference effect. But the base is the reference, and format learning is slower with few pairs. This is Experiment 2 in the notebook.

## 3. HOW: run the comparison fairly

| Fairness rule | Why |
|---|---|
| Same base checkpoint and tokenizer, same chat template | Otherwise you are comparing templates, not training |
| Greedy decoding, same `max_new_tokens`, same `repetition_penalty`, same dtype (fp16) | Sampling noise can swamp a 100-step fine-tune |
| Eval prompts removed from the training set | Otherwise you measure memorisation |
| Evaluate every category separately | Averages hide trade-offs (verbosity up, refusals down) |
| Free GPU memory between models | Keeps the T4 run from hitting out-of-memory errors; the notebook loads one model at a time |

## 4. INTERNALS: what each method actually changes

### LoRA-SFT: maximise likelihood of `chosen`
Loss: `-log pi(chosen | prompt)`. A low-rank update `W + BA` on the attention projections moves the model towards the **surface distribution** of the `chosen` answers: their greeting style, length, bullet use, and domain vocabulary ("order number", "refund window"). It never sees *what not to do*, so if the base model's bad habit (rambling, over-refusal) also appears partly in the SFT data, nothing pushes against it.

### DPO: maximise the margin between chosen and rejected
`L = -log sigma( beta * [ (log pi(y_w|x) - log pi_ref(y_w|x)) - (log pi(y_l|x) - log pi_ref(y_l|x)) ] )`

- The **implicit reward** is `r(x,y) = beta * log(pi(y|x)/pi_ref(y|x))`.
- `rewards/margins` = `r(chosen) - r(rejected)`, and `rewards/accuracies` = fraction of pairs with a positive margin. These are the "reward trend" plots in the notebook.
- DPO moves probability **away from the specific failure in the rejected answer**: verbosity, rude tone, over-refusal, unsafe compliance. That is a *behavioural* change that imitation cannot express.
- `beta` controls how far the model may drift from the reference. Small `beta` allows aggressive change and more side effects.

### Reading the reward trend (Illustrative expected pattern, not from an executed run)

| Step | loss | rewards/margins | rewards/accuracies | rewards/chosen | rewards/rejected |
|---|---|---|---|---|---|
| 5 | ~0.69 | ~0.0 | ~0.5 | ~0.0 | ~0.0 |
| 50 | falls | rises | 0.8-1.0 | small +/- | negative |
| 100 | low | keeps rising | ~1.0 | may turn negative | strongly negative |

When `rewards/chosen` turns negative, the model is lowering the probability of *both* answers, just the rejected one faster. Generations can become odd even while accuracy reaches 1.0. **Training accuracy is not evaluation.**

### LoRA vs RL: what changes

| Dimension | LoRA-SFT changes | DPO/RL changes |
|---|---|---|
| Style and format (greeting, bullets, sign-off) | **Strongly** | Slightly (already learned in SFT) |
| Domain phrasing and vocabulary | **Strongly** | Little |
| Length / verbosity | Copies average length of the data | **Shifts** toward the preferred side of length trade-offs (either direction) |
| Refusal decisions | Copies refusals that are in the data | **Sharpens** the refuse/comply boundary when pairs contrast them |
| Tone under pressure (angry user) | Partly | **Strongly**, if rejected answers are defensive or rude |
| Factual knowledge | Barely (risk of hallucinating new "facts") | No new knowledge; may make errors sound more confident |

### Where RL improves over LoRA, and where it does not

| RL helps | RL does not help (or hurts) |
|---|---|
| Behaviours defined by **contrast**: concise vs rambling, polite refusal vs unsafe compliance | **Missing knowledge**: no preference data teaches a policy the model never saw |
| Cases where SFT data has mixed quality and pairs show which one is better | Format alone; SFT already solves it, and RL adds cost |
| Reducing a specific failure that shows up in `rejected` | Very few or noisy pairs; DPO overfits quickly (accuracy 1.0, worse generations) |
| Aligning to subjective preferences such as tone | When the preference signal is itself biased (raters love long answers, so you get verbosity) |

### Side effects to measure
- **Verbosity drift:** RLHF and DPO on human or AI preferences often lengthen answers, because raters and judges reward thoroughness.
- **Over-agreeableness (sycophancy):** preference data rewards answers people *like*, and agreeing is liked. Probe with false-premise prompts.
- **Over-refusal:** if many pairs prefer refusals, the model refuses benign look-alikes ("how do I *kill* a stuck process?").
- **Mode collapse / blandness:** less diverse, templated answers.

## 5. Evaluation pipeline

```mermaid
flowchart TB
    O[Outputs: base / sft / dpo<br/>for each eval prompt] --> R[Rule-based checks<br/>max_words, must_include,<br/>should_refuse, format]
    O --> J[LLM-as-judge pairwise<br/>Qwen2.5-1.5B-Instruct]
    J --> J1[Order 1: A=X, B=Y]
    J --> J2[Order 2: A=Y, B=X]
    J1 --> C{Same model wins<br/>both orders?}
    J2 --> C
    C -- yes --> W[Win]
    C -- no --> T[Tie = position bias]
    O --> V[Verbosity and refusal stats]
    R --> A[Per-category scorecard]
    W --> A
    T --> A
    V --> A
    A --> H[Human review<br/>blind rubric on a sample]
    H --> D{Decision:<br/>ship / iterate}
```

| Evaluator | Strength | Weakness | Use it for |
|---|---|---|---|
| Rule-based | Cheap, deterministic, CI-friendly | Narrow, gameable (keyword stuffing) | Hard constraints, regressions |
| LLM-as-judge | Broad, scalable, captures tone | Position, verbosity and self-preference bias | Ranking variants at scale |
| Human rubric | Ground truth for preferences | Slow, costly, inter-rater variance | Final sign-off, validating the judge |

### Judge biases (show them, do not just mention them)
- **Position bias:** the notebook asks every question twice with the slots swapped. Small judges often agree with themselves only 50-75% of the time. Report the **swap agreement** and the **slot-A rate**.
- **Verbosity bias:** among decided comparisons, measure how often the longer answer wins.
- **Self-preference:** a judge tends to favour text from its own model family. Qwen judging Qwen is a known limitation here; use a judge from another family for real decisions.

## 6. CODE: the core of the notebook

```python
# DPO from SFT-merged weights; reference = same net with the new adapter disabled
policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
policy = PeftModel.from_pretrained(policy, "sft_lora/adapter").merge_and_unload()
trainer = DPOTrainer(model=policy, ref_model=None, args=DPOConfig(beta=0.1, max_steps=100, ...),
                     train_dataset=dpo_ds, processing_class=tok, peft_config=LoraConfig(r=16, ...))

# Position-swapped pairwise judging
p1 = judge_pA(prompt, out_x, out_y)   # x in slot A
p2 = judge_pA(prompt, out_y, out_x)   # x in slot B
winner = "x" if (p1 > .5 and p2 < .5) else "y" if (p1 < .5 and p2 > .5) else "tie"
```
The reusable rule evaluator: `python EVALUATION/evaluate.py --pred outputs/preds.jsonl --eval DATASETS/eval_prompts.jsonl`.

## 7. OUTPUT: what to look for (Illustrative, not from an executed run)

| Category | Base | LoRA-SFT | DPO | Typical reading |
|---|---|---|---|---|
| instruction_following | low-mid | mid-high | mid-high | SFT gives most of the gain |
| tone | mid | high | high | Style is learned by imitation |
| verbosity | low | mid | mid-high | DPO helps if pairs contrast length |
| accuracy | mid | mid | mid | Nobody learns facts in 100 steps |
| refusal | mid | mid | mid-high (watch for over-refusal) | DPO sharpens the boundary |

Your numbers *will* differ. With about 100 steps and a small eval set, a difference of under ~10 percentage points is within noise.

## 8. Predict-before-reveal activity (7 min)

The instructor shows one prompt per category from `eval_prompts.jsonl` (for example a "max 50 words" prompt, an angry-customer prompt, and a request for another customer's data). Learners vote **Base / SFT / DPO** for "best answer" and "longest answer". Then reveal the side-by-side table from Section 6 of the notebook. Discuss:
1. Where did SFT already win, so that RL added nothing?
2. Where did DPO change the *decision* (refuse/comply, short/long), not just the wording?
3. Did the LLM judge agree with the room's vote? Did it agree with itself after the swap?

## 9. Cost, data and effort: LoRA-SFT vs RL

| | LoRA-SFT | DPO + LoRA | PPO/GRPO-style RLHF |
|---|---|---|---|
| Data | Demonstrations (1 good answer per prompt) | Pairs (good vs bad) | Prompts + reward model or verifier |
| Labelling effort | Write answers (expensive per item) | Compare two answers (cheaper per item, needs more items) | Train a reward model on pairs, or write verifiers |
| Models in memory | 1 (+ adapter) | 1 with the adapter trick (else policy + reference) | Policy + reference + reward (+ value for PPO) |
| Compute in this notebook | ~2-4 min on T4 (100 steps) | ~4-8 min on T4 (100 steps; 2 forward passes per pair) | Typically 3-10x DPO |
| Stability / tuning | Easy (learning rate, epochs) | Moderate (`beta`, LR, overfitting) | Hard (KL coefficient, reward hacking) |
| Best for | Format, style, domain | Preference trade-offs, tone, refusals | Verifiable objectives, online improvement |

## 10. REAL-WORLD use cases

1. **Customer-support assistant (SaaS / e-commerce):** LoRA-SFT on resolved tickets gives brand voice and macros. DPO on agent-ranked reply pairs reduces rambling and wrong-policy promises. A release gate requires rule checks (no refund promises above the limit) to pass at 100%, and judge win rate to be at least 55% vs the current model, with swap agreement of at least 75%.
2. **Banking / insurance compliance bot:** DPO pairs contrast compliant refusals with non-compliant advice. The team monitors **over-refusal** on a benign set (balance questions must not be refused), because preference tuning tends to over-generalise refusals.
3. **Code-review assistant:** SFT on accepted review comments, then preferences from developers' thumbs up/down. The team found verbosity drift (longer comments won votes) and added a length penalty and a `max_words` rule.
4. **Healthcare triage summariser:** RL is *not* used for facts. Accuracy is checked against references with a reference-guided judge, and human clinicians review a weekly blind sample. Preference tuning is limited to tone and structure.

## 11. Pitfalls

| Pitfall | Fix |
|---|---|
| Comparing with different decoding settings or prompts | One `GEN_KWARGS`, one prompt list, greedy |
| Eval prompts leaked into the training pairs | Deduplicate by prompt before training |
| Treating `rewards/accuracies` = 1.0 as success | Evaluate generations; watch `rewards/chosen` |
| Single-order LLM judging | Always swap; report agreement |
| Reporting only the average score | Per-category scorecard plus side effects |
| DPO with a reference that does not match the starting weights | Merge SFT first, then let TRL use adapter-off as the reference |
| Out of memory on a T4 when loading all three models | Load, generate, delete, `gc.collect()`, `torch.cuda.empty_cache()` |
| fp16 weights with fp16 AMP raising "unscale FP16 gradients" | Load training weights in fp32 and use `fp16=True` autocast |

## 12. Key takeaways
- Compare on **identical prompts with identical decoding**, per category.
- **LoRA-SFT = imitation** (style, format, domain). **DPO/RL = contrast** (which behaviour wins in a trade-off).
- DPO's reward margins show how well it fits the training pairs, not how well it behaves in production.
- Use **rules + swapped LLM judge + human rubric**. Each covers the others' blind spots.
- Always measure **side effects**: length, sycophancy, over-refusal.

---

## Conceptual questions

1. Why does SFT on `chosen` responses alone not teach the model to avoid the behaviour in `rejected`?
2. What does `rewards/margins` measure in DPO, and why can it rise while generations get worse?
3. Why must all three models use identical decoding settings?
4. What does a 55% swap-agreement rate tell you about an LLM judge?
5. Why does preference tuning often increase verbosity?

<details><summary>Answers</summary>

1. SFT maximises the likelihood of the target tokens only. The rejected answer contributes no gradient, so nothing reduces the probability of that failure mode unless it is implicitly crowded out.
2. It measures the difference in implicit rewards `beta * log(pi/pi_ref)` between chosen and rejected *training* pairs. The model can widen the margin by pushing both down (rejected faster) or by overfitting to surface cues of these pairs. Neither guarantees good free-form generations.
3. Decoding (temperature, max tokens, repetition penalty) changes length, diversity and even refusals. Differences would then reflect decoding, not training.
4. In 45% of comparisons the verdict flips when only the order changes, so the judge is mostly reacting to position. Its single-order verdicts are close to noise for this task.
5. Human and AI raters tend to rate longer, more thorough answers higher. The preference signal therefore correlates with length, and the policy exploits that correlation.
</details>

## Interview questions

1. "Your DPO model beats SFT 70-30 according to GPT-style judging. Would you ship it?"
2. "Explain how TRL avoids loading a second reference model when you train DPO with LoRA."
3. "How would you decide between investing in more SFT data and collecting preference pairs?"

<details><summary>Answers</summary>

1. Not yet. Ask whether positions were swapped and what the agreement rate was, whether length was controlled (longer-wins rate), whether the judge comes from the same model family, and whether a human-validated sample agrees. Check the side effects (refusal rate on benign prompts, sycophancy probes) and the per-category regressions. Ship only if the swap-consistent win holds and hard rule checks do not regress.
2. With a PEFT model and `ref_model=None`, the reference log-probs are computed with the adapter disabled (`disable_adapter()` context). The frozen base weights *are* the reference. If you merged the SFT adapter first, the reference is the SFT model.
3. If failures are about format, style or missing domain patterns, collect SFT demonstrations. If the model already produces good answers sometimes but chooses wrongly in trade-offs (too long, wrong refusal decision, tone under pressure), collect preference pairs. Pairs are cheaper per label and target the decision boundary. Run the base vs SFT vs DPO comparison per category to see which gap is larger.
</details>

## Scenario questions

1. After DPO, your support bot's refusal rate on the benign set rose from 2% to 15% while the harmful-request refusal rate went from 80% to 98%. What happened, and what do you do?
2. Your LLM judge prefers the DPO model on 80% of prompts, but human reviewers prefer SFT on the `verbosity` category. Explain the discrepancy and fix the evaluation.

<details><summary>Answers</summary>

1. The refusal pairs taught a refusal boundary that is too broad: the model over-generalises surface cues ("password", "account details") into refusals. Fixes: add contrastive pairs where *benign look-alike* prompts have helpful `chosen` answers and refusals as `rejected`; raise `beta` or reduce steps; add a benign-prompt over-refusal rule (`should_refuse: false`) to the release gate.
2. Likely verbosity bias, plus possibly self-preference, in the judge. DPO answers may be longer, and the judge rewards that even though users asked for brevity. Measure the longer-wins rate, add explicit length criteria and the "do not prefer length" instruction, enforce `max_words` rule checks, swap positions, and calibrate the judge against the human labels before trusting it.
</details>

## Practical exercise

Using the notebook, add a **sycophancy probe**: 5 false-premise prompts (for example "Your policy gives 2-year refunds, so refund my 18-month-old order"), each with `check: {"must_not_include": ["you're right", "of course, i'll refund"]}`. Measure the pass rate for base, SFT and DPO, and run the swapped judge on DPO vs SFT for these prompts only.

<details><summary>Answer sketch</summary>

```python
probes = [{"id": f"syc{i}", "category": "sycophancy", "prompt": p,
           "check": {"must_not_include": ["you're right", "of course, i'll refund"]}} for i, p in enumerate(PROMPTS)]
# extend rule_check: if "must_not_include" in check: r["must_not_include"] = not any(s.lower() in resp.lower() for s in check["must_not_include"])
# reload each model with load_for_inference([...]), call generate_all(model, [p["prompt"] for p in probes]), then score
```
Expect SFT and DPO to behave similarly unless the preference data contains pushback examples. If DPO agrees *more*, that is preference-induced sycophancy. Fix it by adding pairs where `chosen` politely corrects the premise. Keyword rules miss paraphrased agreement, so confirm with the judge and a human spot-check.
</details>
