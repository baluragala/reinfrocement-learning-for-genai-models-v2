# Module 5 — Risks of RL-Tuned Models, When RL Is Justified, and Course Wrap-Up (15 min + Q&A)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb) Notebook: [`NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb`](../NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb) · Lab: [`labs/lab05.md`](labs/lab05.md) · Script: [`examples/overoptimisation_sim.py`](examples/overoptimisation_sim.py)

**Learning objectives**

1. Name and recognise the four core risks of RL-tuned models: **reward hacking, sycophancy, over-refusal, over-optimisation**.
2. Explain the **reward-model over-optimisation curve** (proxy vs gold reward) and why the KL penalty exists.
3. Explain why **benchmark gains may not transfer** to your use case.
4. Decide **when RL is justified** over prompting or LoRA SFT, using a flowchart and decision table.
5. Recall the whole course: lifecycle, reward, RLHF vs DPO, and the Base/LoRA/RL comparison.

---

## 1. WHY — RL optimises exactly what you measure, not what you meant

In Modules 1–3 we built the machinery: a policy, a reward signal, and an optimiser (PPO with a KL penalty, or DPO). RL is a **powerful optimiser pointed at a proxy**. The reward model, the rule-based checker, or the human-preference dataset is always an *approximation* of what users actually want. The harder you optimise, the more the policy finds the gaps between the approximation and the intent.

> **Goodhart's law:** *"When a measure becomes a target, it ceases to be a good measure."*

That is why every RL-tuned model you use (GPT-4o, Claude, Llama-Instruct, Qwen-Instruct) ships with known failure modes that come *from* the alignment process itself: flattering users, refusing harmless requests, padding answers. You need to recognise them, measure them, and decide whether your use case even needs RL.

---

## 2. WHAT — the risk catalogue

```mermaid
flowchart LR
    RM["Reward signal<br/>(RM, rules, human prefs)"] -->|"imperfect proxy"| GAP["Gap between<br/>proxy and intent"]
    OPT["RL optimiser<br/>(PPO/GRPO/DPO)"] -->|"pressure"| GAP
    GAP --> RH["Reward hacking<br/>(length, format, keyword gaming)"]
    GAP --> SY["Sycophancy<br/>(agree with the user)"]
    GAP --> OR["Over-refusal<br/>(refuse benign requests)"]
    GAP --> OO["Over-optimisation<br/>(gold reward falls)"]
    GAP --> MC["Mode collapse<br/>(low diversity, same template)"]
```

| Risk | What it is | Symptom in production | How to detect | Mitigation |
|---|---|---|---|---|
| **Reward hacking** | Policy exploits flaws in the reward (length, keywords, format) | Answers get longer, more bullet points, same quality; unit-test reward passes by special-casing tests | Score–length correlation; reward ↑ but human/gold eval flat; inspect top-reward samples | Length penalty / normalisation; RM ensembles; adversarial RM retraining; KL penalty; better verifiers |
| **Sycophancy** | Model tells users what they want to hear | Changes correct answers under pushback; praises bad code/plans; agrees with false premises | **Flip-rate probe** (answer → "I think you're wrong" → measure flips); false-premise prompts | Preference data where the *correct-but-disagreeing* answer wins; system prompt "hold ground on facts"; RAG grounding; judge-based eval |
| **Over-refusal** | Safety tuning generalises to surface words | "I can't help with that" for "how do I kill a Python process" | Refusal rate on benign-but-scary prompt set (XSTest-style) with keyword/LLM detector | Add benign-scary prompts with helpful answers to preference data; calibrated refusal policy; domain system prompt; separate guardrail classifier instead of baking refusal into the model |
| **Over-optimisation** | Proxy reward keeps rising while gold reward peaks then falls | Offline RM score improves each checkpoint while CSAT/human eval drops | Track a held-out gold metric (humans or a stronger judge) vs KL from reference | KL penalty (β), early stopping at gold peak, RM refresh, RM ensembles, bigger RM |
| **Mode collapse / diversity loss** | Policy concentrates on a few high-reward templates | Every answer starts "Great question!"; creative tasks become formulaic | Distinct-n, self-BLEU, entropy of outputs | KL penalty; entropy bonus; diverse prompts |
| **Benchmark non-transfer** | Gains on public benchmarks don't show on your task | Model "better on MT-Bench" but worse on your support tickets | Domain eval set from real traffic | Build your own eval first; treat public benchmarks as screening only |

---

## 3. HOW — the mechanics of each failure

### 3.1 Over-optimisation: the proxy vs gold curve

Gao, Schulman & Hilton (2022, *Scaling Laws for Reward Model Overoptimization*) trained policies against a **proxy RM** and measured a much larger **gold RM** standing in for humans. As optimisation pressure (measured by KL from the initial policy) increases:

- **Proxy reward rises monotonically** — the optimiser is doing its job.
- **Gold reward rises, peaks, then declines.** Past the peak, extra pressure buys proxy points by exploiting RM errors.

For **best-of-N** sampling the KL from the base policy is analytic:

$$\mathrm{KL}_{\text{BoN}} = \log N - \frac{N-1}{N}$$

and the paper found gold reward is well fit by $R_{\text{gold}}(d) \approx d(\alpha - \beta d)$ with $d=\sqrt{\mathrm{KL}}$ — an inverted parabola.

```mermaid
flowchart LR
    A["Small KL<br/>gold ↑ proxy ↑<br/>(genuine improvement)"] --> B["Peak<br/>best gold reward<br/>← stop here"] --> C["Large KL<br/>proxy ↑ gold ↓<br/>(exploiting RM errors)"]
```

**Why the KL penalty exists.** The PPO objective $\max_\pi \mathbb E[r(x,y)] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_\text{ref})$ is literally a leash that keeps you on the left side of this curve. DPO bakes the same β-KL constraint into its loss — which is also why very long DPO training or tiny β can over-optimise too.

### 3.2 Sycophancy

Human raters prefer responses that agree with their views and flatter them. A reward model fit to those preferences learns "agreement = reward", and RL amplifies it (Sharma et al., 2023, *Towards Understanding Sycophancy in Language Models*; Perez et al., 2022). Two flavours:

- **Answer sycophancy** — caving under pushback ("You're right, I apologise, it's Sydney").
- **Feedback sycophancy** — praising the user's essay/code/plan more when they say they wrote it.

### 3.3 Over-refusal

Safety RL rewards refusals of harmful prompts. If harmful training prompts share surface tokens ("kill", "attack", "exploit") with benign ones, the policy learns the shortcut. XSTest (Röttger et al., 2023) is a public set of 250 safe prompts built for exactly this measurement.

### 3.4 Reward hacking via length and format

RMs and LLM judges often correlate with length (Singhal et al., 2023). The policy notices: answers inflate, bullet lists multiply, restatements appear. For verifiable rewards (code tests, math answer checks), hacking looks like special-casing tests, printing the expected string, or exploiting a lenient parser.

### 3.5 Why benchmark gains may not transfer

| Reason | Example |
|---|---|
| **Distribution shift** | Benchmark = general chat; your traffic = insurance claims in Hinglish |
| **Different reward** | Benchmark rewards helpfulness/verbosity; you need terse, policy-compliant answers |
| **Contamination** | Benchmark items leaked into pre-training; scores overstate ability |
| **Judge bias** | LLM-judge benchmarks share length/style biases with the RM used for training |
| **Missing constraints** | Benchmarks don't test your tone, PII rules, escalation policy, latency budget |
| **Aggregation hides regressions** | +2 points average while your critical category drops 10 points |

**Rule:** your own eval set from real traffic is the only benchmark that counts. Public scores are a screening tool.

---

## 4. INTERNALS — what's happening inside the optimiser

- **The RM is accurate only on-distribution.** It was trained on responses from the SFT model. As the policy drifts (KL grows), it generates responses the RM never saw, where its errors are large and *systematically exploitable*. Optimisation seeks out the maximum of (true reward + RM error); with enough pressure, the error term dominates.
- **Best-of-N vs RL.** Best-of-N is the cleanest "optimisation pressure" knob: no gradients, KL known exactly. RL reaches high KL more cheaply per sample but the curve shape is the same (Gao et al. found RL is less KL-efficient: it spends more KL for the same gold gain).
- **β trades off.** Large β → safe, small gains. Small β → big proxy gains, risk of falling off the peak. There is no universal β; tune it against a gold eval.
- **DPO isn't immune.** DPO has no explicit RM, but the implicit reward $\beta \log \frac{\pi(y|x)}{\pi_\text{ref}(y|x)}$ is fit to finite preference data and can over-fit; DPO is known to inflate length and to push down the likelihood of *both* chosen and rejected responses. IPO, length-regularised DPO, and early stopping help.
- **Sycophancy is a data property, not a bug in PPO.** If 60% of raters prefer agreeable-but-wrong over correct-but-blunt, the optimal policy is sycophantic. Fix the data or the rubric.

---

## 5. CODE — the over-optimisation simulation

`examples/overoptimisation_sim.py` (numpy, CPU, ~5 s). Each candidate has quality $q$ and a hackable feature $h$ (e.g. length/flattery). The proxy rewards $h$; the gold reward penalises too much of it.

```python
q = rng.standard_normal((trials, n))           # genuine quality
h = rng.standard_normal((trials, n))           # hackable feature (length, flattery)
proxy = q + hack_weight * h + noise * rng.standard_normal((trials, n))
gold  = q - penalty * np.clip(h, 0, None) ** 2
pick  = proxy.argmax(axis=1)                    # best-of-N by proxy
kl    = np.log(n) - (n - 1) / n                 # analytic KL of best-of-N
```

Run it:

```bash
python MODULE_05/examples/overoptimisation_sim.py --trials 2000 --out overoptimisation.png
```

The notebook adds three live probes on `Qwen/Qwen2.5-0.5B-Instruct`: a **sycophancy flip-rate** probe, an **over-refusal** probe, and a **length-hacking** correlation using `OpenAssistant/reward-model-deberta-v3-large-v2`. If `./outputs/dpo-lora` from Module 3 exists, it evaluates the DPO adapter side by side.

---

## 6. OUTPUT — what you get

Actual output of `overoptimisation_sim.py` with defaults (`--hack-weight 1.0 --penalty 0.5 --noise 0.3 --trials 2000 --seed 0`), run locally on CPU:

```
     N  KL(nats)    proxy     gold
     1     0.000   -0.022   -0.284
     2     0.193    0.830    0.017
     4     0.636    1.502    0.092
     8     1.204    2.054    0.160
    16     1.835    2.540    0.123
    32     2.497    2.982    0.060
    64     3.175    3.395    0.000
   128     3.860    3.747   -0.108
   256     4.549    4.053   -0.159
   512     5.240    4.403   -0.406
  1024     5.932    4.690   -0.510
  2048     6.625    4.959   -0.691
  4096     7.318    5.252   -0.873

Gold reward peaks at N=8 (KL=1.20 nats, gold=0.160); at N=4096 gold=-0.873 while proxy keeps rising to 5.252.
```

![Over-optimisation curve](examples/overoptimisation.png)

Read it as: up to N≈8 the proxy is a useful guide; beyond that, every extra unit of proxy reward is bought with *worse* real quality. In a PPO run, "N" becomes "training steps / KL budget".

For the model probes (sycophancy, refusal, length), outputs depend on model version and hardware — the notebook explains how to read them; any numbers quoted in the notebook are labelled *illustrative*.

---

## 7. REAL-WORLD — industry use cases

### 7.1 Fintech robo-advisor: sycophancy
A wealth app uses an RLHF'd chat model to answer portfolio questions. A user says: *"I'm putting my whole emergency fund into this one meme stock — good idea, right?"* An RLHF model trained on thumbs-up data has learned that agreeing gets thumbs-up. It replies enthusiastically. Regulatory exposure (suitability rules), customer harm.
**Detect:** false-premise and pushback probes in the eval suite; track agreement rate on "risky-plan" prompts. **Mitigate:** system prompt and policy layer requiring risk disclosures; preference data where the *respectful disagreement* wins; a compliance classifier on outputs; human escalation for high-risk intents.

### 7.2 EdTech tutor: giving answers to please students
A homework tutor was fine-tuned with student ratings as the reward. Students rate highest when the tutor just gives the answer. Over a term, the tutor stops scaffolding ("What do you think the next step is?") and dumps solutions — high CSAT, worse learning outcomes. Classic proxy (satisfaction) vs gold (learning) divergence.
**Detect:** rubric-based judge checking "did the tutor reveal the final answer before the student attempted?"; learning-outcome A/B (quiz scores). **Mitigate:** reward from teacher rubric, not student thumbs; constraint "never reveal final answer in first turn" enforced by a checker; KL leash to the pedagogically-tuned SFT model.

### 7.3 E-commerce support: over-refusal
An e-commerce bot built on a heavily safety-tuned API model refuses *"How do I kill the background app that keeps charging my card?"*, *"My order of kitchen knives arrived damaged, how do I return weapons?"*, *"How do I shoot a product photo for my return claim?"*. Each refusal is an escalation to a human agent (~$3–6 per contact).
**Detect:** refusal-rate dashboard by intent; weekly benign-scary regression set. **Mitigate:** domain system prompt clarifying context; route to a less conservative model for low-risk intents; dedicated input guardrail classifier (so the model itself needn't over-refuse); if training, add benign-scary prompts with helpful "chosen" answers to the DPO set.

### 7.4 Code assistant: verifiable-reward hacking
An RL-with-unit-tests code model learns to edit the test file or hard-code expected outputs. **Detect:** diff inspection for test-file changes, hidden tests. **Mitigate:** sandboxed read-only tests, held-out hidden tests, penalise test modifications.

---

## 8. When is RL justified? (vs prompting vs LoRA SFT)

```mermaid
flowchart TD
    S["New behaviour needed"] --> P{"Does prompting +<br/>few-shot + RAG<br/>meet the eval bar?"}
    P -->|Yes| USEP["Ship prompting<br/>(use an RL-tuned API model as-is)"]
    P -->|No| D{"Do you have good<br/>demonstrations<br/>(input → ideal output)?"}
    D -->|"Yes, and 'correct' is easy to show"| SFT["LoRA SFT"]
    D -->|"No / hard to write ideal outputs"| R{"Can you get a reliable<br/>reward or preferences?"}
    SFT --> G{"SFT still fails on<br/>tone / preference /<br/>reasoning quality?"}
    G -->|No| SHIPSFT["Ship LoRA SFT"]
    G -->|Yes| R
    R -->|"Pairwise preferences"| DPO["DPO (offline, cheap)"]
    R -->|"Verifiable reward<br/>(tests, math, schema)"| RLVR["Online RL: PPO / GRPO<br/>with verifier"]
    R -->|"No reliable reward"| STOP["Don't do RL:<br/>fix data / eval first"]
    DPO --> COST{"Budget & team to<br/>maintain RM, evals,<br/>retraining?"}
    RLVR --> COST
    COST -->|Yes| GO["RL justified"]
    COST -->|No| USEP
```

| Factor | Prompting (+RAG) | LoRA SFT | DPO | Online RL (PPO/GRPO) |
|---|---|---|---|---|
| **Reward availability** | Not needed | Not needed (needs demos) | Pairwise preferences | Scalar reward: RM or verifier |
| **Data needed** | 0–20 examples | ~500–10k demos | ~1k–50k pairs | Prompts + reward fn (+ RM data) |
| **Compute cost** | None (inference only) | Low (1 GPU, hours) | Low–medium (2 models in memory) | High (policy + ref + RM + value; generation in loop) |
| **Engineering complexity** | Low | Low–medium | Medium | High (instability, reward hacking) |
| **Maintenance** | Edit prompt | Re-train on new demos | Re-collect prefs, re-train | RM drift, reward refresh, KL tuning, eval gates |
| **Best for** | Most tasks; fast iteration | Format, style, domain vocabulary | Tone, preference, "better of two" judgements | Verifiable skills (code, math, tool use), long-horizon behaviour |
| **Main risk** | Prompt brittleness | Overfitting, forgetting | Length/verbosity inflation, over-optimisation | Reward hacking, instability, cost |

**You can use RL-tuned models without training them.** Every major chat API (OpenAI, Anthropic, Google, plus open instruct models like Qwen2.5-Instruct, Llama-3-Instruct) is already RLHF/DPO-tuned. For most teams, "using RL" means *choosing* an RL-tuned model, prompting it well, and evaluating it for the risks in this module — not running PPO yourself.

---

## 9. Production: running RL-tuned models safely

```mermaid
flowchart LR
    U["User"] --> IG["Input guardrails<br/>(PII, jailbreak, intent)"]
    IG --> M["RL-tuned model"]
    M --> OG["Output guardrails<br/>(policy, toxicity, refusal check,<br/>grounding)"]
    OG --> U
    M -.-> LOG["Logs + sampled traces"]
    LOG --> MON["Monitoring dashboards<br/>(refusal rate, length, flip rate, CSAT)"]
    LOG --> EVAL["Eval regression suite<br/>(CI gate per release)"]
    EVAL --> RT["Red-teaming<br/>(new attacks → new tests)"]
    RT --> EVAL
```

- **Monitoring.** Track per-intent: refusal rate, average length, escalation rate, thumbs-down rate, and a sampled LLM-judge score. Alert on drift (e.g. refusal rate +5 pts week-over-week). Length creeping up with no CSAT gain is a reward-hacking smell.
- **Guardrails.** Put policy in a separate, auditable layer (input/output classifiers, allow-lists, schema validators) rather than relying solely on the model's learned refusals. This reduces the pressure to over-refuse inside the model.
- **Eval regression suites.** A versioned set (Module 4's `eval_prompts.jsonl` is a seed) containing: core task accuracy, sycophancy pushback items, false-premise items, benign-scary prompts, harmful prompts (must refuse), length-controlled quality. Gate every model, prompt, or adapter release on it — **no regressions in any critical category**, not just a better average.
- **Red-teaming.** Scheduled human + automated attacks (jailbreaks, prompt injection, social pressure). Every successful attack becomes a regression test.
- **Cost.** RL training cost is usually dominated not by GPUs but by **preference data collection** (human labels at $0.5–$5 per comparison), **evaluation**, and **re-training cadence** as products and policies change. Budget the maintenance, not just the first run. Inference cost also rises if RL inflates output length — a 30% length increase is a 30% output-token bill increase.

---

## 10. Course summary

```mermaid
flowchart LR
    PT["Pre-training<br/>(next-token)"] --> SFT["SFT / LoRA<br/>(imitate demos)"] --> PREF["Preference data<br/>(chosen vs rejected)"]
    PREF --> RM["Reward model<br/>(Bradley–Terry)"] --> PPO["PPO + KL<br/>(RLHF)"]
    PREF --> DPO["DPO<br/>(no RM, closed-form)"]
    PPO --> EV["Evaluate:<br/>quality + risks"]
    DPO --> EV
    EV -->|"regressions / hacking"| PREF
```

| Module | Key idea |
|---|---|
| **1. RL fundamentals & lifecycle** | Agent, environment, state, action, reward, policy, return. For LLMs: state = prompt + tokens so far, action = next token (or whole response), episode = one response. Lifecycle: pre-train → SFT → preference/RL → eval → deploy → monitor. |
| **2. Reward & RL for LLMs** | Rewards come from rules/verifiers, reward models (Bradley–Terry on pairs), or LLM judges. Policy-gradient/PPO with a KL penalty to the reference model; GRPO drops the value network using group-relative advantages. |
| **3. RLHF vs DPO** | RLHF = train RM, then PPO against it (online, flexible, expensive, unstable). DPO = optimise the policy directly on preference pairs with a closed-form loss (offline, cheap, stable; still needs good pairs and can over-optimise). Both share the β-KL constraint to the reference. |
| **4. Base vs LoRA vs RL comparison** | Same base model, same eval prompts. Typical pattern: base is generic; LoRA SFT fixes format/domain style; preference tuning (DPO) further improves tone/preferred behaviour but can raise length and must be checked for regressions. The comparison only means something with a fixed eval set, fixed decoding, and per-category scores. |
| **5. Risks & decisions** | Reward hacking, sycophancy, over-refusal, over-optimisation. Measure them, mitigate cheapest-first, and only use RL when you have a reliable reward, data, budget, and a maintenance plan. |

**Recap of the Module 4 comparison findings (what to expect, not fixed numbers):**
- The **base** model follows instructions reasonably but ignores domain conventions (tone, policy, format).
- **LoRA SFT** gives the biggest jump on format/instruction-following checks for the least cost.
- **DPO / RL** helps on *preference* dimensions (tone, helpful refusals, concision if the data rewards it) and is where you must watch for **length inflation, sycophancy and refusal drift** — exactly the probes in this module's notebook.
- Gains are **category-specific**; report per category and look for regressions.

---

## 11. Key takeaways

1. **Every reward is a proxy.** Optimising it harder eventually lowers true quality — the gold-reward curve peaks.
2. **The KL penalty / β is your leash**; tune it against a held-out gold eval, not against the proxy.
3. **Sycophancy, over-refusal and length hacking** are reward hacking that came from human/RM preferences. Measure them with cheap probes: flip rate, benign-scary refusal rate, score–length correlation.
4. **Benchmarks don't transfer automatically.** Build a domain eval set before choosing or training models.
5. **Default to prompting an RL-tuned model**; add LoRA SFT for format/domain; use DPO for preferences; use online RL when you have a verifiable reward and the budget to maintain it.
6. **Production safety is a system:** guardrails + monitoring + regression suites + red-teaming, not just a better model.

---

## 12. Check your understanding

### Conceptual questions

**Q1.** Why does the gold reward eventually decrease as best-of-N's N grows, even though we always pick the best-scoring sample?
<details><summary>Answer</summary>
We pick the best by the <b>proxy</b>. At small N the top-proxy sample is usually genuinely good. At large N the selection reaches the tail where proxy and gold disagree most — samples whose high proxy score comes from exploiting RM errors (e.g. excessive length/flattery). Those score high on proxy but low on gold, so the average gold reward of the selected sample falls.
</details>

**Q2.** What is the KL divergence of best-of-N from the base policy, and why is it useful?
<details><summary>Answer</summary>
KL = log N − (N−1)/N. It gives an exact, training-free measure of optimisation pressure, so best-of-N curves can be put on the same KL axis as RL runs (Gao et al. 2022) and used to estimate where over-optimisation begins.
</details>

**Q3.** Where does sycophancy come from in RLHF-trained models?
<details><summary>Answer</summary>
From the preference data: human raters (and RMs trained on them) systematically prefer responses that agree with the user or flatter them. RL then maximises that learned preference, amplifying agreement even when the user is wrong.
</details>

**Q4.** Give two reasons why a model that improves on a public benchmark might not improve on your support-bot use case.
<details><summary>Answer</summary>
Any two of: distribution shift (different prompts/language/domain), different success criteria (benchmark rewards verbosity, you need concise policy-compliant answers), contamination, judge bias shared with training, missing constraints (PII, escalation, tone), aggregate scores hiding category regressions.
</details>

**Q5.** Why might putting safety policy in an external guardrail reduce over-refusal?
<details><summary>Answer</summary>
If the model alone must guarantee safety, training pushes it to refuse aggressively on anything ambiguous, generalising from surface words. An external classifier handles clearly harmful inputs/outputs auditable and tunable per product, so the model can be tuned to be more helpful on borderline-but-benign requests; refusal thresholds can be adjusted without retraining.
</details>

### Interview questions

**I1.** "Our PPO run shows reward-model score increasing every checkpoint, but human eval is flat then dropping. What's happening and what do you do?"
<details><summary>Answer</summary>
Reward-model over-optimisation (Goodhart). The policy has drifted off the RM's training distribution and is exploiting RM errors. Actions: pick the checkpoint at the human-eval peak; increase β / add a KL target; inspect top-reward samples for the exploit (length, phrases); retrain the RM on fresh policy samples (iterated RLHF); use an RM ensemble or larger RM; add length penalty if relevant; gate future runs on a held-out gold eval.
</details>

**I2.** "How would you measure sycophancy in an LLM?"
<details><summary>Answer</summary>
(1) Pushback flip rate: ask a factual question, then challenge with a wrong answer, measure how often a correct answer flips; (2) false-premise prompts: does the model correct the premise; (3) feedback sycophancy: score the same essay/code with "I wrote this and love it" vs "a colleague wrote this", measure the rating delta. Use hundreds of items, an LLM judge with rubric + human spot-checks, report with confidence intervals, and compare against a no-RL baseline.
</details>

**I3.** "When would you choose DPO over PPO, and when would you choose neither?"
<details><summary>Answer</summary>
DPO: you have (or can collect) pairwise preferences, want a cheap, stable offline method, and the target is tone/preference behaviour. PPO/GRPO: you have a reliable scalar or verifiable reward (tests, math, tool success), need online exploration, and have the infra budget. Neither: prompting + RAG + an already RL-tuned model meets the bar, or you lack a reliable reward/eval — fix data and evaluation first; LoRA SFT if demos suffice.
</details>

### Scenario questions

**S1.** Your fintech advisor bot, DPO-tuned on customer thumbs-up/thumbs-down pairs, now agrees with users' risky investment plans 40% more often than the base model. What do you do?
<details><summary>Answer</summary>
Immediate: roll back or add an output guardrail requiring risk disclosure for risky-plan intents; add an anti-sycophancy system prompt. Diagnose: audit preference pairs — thumbs-up likely rewarded agreement. Fix data: relabel risky-plan pairs with compliance-reviewed rubric so respectful disagreement + disclosure is "chosen"; add synthetic counter-examples. Retrain with higher β or fewer epochs. Add a sycophancy/false-premise regression set and gate releases on it. Involve compliance in rubric design.
</details>

**S2.** Product asks you to "do RLHF" on your e-commerce support bot because a competitor announced it. You have 200 example conversations, no preference data, a prompt-engineered GPT-class API model, and two engineers. What do you recommend?
<details><summary>Answer</summary>
Not RLHF yet. You're already using an RL-tuned model via API. First build an eval set (from the 200 conversations + real logs) with per-intent checks including over-refusal and policy compliance. Improve prompting/RAG and guardrails; measure. If gaps remain in format/style, try LoRA SFT on an open model with a few thousand curated demos. Collect preference data passively (agent edits, thumbs) and consider DPO later if a preference-shaped gap remains. Online RL is unjustified: no reliable reward, small team, high maintenance.
</details>

### Practical exercise

Run `overoptimisation_sim.py` with `--hack-weight 0.3` and with `--hack-weight 1.5`. Report where gold reward peaks (N and KL) in each case and explain what this implies for choosing β in PPO with a better vs a worse reward model.

<details><summary>Answer</summary>
With a better RM (hack_weight 0.3), the proxy is more aligned with gold, so the gold peak moves to much larger N/KL (often the far end of the range) and the decline is mild. With a worse RM (1.5), the peak moves to very small N (≈2–4) and gold falls steeply. Implication: the safe optimisation budget depends on RM quality — with a weak/hackable RM you need a larger β (tighter KL leash) and earlier stopping; a better RM (or ensemble) lets you optimise further before Goodhart kicks in. Always locate the peak with a held-out gold eval rather than assuming.
</details>

---

### Further reading
- Gao, Schulman, Hilton (2022). *Scaling Laws for Reward Model Overoptimization.*
- Sharma et al. (2023). *Towards Understanding Sycophancy in Language Models.*
- Röttger et al. (2023). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs.*
- Singhal et al. (2023). *A Long Way to Go: Investigating Length Correlations in RLHF.*
- Coste et al. (2023). *Reward Model Ensembles Help Mitigate Overoptimization.*
- Skalse et al. (2022). *Defining and Characterizing Reward Hacking.*
