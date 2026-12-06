# Module 2 — Reward and RL for LLMs (30 min)

> Notebook: `NOTEBOOKS/02_reward_and_rl_for_llms.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/02_reward_and_rl_for_llms.ipynb)
> Lab: [labs/lab02.md](labs/lab02.md) · Code: [examples/reward_functions.py](examples/reward_functions.py), [examples/kl_toy.py](examples/kl_toy.py)

**Learning objectives**
1. Explain a reward as a *signal that scores a model response*, and compare four reward sources.
2. Map RL vocabulary onto an LLM (policy, state, action, reward; sequence-level and token-level views).
3. Describe the loop: **sample → score → nudge**.
4. Explain why we keep the model near its base version: the KL-regularised objective, with a numeric KL.
5. Use Bradley–Terry to turn human preferences into a reward (RLHF) or directly into a loss (DPO).
6. Design a reward and predict how it will be gamed.

---

## 1. WHY — the problem a reward solves

**Analogy: training a new support agent.** You can't write a rulebook for every customer email. Instead a team
lead reads the agent's replies and says "better", "worse", "never say that". Over weeks the agent drifts
toward replies the lead likes. That feedback signal is the **reward**.

Supervised fine-tuning (SFT) needs the *perfect answer* written out for every prompt. For many things we care
about ("more helpful", "politer", "the code passes the tests", "compliant with policy") it is far easier to
**judge** a response than to **write** the ideal one. RL lets us optimise for things we can only judge.

| SFT | RL with a reward |
|---|---|
| "Copy this exact answer" | "Here's a score for what you wrote — do more of what scores high" |
| Needs gold responses | Needs a scorer (rule, model, judge, human) |
| Learns imitation | Learns from its *own* samples, can exceed the demos |
| Cannot express "A is better than B" | Directly optimises preferences |

## 2. WHAT — RL terms mapped to an LLM

**Analogy: a chess player.** Board = state, move = action, win/lose = reward, the player's habits = policy.
For an LLM the "board" is the conversation so far, a "move" is the next token (or the whole reply).

```mermaid
flowchart LR
    subgraph RL["Classic RL"]
      S[State s] --> P[Policy π a given s]
      P --> A[Action a]
      A --> E[Environment]
      E --> Rw[Reward r]
      E --> S
    end
    subgraph LLM["LLM view"]
      X[Prompt x + tokens so far] --> M[LLM π_θ]
      M --> Y[Next token y_t / full response y]
      Y --> J[Scorer: rule / RM / judge / human]
      J --> R2["Reward r(x, y)"]
    end
    S -. maps to .-> X
    P -. maps to .-> M
    A -. maps to .-> Y
    Rw -. maps to .-> R2
```

| RL term | LLM meaning | Example |
|---|---|---|
| Policy π_θ(a\|s) | The LLM with weights θ | Qwen2.5-0.5B-Instruct |
| State s | Prompt (+ tokens generated so far) | "Where is my refund?" |
| Action a | Whole response y (bandit view) **or** next token y_t (token-MDP view) | "Your refund was issued…" |
| Reward r | Scalar score of the response | RM logit 2.3; unit tests 7/8 pass → 0.875 |
| Episode | One generation, prompt → EOS | |
| Reference policy π_ref | Frozen copy of the model before RL (usually the SFT model) | |
| Transition | Deterministic: append the token to the context | |

**Two views you will see in papers**
- **Sequence-level (contextual bandit):** one prompt, one full response, one reward. Simple; what DPO and GRPO reason about.
- **Token-level MDP:** each token is an action; reward is usually **0 for every token except the last**, which gets r(x, y). In PPO-RLHF a per-token KL penalty is added at every step: r_t = −β·(log π_θ(y_t|·) − log π_ref(y_t|·)), plus r(x,y) at the final token. This sparse/delayed reward is exactly the credit-assignment problem from Module 1.

## 3. Reward types

| Reward source | How it scores | Pros | Cons | Typical use |
|---|---|---|---|---|
| **Rule-based / verifiable** | Code: regex, length band, JSON parses, unit tests pass, exact math answer | Cheap, deterministic, transparent, hard to "fool" *if* truly verifiable | Narrow; only measures what you wrote; easy to game when it's a heuristic (length, keywords) | Math/code RL (GRPO, RLVR), format constraints |
| **Reward model (RM)** | A network trained on human preference pairs outputs a scalar | Captures fuzzy qualities (helpfulness, tone); fast at inference | Needs preference data; has blind spots → **reward hacking**; drifts out of distribution | Classic RLHF (InstructGPT, Llama-2-chat) |
| **LLM-as-judge** | A (bigger) LLM grades with a rubric prompt | No training; rubric is editable; can explain its score | Expensive; position/verbosity/self-preference bias; non-deterministic | RLAIF, Constitutional AI, evals |
| **Human** | People rate or rank responses directly | Ground truth for "what users want" | Slow, costly, noisy, inconsistent between raters | Collecting data for the RM / DPO, final evals |

Rule of thumb: **use a verifiable reward when one exists**; use a learned reward only where you can't verify, and
leash the policy with KL when you do.

## 4. HOW — the loop, intuitively

**Analogy: a cooking contest.** The cook makes several versions of a dish (sample), judges taste them (score),
and the cook leans toward the recipe tweaks the judges liked (nudge) — but keeps it recognisably the same
restaurant's food (KL).

```mermaid
sequenceDiagram
    autonumber
    participant D as Prompt dataset
    participant P as Policy π_θ (LLM)
    participant R as Reward fn / RM
    participant Ref as Reference π_ref (frozen)
    participant O as Optimizer
    loop every training step
        D->>P: batch of prompts x
        P->>P: sample K responses y per prompt (temperature > 0)
        P->>R: (x, y)
        R-->>O: reward r(x, y)
        P->>Ref: same (x, y) tokens
        Ref-->>O: log π_ref(y|x) → KL penalty
        O->>O: advantage = r − β·KL − baseline
        O->>P: gradient step: raise log-prob of high-advantage responses
    end
```

The update in one line (REINFORCE / policy gradient):

  ∇_θ J ≈ (1/K) Σ_k A_k · ∇_θ log π_θ(y_k | x),  with A_k = r̃_k − baseline

Responses with positive advantage become more likely; negative ones less likely. PPO adds clipping and a
value baseline; GRPO uses the group mean of K samples as the baseline (Module 4).

**Zero-training version: best-of-N.** Sample N, return the highest-scoring one. It already "optimises against the
reward" and its KL from the base policy is bounded by log N − (N−1)/N (≈ 1.0 nats for N=6). It's the baseline
every RL run should beat.

## 5. Keeping the model close to its base — the KL leash

**Analogy: a dog on a leash.** The dog (policy) chases smells (reward). The leash (KL to π_ref) lets it explore but
stops it running into traffic — i.e. into weird regions where the reward model is wrong and language breaks down.

```mermaid
flowchart LR
    Ref((π_ref<br/>base / SFT model)) ---|"short leash: large β<br/>safe, small gains"| A[π_θ stays fluent]
    Ref -.-|"long leash: small β<br/>big reward, big drift"| B[π_θ exploits reward:<br/>verbose, repetitive, sycophantic]
    Ref ---|"β tuned"| C[π_θ better on reward<br/>and still sounds like the base]
```

### The objective

  **max_θ  E_{x∼D, y∼π_θ(·|x)} [ r(x, y) ]  −  β · KL( π_θ(·|x) ‖ π_ref(·|x) )**

| Symbol | Meaning |
|---|---|
| θ | Trainable weights of the LLM |
| x ∼ D | Prompt drawn from the training prompt set |
| y ∼ π_θ(·\|x) | Response sampled from the current model |
| r(x, y) | Reward score of that response |
| π_ref | Frozen copy of the starting model (usually SFT) |
| KL(π_θ ‖ π_ref) | E_y[ log π_θ(y\|x) − log π_ref(y\|x) ] — how much more likely the policy makes its own outputs than the reference would. ≥ 0, = 0 iff identical |
| β | Leash strength. Typical 0.01–0.1 in PPO-RLHF; DPO's β plays the same role |

Because log π(y|x) = Σ_t log π(y_t|x, y_<t), the sequence KL is just the **sum of per-token log-ratios** —
which is how every library computes it.

**Closed-form insight:** the optimum of this objective is π*(y|x) ∝ π_ref(y|x)·exp(r(x,y)/β). The policy is the
reference re-weighted by exponentiated reward; β is the temperature. β→0 = greedy on reward; β→∞ = no change.
This is also the identity DPO is derived from.

### Numeric KL example

Three candidate replies; the reference and an RL-tuned policy assign:

| reply | π_ref | π_θ | π_θ·ln(π_θ/π_ref) |
|---|---|---|---|
| concise | 0.5 | 0.7 | 0.7·ln(1.4) = **+0.2355** |
| friendly | 0.3 | 0.2 | 0.2·ln(0.667) = **−0.0811** |
| verbose | 0.2 | 0.1 | 0.1·ln(0.5) = **−0.0693** |
| **KL** | | | **0.0851 nats** |

If E_πθ[r] = 0.80 and β = 0.1, the objective is 0.80 − 0.1·0.0851 = **0.7915**. If instead the policy had
collapsed onto one reply with π_ref = 0.05, KL = ln(1/0.05) ≈ **3.0 nats**, and with β = 0.1 it pays 0.30 reward
points for that drift — only worth it if the reward gain is bigger.

Token-level: if the policy gives the token "Additionally" log-prob −0.2 and the reference −0.9, that token adds
+0.7 nats to the sequence KL estimate.

## 6. Where the reward comes from: human preferences (RLHF and DPO)

People are bad at absolute scores ("is this a 6 or a 7?") but good at comparisons ("A is better than B").
So we collect **pairs** (x, y_w, y_l) — winner and loser — and assume the **Bradley–Terry** model:

  **P(y_w ≻ y_l | x) = σ( r(x, y_w) − r(x, y_l) )**,  σ(z) = 1/(1+e^(−z))

**Numeric example:** r_w = 2.0, r_l = 0.5 → σ(1.5) = **0.818**: the model believes humans prefer y_w 82% of the
time. The RM training loss is −ln σ(r_w − r_l) = −ln 0.818 = **0.201**. If both scored 1.0, P = 0.5 and loss =
ln 2 = 0.693 — the RM is pushed to separate them. Note only the *difference* matters: adding a constant to
every score changes nothing.

```mermaid
flowchart TB
    H[Humans compare A vs B] --> PD[(Preference pairs<br/>prompt, chosen, rejected)]
    PD --> RM[Train reward model<br/>loss = −log σ r_w − r_l]
    RM --> PPO[RLHF: PPO maximises r − β·KL]
    PD --> DPO[DPO: skip the RM, optimise the policy<br/>directly on pairs with implicit reward<br/>β·log π_θ/π_ref]
    PPO --> M[Aligned model]
    DPO --> M
```

- **RLHF (PPO):** preferences → reward model → RL loop with KL penalty. Flexible, online, but four models in memory
  (policy, reference, RM, value) and finicky.
- **DPO:** plugs π* ∝ π_ref·exp(r/β) into Bradley–Terry; the reward becomes β·log(π_θ(y)/π_ref(y)) and you train with a
  simple classification-style loss on the pairs. No RM, no sampling. Offline, cheaper, very popular (Module 3/4).

## 7. INTERNALS — what actually happens in code

1. **Sampling:** `model.generate(do_sample=True, temperature=0.7–1.0)` K times per prompt.
2. **Scoring:** reward fn on decoded text, or RM forward pass on (prompt, response) → logit.
3. **Log-probs:** one forward pass of policy *and* reference on prompt+response; `log_softmax` then `gather` the
   sampled token ids; mask out prompt and padding tokens.
4. **KL:** per-token `logp_policy − logp_ref` (the "k1" estimator; unbiased in expectation but can be negative on a
   single sample). TRL also offers k3 = (ratio − 1) − log ratio, which is always ≥ 0 and lower variance.
5. **Advantage:** reward − β·KL − baseline (group mean, value model, or moving average); often normalised.
6. **Update:** loss = −mean(A · log π_θ(y)) (+ PPO clip), backprop into the policy only; π_ref and RM stay frozen.

## 8. CODE

```python
# Rule-based reward (from examples/reward_functions.py)
def combined_support_reward(prompt, response):
    return (0.4 * keyword_coverage_reward(prompt, response, ("refund",))   # presence, not count
          + 0.3 * length_band_reward(prompt, response, 20, 80)              # band, not "longer is better"
          + 0.3 * politeness_reward(prompt, response)
          - 0.5 * repetition_penalty(prompt, response))                     # anti-stuffing

# Per-token log-probs and KL (from the notebook)
logits = model(ids).logits[0, :-1].float()
lp = torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0]
kl_seq = (lp_policy[resp_slice] - lp_ref[resp_slice]).sum()

# REINFORCE with KL penalty (toy)
shaped = R[a] - beta * (logpi[a] - logpi_ref[a])
loss = -((shaped - shaped.mean()) * logpi[a]).mean()
```

## 9. OUTPUT — what we observed

Executed locally (`python3 MODULE_02/examples/reward_functions.py`, real output):

```
response       naive_length     naive_keyword       length_band  keyword_coverage        politeness    neg_repetition  combined_support
good                   36.0               2.0               1.0               1.0               1.0              -0.0               1.0
terse                   2.0               1.0             0.407               1.0               0.5              -0.0             0.672
verbose               150.0               0.0              0.03               0.0               1.0            -0.966            -0.174
stuffed                75.0              45.0               1.0               1.0               1.0            -0.932             0.534
```
The naive rewards rank `verbose` and `stuffed` on top; the shaped reward ranks `good` first.

Executed locally (`python3 MODULE_02/examples/kl_toy.py`, numpy, CPU, real output):

```
beta    E[r]    KL(pi||ref)  P(verbose)  | analytic-optimum P(verbose)
0       0.994      2.922       0.991     |   1.000
0.05    0.989      2.860       0.983     |   1.000
0.2     0.730      1.032       0.537     |   0.540
1       0.408      0.027       0.093     |   0.093
```
β = 0: the policy collapses onto the reward-hacking verbose reply. β = 1: it barely leaves π_ref. The learned
policies match the closed form π* ∝ π_ref·exp(r/β).

LLM/GPU sections of the notebook (sampling, RM scores, KL of Qwen): *Illustrative expected output (not from an
executed run)* — RM scores for helpful replies roughly in the 0 to +5 range, unhelpful/filler replies negative;
best-of-N RM above the mean RM; the verbose-system-prompt policy shows a KL of several to tens of nats per response.

## 10. REAL-WORLD use cases

| Use case | Reward design | What gets gamed | Mitigation |
|---|---|---|---|
| **Customer-support bot tone** (e-commerce, telecom) | RM trained on agent-lead preferences + politeness rule + length band + CSAT proxy | Over-apologising, sycophancy ("You're absolutely right!"), long replies that look thorough | KL leash, length-normalised RM, rubric judge checks "resolved the issue", human spot-checks |
| **Code assistant with unit-test rewards** | Verifiable: fraction of hidden tests passing, compile success, lint | Special-casing test inputs, deleting/skipping tests, `assert True`, catching all exceptions | Hidden tests, sandbox with read-only test files, mutation tests, penalise test-file edits |
| **Fintech compliance assistant** | Rules (required disclaimers present, no forbidden phrases like "guaranteed returns"), LLM-judge with policy rubric, compliance-officer preferences | Boilerplate disclaimer stuffing while still giving advice; refusing everything (refusal = no violations) | Penalise over-refusal with a helpfulness term, judge checks substance, audit sample logs, keep β high |
| Math/reasoning (DeepSeek-R1-style) | Exact-answer match + format tag reward | Answer-format hacks, guessing | Strict parsers, verifiable answers only |

## 11. Pitfalls

- **Reward hacking / Goodhart:** "When a measure becomes a target, it ceases to be a good measure." Expect the optimiser to find every loophole.
- **Verbosity bias:** RMs and LLM judges often prefer longer answers → length creep. Track length every eval.
- **Unnormalised reward scale:** RM logits have arbitrary offset/scale; normalise (whiten) per batch or β becomes meaningless.
- **β too small** → drift, gibberish, mode collapse; **β too large** → no learning. Adaptive-KL controllers target a KL value.
- **Reference mismatch:** π_ref must be the exact starting checkpoint (same tokenizer, chat template, dtype).
- **Wrong log-prob masking:** including prompt or padding tokens in the KL/log-prob sum silently corrupts training.
- **Only watching mean reward:** always read samples; reward can rise while quality falls.
- **Single-sample KL estimate < 0:** normal for k1; average over many tokens/samples.

## 12. Key takeaways

- A **reward** is a scalar judgement of a response; RL optimises what you can *judge* but not easily *demonstrate*.
- LLM = policy, prompt = state, response/token = action; reward usually arrives only at the end.
- Loop: **sample → score → nudge**; best-of-N is the zero-training version.
- Objective: **E[r] − β·KL(π_θ‖π_ref)**; optimum π* ∝ π_ref·exp(r/β); β is the leash.
- Human preferences enter via **Bradley–Terry**: P(w≻l) = σ(r_w − r_l) → RM for RLHF, or directly into DPO.
- Every proxy reward is gameable — design rewards adversarially and monitor samples, length and KL.

---

## 13. Check your understanding

### Conceptual questions

1. Why is RL useful for LLMs when we already have supervised fine-tuning?
<details><summary>Answer</summary>SFT needs a gold response per prompt and learns to imitate. Many goals (helpfulness, passing tests, compliance) are easier to <em>judge</em> than to <em>write</em>; RL optimises a judge's score on the model's own samples and can express "A is better than B".</details>

2. In the token-level MDP view, what are the state, action and reward at step t?
<details><summary>Answer</summary>State = prompt + tokens generated so far; action = next token y_t; reward = 0 (or −β·per-token log-ratio in PPO-RLHF) for intermediate tokens, and r(x, y) added at the final token.</details>

3. What happens to the optimal policy as β → 0 and β → ∞?
<details><summary>Answer</summary>π* ∝ π_ref·exp(r/β). β → 0: all mass on the highest-reward response (pure reward maximisation, maximal hacking risk). β → ∞: π* = π_ref, nothing changes.</details>

4. Two responses get RM scores 3.0 and 1.0. What is P(first preferred)? What if both scores were shifted by +10?
<details><summary>Answer</summary>σ(2.0) ≈ 0.881. Unchanged after shifting — Bradley–Terry depends only on the difference.</details>

5. Why is best-of-N considered "optimising against the reward" even though no weights change?
<details><summary>Answer</summary>The output distribution is shifted toward high-reward responses (a new, implicit policy) with KL from the base up to log N − (N−1)/N. More N = more optimisation pressure, and it can also over-optimise a bad reward.</details>

### Interview questions

1. Explain why PPO-based RLHF needs a reference model and what goes wrong without it.
<details><summary>Answer</summary>The reference anchors the policy via the KL penalty. Without it, the policy drifts to regions where the learned RM is inaccurate and exploits it (reward hacking): verbosity, repetition, sycophancy, degenerate text, loss of general capabilities (alignment tax). The KL also keeps outputs fluent because the reference is a good language model.</details>

2. How do you compute KL(π_θ‖π_ref) for a generated response in practice, and what are the gotchas?
<details><summary>Answer</summary>Forward both models on prompt+response, log_softmax, gather log-probs of the sampled tokens, sum (log π_θ − log π_ref) over response tokens only. Gotchas: mask prompt/padding, identical tokenizer/chat template, off-by-one shift of logits vs labels, fp16 precision (compute log-softmax in fp32), the k1 estimate can be negative per sample (use k3 or average).</details>

3. Compare a reward model, an LLM judge and a verifiable reward for training a coding assistant.
<details><summary>Answer</summary>Verifiable (unit tests) is cheapest and most trustworthy for correctness, but only covers what tests check and can be gamed by special-casing tests. An RM captures style/readability but needs preference data and is hackable. An LLM judge needs no training and can use rubrics but is expensive, biased (length, position) and noisy. Common practice: verifiable reward for correctness + small judge/RM term for style, with KL.</details>

### Scenario questions

1. Your RLHF'd support bot's average RM score went up 40% but CSAT dropped. Replies are now ~3× longer. Diagnose and fix.
<details><summary>Answer</summary>Reward hacking via the RM's verbosity bias. Fixes: inspect samples; add a length penalty or length-normalised RM; raise β / use adaptive KL with a lower target; retrain the RM with length-controlled pairs (long-but-worse rejected examples); evaluate with length-controlled win-rate and human CSAT, not RM score alone.</details>

2. A fintech team rewards "+1 if the response contains the regulatory disclaimer, −1 if it contains a forbidden phrase". After training, the model refuses 60% of legitimate questions. Why, and what do you change?
<details><summary>Answer</summary>Refusing never triggers the forbidden-phrase penalty and a refusal with a disclaimer still earns +1 — the reward doesn't value helpfulness, so refusing is optimal. Add a helpfulness term (RM or judge rubric "answered the question"), an over-refusal penalty on a set of known-safe prompts, keep the disclaimer as a gate (presence only, not count), and keep β high to stay near the helpful base.</details>

### Practical exercise — design a reward and break it (in class, 5 min)

Task: *"Summarise a customer email into one sentence that names the product and the issue."*
(a) Write a rule-based reward. (b) Describe two ways an optimiser could game it. (c) Patch it.

<details><summary>Model answer</summary>

(a) r = 1[one sentence] + 1[product name from a known catalog appears] + 1[an issue keyword appears] + length-band(8–30 words).

(b) Gaming: (1) list every product name and every issue keyword in one long run-on sentence ("iPhone, Pixel, Galaxy broken, late, refund, charged…"); (2) copy the email's first sentence verbatim — it often contains the product and wins without summarising; (3) a semicolon-joined "single sentence".

(c) Patches: reward the product that *matches* the email's product (extracted label), cap at one product; penalise n-gram overlap > 70% with the source; count clauses / semicolons; add a small judge/RM term for faithfulness; check samples and keep a KL leash. See `examples/reward_functions.py` for building blocks (presence-not-count, length band, repetition penalty).
</details>
