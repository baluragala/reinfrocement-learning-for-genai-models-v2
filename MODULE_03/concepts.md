# Module 3: Preference-Based RL with RLHF and DPO (30 min)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/03_rlhf_and_dpo.ipynb) Notebook: [`NOTEBOOKS/03_rlhf_and_dpo.ipynb`](../NOTEBOOKS/03_rlhf_and_dpo.ipynb) · Lab: [`labs/lab03.md`](labs/lab03.md) · Hand-computed losses: [`examples/dpo_loss_numpy.py`](examples/dpo_loss_numpy.py)

**Learning objectives.** By the end you can:
1. Walk through the 3 stages of RLHF and name the 4 models in a PPO-based RLHF loop.
2. Explain PPO's clipped ratio, advantage and KL penalty at an intuitive level.
3. Derive what each variable in the DPO loss means and compute it by hand.
4. Choose between RLHF, DPO and newer variants (GRPO, KTO, ORPO, RLAIF) for a given project.
5. Explain how preference data shapes tone, helpfulness and refusals, and why it does not add knowledge.

---

## 1. WHY: the gap SFT leaves

Supervised fine-tuning (SFT) teaches a model to **imitate** demonstrations. But for most assistant
behaviour there is no single right answer. There are better and worse answers:

> Customer: *"This is the third time my order arrived broken. Your company is useless."*
>
> A: "Breakage happens with couriers, not our fault. File a return like everyone else."
> B: "I'm sorry, three damaged deliveries is not acceptable. I've arranged a free replacement..."

Writing the perfect answer for thousands of prompts is expensive. **Saying "B is better than A" is cheap,
fast and consistent.** Preference-based RL turns those cheap comparisons into a training signal.

**Analogy: the restaurant critic.** A chef (the model) cooks two dishes; a critic doesn't write recipes, they
just say which dish is better. Over time the chef learns the critic's taste.
- **RLHF**: first train an *apprentice critic* (reward model) to imitate the real critic, then let the chef
  cook thousands of dishes and get scored by the apprentice (PPO).
- **DPO**: skip the apprentice. The chef studies the critic's past verdicts directly and adjusts.

---

## 2. WHAT: RLHF in three stages

```mermaid
flowchart LR
    subgraph S1["Stage 1: SFT"]
        A[Pretrained LM] -->|demonstrations| B[SFT model]
    end
    subgraph S2["Stage 2: Reward model"]
        B -->|sample 2+ answers per prompt| C[Humans rank: y_w preferred to y_l]
        C --> D["Reward model r_phi(x,y)<br/>Bradley-Terry loss"]
    end
    subgraph S3["Stage 3: RL (PPO)"]
        B --> E[Policy pi_theta]
        B --> F[Frozen reference pi_ref]
        E -->|generate y for prompt x| D
        D -->|"reward r(x,y)"| G["Objective: r - beta * KL(pi_theta || pi_ref)"]
        F --> G
        G -->|PPO update| E
    end
```

| Stage | Input | Output | Loss |
|---|---|---|---|
| 1. SFT | (prompt, good answer) | `pi_SFT` | next-token cross-entropy |
| 2. Reward model | (prompt, chosen, rejected) | `r_phi(x, y)` -> scalar | Bradley-Terry: `-log sigma(r_w - r_l)` |
| 3. RL | prompts only | aligned policy | PPO on `r - beta*KL` |

### 2.1 Stage 2 internals: Bradley-Terry

The reward model is the LM with its vocabulary head replaced by a **single-output linear head** (in HF:
`AutoModelForSequenceClassification(num_labels=1)`; the score is read at the last non-pad token). We assume:

$$P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big),\qquad \sigma(z)=\frac{1}{1+e^{-z}}$$

and minimise the negative log-likelihood:

$$\mathcal{L}_{RM} = -\log \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)$$

**Worked example** (from `dpo_loss_numpy.py`):

| r(chosen) | r(rejected) | difference | P(chosen wins) = sigma(diff) | loss |
|---|---|---|---|---|
| 2.0 | 0.5 | +1.5 | 0.8176 | 0.2014 |
| 0.5 | 0.5 | 0.0 | 0.5000 | 0.6931 (= log 2) |
| 0.0 | 1.5 | -1.5 | 0.1824 | 1.7014 |

Only the **difference** matters, so rewards have no absolute scale (TRL's `center_rewards_coefficient` exists
to keep them near zero). The evaluation metric is **pairwise accuracy**: fraction of held-out pairs where
`r(chosen) > r(rejected)`. Production RMs typically land at 65-75% on real human data, because humans disagree
with each other too.

### 2.2 Stage 3 internals: PPO with four models

```mermaid
flowchart TB
    P["Prompts x"] --> POL["1. Policy pi_theta<br/>(trainable)"]
    POL -->|"response y (rollout)"| RM["3. Reward model r_phi<br/>(frozen)"]
    POL -->|"log pi_theta per token"| KL
    REF["2. Reference pi_ref<br/>(frozen SFT copy)"] -->|"log pi_ref per token"| KL["per-token KL penalty<br/>-beta(log pi_theta - log pi_ref)"]
    RM -->|"score at last token"| R["Total reward per token"]
    KL --> R
    VAL["4. Value model V_psi<br/>(trainable critic)"] -->|"V(s_t) baseline"| ADV["Advantage A_t = (return) - V(s_t)<br/>via GAE"]
    R --> ADV
    ADV --> UPD["Clipped PPO update of policy<br/>+ regression update of value model"]
    UPD --> POL
    UPD --> VAL
```

Three PPO ideas at the intuitive level:

| Idea | Formula (simplified) | Intuition |
|---|---|---|
| **Advantage** | `A_t = R_t - V(s_t)` | "Was this token better or worse than what I *expected* here?" The value model supplies the expectation; subtracting it reduces variance. |
| **Clipped ratio** | `ratio = pi_theta(a|s) / pi_old(a|s)`; objective `min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)`, eps ~ 0.2 | "Change the probability of an action by at most ~20% per update." Prevents one lucky batch from wrecking the policy. |
| **KL penalty** | `reward = r_phi(x,y) - beta * KL(pi_theta || pi_ref)` | A leash to the SFT model. Without it the policy drifts into gibberish that happens to fool the reward model (**reward hacking**). |

**Analogy.** The value model is a teacher's *expected grade*: a B on a hard exam is good news (positive
advantage), a B on an easy one is bad news. The clip is a speed limit. The KL is a rubber band back to who you were.

**Cost:** 4 models in memory (policy + value trainable, reference + reward frozen), plus slow autoregressive
generation inside the training loop. That is why many teams looked for something simpler.

---

## 3. WHAT: DPO, preference learning without a reward model

**Key insight (Rafailov et al., 2023).** The KL-regularised RLHF objective has a closed-form optimal policy:

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{ref}(y|x)\,\exp\!\big(r(x,y)/\beta\big)
\;\;\Longrightarrow\;\; r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta\log Z(x)$$

Plug that reward into Bradley-Terry; the intractable `Z(x)` cancels because both answers share the same prompt.
The **policy itself is the reward model** ("your language model is secretly a reward model"):

$$\boxed{\mathcal{L}_{DPO} = -\log\sigma\Big(\beta\big[(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x)) - (\log\pi_\theta(y_l|x)-\log\pi_{ref}(y_l|x))\big]\Big)}$$

### 3.1 Every variable

| Symbol | Meaning | In our support dataset |
|---|---|---|
| `x` | prompt | "What's the return window for running shoes?" |
| `y_w` | chosen ("winner") response | "You can return them within 30 days of delivery..." |
| `y_l` | rejected ("loser") response | the 90-word marketing-fluff version |
| `pi_theta(y|x)` | probability the **trainable** policy assigns to the whole response = product of token probs; we use the **sum of token log-probs** | e.g. log pi = -10.0 |
| `pi_ref(y|x)` | same under the **frozen** reference (the starting SFT/instruct model) | e.g. log pi_ref = -12.0 |
| `log pi_theta - log pi_ref` | **log-ratio**: how much more the policy likes `y` than the reference does | +2.0 |
| `beta` | strength of the leash to the reference (0.1 typical). Converts log-ratios to *implicit rewards* | 0.1 |
| `sigma` | logistic sigmoid; turns the margin into "probability the policy prefers `y_w`" | |
| `-log` | negative log-likelihood; 0 when the margin is very positive, log 2 at the start | |

### 3.2 Worked numeric example (beta = 0.1)

From `python MODULE_03/examples/dpo_loss_numpy.py` (actual output):

| Situation | log pi(y_w) | log ref(y_w) | log pi(y_l) | log ref(y_l) | rewards/chosen | rewards/rejected | margin | loss |
|---|---|---|---|---|---|---|---|---|
| Step 0: policy = reference | -12 | -12 | -15 | -15 | 0.00 | 0.00 | 0.00 | **0.6931** |
| After training | -10 | -12 | -18 | -15 | +0.20 | -0.30 | +0.50 | **0.4741** |
| Wrong direction | -14 | -12 | -13 | -15 | -0.20 | +0.20 | -0.40 | **0.9130** |

Step-by-step for "After training": chosen log-ratio = -10 - (-12) = +2; rejected log-ratio = -18 - (-15) = -3;
margin = 0.1 x (2 - (-3)) = 0.5; sigma(0.5) = 0.6225; loss = -ln 0.6225 = 0.4741.

Absolute log-probs are irrelevant (the rejected answer starts at -15, lower than the chosen -12, simply because
it is longer); only **changes relative to the reference** matter. This is why DPO is robust to the fact that long
answers always have lower total log-prob.

**Effect of beta on the same shift** (chosen +2, rejected -3):

| beta | margin | loss | gradient weight `beta*sigma(-margin)` |
|---|---|---|---|
| 0.01 | 0.05 | 0.6685 | 0.0049 |
| 0.1 | 0.50 | 0.4741 | 0.0378 |
| 0.5 | 2.50 | 0.0789 | 0.0379 |
| 1.0 | 5.00 | 0.0067 | 0.0067 |

Large beta saturates the loss after a small move, so the policy stays close to the reference (strong leash).
Small beta needs large moves to reduce the loss, so the policy can drift further.

### 3.3 The gradient, intuitively

$$\nabla\mathcal{L}_{DPO} = -\beta\,\sigma(-\text{margin})\,\big[\nabla\log\pi_\theta(y_w|x) - \nabla\log\pi_\theta(y_l|x)\big]$$

Push up the chosen answer, push down the rejected one, **weighted by how wrong the model currently is**.
Pairs already ranked correctly by a big margin contribute almost nothing. A built-in curriculum.

### 3.4 DPO pipeline

```mermaid
flowchart LR
    D[("Preference pairs<br/>(x, y_w, y_l)")] --> T
    M[SFT / Instruct model] --> PT["Policy pi_theta<br/>(+ LoRA adapter, trainable)"]
    M --> PR["Reference pi_ref<br/>(frozen; with LoRA = adapter disabled)"]
    PT --> T["4 forward passes per pair:<br/>log pi(y_w), log pi(y_l), log ref(y_w), log ref(y_l)"]
    PR --> T
    T --> L["L = -log sigma(beta * margin)"]
    L -->|backprop into LoRA only| PT
    PT --> O[Aligned model]
```

No sampling, no reward model, no value model, no RL loop. It looks and trains like supervised fine-tuning.

---

## 4. HOW: code (TRL)

```python
from trl import DPOConfig, DPOTrainer          # trl>=0.12,<0.20
from peft import LoraConfig

cfg = DPOConfig(output_dir="./outputs/dpo-lora", beta=0.1, learning_rate=5e-5,
                max_steps=100, per_device_train_batch_size=4,
                max_length=384, max_prompt_length=192, logging_steps=5, report_to="none")
trainer = DPOTrainer(model=model, ref_model=None,     # None + peft_config -> ref = adapter disabled
                     args=cfg, train_dataset=train_ds, processing_class=tokenizer,
                     peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                                            target_modules=["q_proj","k_proj","v_proj","o_proj"]))
trainer.train()
```

Reward model (RLHF stage 2):

```python
from transformers import AutoModelForSequenceClassification
from trl import RewardConfig, RewardTrainer
rm = AutoModelForSequenceClassification.from_pretrained("Qwen/Qwen2.5-0.5B", num_labels=1)
rm.config.pad_token_id = tok.pad_token_id      # required, or batching fails
RewardTrainer(model=rm, args=RewardConfig(output_dir="rm", max_length=320),
              train_dataset=pairs_tokenized, processing_class=tok,
              peft_config=LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32)).train()
```

### OUTPUT: what you should see

From the hand computation (`dpo_loss_numpy.py`, actual run): loss starts at 0.6931 and falls as margins grow.

In the notebook, TRL logs `rewards/chosen`, `rewards/rejected`, `rewards/margins`, `rewards/accuracies`.
*Illustrative expected output (not from an executed run):*

```
step  loss    rewards/chosen  rewards/rejected  rewards/margins
5     0.68    0.01            -0.02              0.03
50    0.25    0.15            -1.10              1.25
100   0.05    0.10            -2.90              3.00
```

Typical pattern: `rewards/rejected` falls much faster than `rewards/chosen` rises. On our small, clean dataset,
`rewards/accuracies` reaches ~1.0 quickly. Do not read that as "done"; read the generations.

---

## 5. RLHF vs DPO

| Dimension | RLHF (RM + PPO) | DPO |
|---|---|---|
| **Architecture** | 4 models: policy, reference, reward, value | 2 models: policy, reference (reference is free with LoRA) |
| **Mechanism** | Online RL: sample, score with RM, PPO update with KL penalty | Offline classification-style loss on fixed pairs |
| **Data** | Pairs for the RM, then *prompts only* for RL | Pairs only |
| **Performance** | Strong ceiling; explores beyond the dataset; best when the RM generalises | Matches PPO on many chat benchmarks; limited to what the pairs cover (off-policy) |
| **Stability** | Sensitive: reward hacking, KL tuning, value-model collapse, many hyperparameters | Stable; main knobs are beta and learning rate. Can over-optimise (likelihood of chosen also falls) |
| **Scalability** | Generation in the loop is the bottleneck; needs distributed infra (e.g. vLLM rollouts) | Scales like SFT; trivially parallel |
| **Cost** | ~3-4x DPO memory, plus rollout time | ~SFT cost x 2 forward passes |
| **Complexity** | High: many moving parts, harder to debug | Low: one loss, one trainer |
| **Control** | Reusable reward model; can mix rewards (safety + helpfulness) and reweight at RL time | Preferences are "baked in"; changing the mix means re-labelling/retraining |
| **Pros** | On-policy exploration, reusable RM, works with any scalar reward | Simple, cheap, reproducible, no reward hacking of a separate RM |
| **Cons** | Expensive, brittle, reward hacking | Off-policy, sensitive to label noise, needs pairs, can drift in length |
| **When to use** | Large budgets; you need a reusable reward signal; verifiable tasks; iterative online data collection | Most product teams: you have (or can create) preference pairs and want behaviour changes fast |

### Further reading: the rest of the family

| Method | One-line idea | Why you might use it |
|---|---|---|
| **GRPO** (DeepSeekMath, 2024) | PPO without a value model: sample a *group* of answers per prompt, advantage = (reward - group mean)/std | RL on verifiable rewards (math, code, format checks) at lower memory. Part C of the notebook. |
| **KTO** (2024) | Learns from single responses labelled good/bad, using a prospect-theory loss | You have thumbs-up/down logs, not pairs |
| **ORPO** (2024) | Adds an odds-ratio preference term to the SFT loss; no reference model | One stage instead of SFT -> DPO |
| **RLAIF / Constitutional AI** | An AI judge, guided by written principles, produces the preference labels | Scale labelling cheaply; must audit the judge's biases |
| **IPO, SimPO** | DPO variants addressing over-fitting / length bias | When DPO over-optimises or makes answers longer |

---

## 6. Data quality shapes behaviour

The model learns **exactly** the preferences in the data, including the ones you didn't intend.

| What labellers consistently prefer | What the model learns |
|---|---|
| Longer, more detailed answers | Verbosity (length bias is the most common RLHF artefact) |
| Answers that agree with the user | **Sycophancy**: confirms wrong claims |
| Any refusal for anything that looks risky | **Over-refusal**: won't explain how to delete your own account |
| Polite but wrong over blunt but right | Polite hallucinations |
| Inconsistent labels (raters disagree) | Slow, noisy learning; the notebook's "flip 30%" experiment |

Our dataset's `refusal` category deliberately contains *both* directions: refuse harmful (privacy leak, fraud,
account takeover) **and** help with benign requests that sound scary ("kill a stuck process"). Drop the second
half and you train an over-refuser.

Practical rules: write a labelling rubric, measure inter-annotator agreement, include
**contrastive pairs** that isolate one attribute (same content, different tone), balance categories, and audit
a sample of `chosen` answers by hand.

## 7. Behaviour, not knowledge

DPO and PPO **re-weight outputs the model can already produce**. The KL leash (explicit in PPO, implicit in DPO)
keeps the policy close to the reference, and the gradient only moves probability between answers sampled from,
or scored by, the existing distribution. If the base model doesn't know your refund policy, preference tuning
can make it *sound* more confident about a policy it invents. New facts need **pretraining/SFT** or **RAG**
(retrieve the policy at inference time). A good mental model: SFT/RAG decide *what* the model can say;
preference optimisation decides *which* of those things it says, and *how*.

---

## 8. REAL-WORLD use cases

1. **Customer-support assistants (SaaS/e-commerce/fintech).** DPO on pairs mined from agent edits: when a human
   agent rewrites a draft, (draft = rejected, edit = chosen). Shifts tone, brevity and escalation behaviour
   without touching the knowledge base, which stays in RAG.
2. **Chat assistants (InstructGPT, Llama 2-Chat, Claude).** Classic RLHF with separate helpfulness and safety
   reward models; Llama 2 used rejection sampling + PPO, and many open models (Zephyr, Tulu) use DPO.
3. **Code assistants.** Rewards from unit tests and compilers (verifiable) make GRPO/PPO attractive; pairs from
   accepted vs rejected completions feed DPO.
4. **Reasoning models.** DeepSeek-R1-style training uses GRPO with rule-based rewards (answer correctness + format).
5. **Content moderation / safety tuning.** Preference pairs that encode a policy's refusal boundary, with explicit
   over-refusal pairs to keep the model useful.

## 9. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Reward hacking (RLHF) | RM score climbs, human eval falls; outputs become repetitive or oddly short/long | Stronger KL, RM ensembles, refresh RM on policy samples, length penalty |
| Over-optimisation (DPO) | `rewards/chosen` goes strongly negative; outputs degrade | Fewer steps, higher beta, lower LR, add SFT loss term (`rpo_alpha`) |
| Length bias | Answers get longer each round | Length-controlled eval, SimPO/length normalisation, balanced pairs |
| Label noise | Margins grow slowly, held-out accuracy low | Rubrics, agreement checks, drop low-agreement pairs |
| Wrong reference model | DPO from a base model that never saw the chat format | Start DPO from an SFT/instruct model; use the same chat template |
| Pad-token issues | Reward model errors on batch > 1 | `model.config.pad_token_id = tokenizer.pad_token_id` |
| Trusting `rewards/accuracies` | 100% accuracy, bad generations | Always read samples; evaluate on held-out prompts with rules or a judge |

---

## Key takeaways

- RLHF = **preferences -> reward model (Bradley-Terry) -> PPO with KL leash**; 4 models, powerful but expensive and brittle.
- PPO in one breath: advantage = "better than expected?", clip = speed limit, KL = rubber band to the reference.
- DPO turns the same objective into one loss on pairs: the policy's log-ratio vs the reference **is** the reward; beta sets the leash.
- Watch `rewards/margins`, but judge by generations and held-out checks.
- Preference data quality *is* model behaviour: tone, length, sycophancy and refusals all come from labels.
- Preference optimisation changes **behaviour**, not **knowledge**.

## Check your understanding

### 5 conceptual questions

1. Why does the reward model only need to get the *difference* of rewards right?
2. What happens to PPO training if you set the KL coefficient to 0?
3. In the DPO loss, why does the partition function `Z(x)` disappear?
4. At step 0 of DPO, what is the loss and why?
5. Why can't DPO teach the model a new refund policy?

<details><summary>Answers</summary>

1. Bradley-Terry models the probability of a preference as `sigma(r_w - r_l)`; adding a constant to every reward
   leaves all probabilities unchanged, so absolute values are unidentifiable.
2. Nothing keeps the policy near the SFT model; it drifts towards whatever maximises the (imperfect) RM, which
   is reward hacking: degenerate, repetitive or adversarial text with high scores.
3. `Z(x)` depends only on the prompt. Both responses share the prompt, so `beta log Z(x)` appears in both implicit
   rewards and cancels in the difference.
4. `log 2 ~= 0.693`, because the policy equals the reference so both log-ratios are 0, the margin is 0 and `sigma(0)=0.5`.
5. The loss only moves probability between responses the model already assigns probability to, under a leash to
   the reference. Facts not in the model's weights or context can't be created by re-ranking; use SFT or RAG.
</details>

### 3 interview questions

1. "Walk me through the four models in PPO-based RLHF and what each is used for."
2. "DPO's `rewards/accuracies` is 1.0 but generations got worse. What's happening and what do you change?"
3. "When would you still choose PPO/GRPO over DPO in 2026?"

<details><summary>Answers</summary>

1. Policy (trainable, generates), reference (frozen SFT copy, for the KL penalty), reward model (frozen, scores
   full responses), value model (trainable critic, estimates expected return per token to compute advantages with GAE).
2. Over-optimisation: the margin can grow by pushing *both* likelihoods down (rejected faster). Reduce steps/LR,
   raise beta, add an SFT/NLL term on chosen (RPO), check for length drift, evaluate on held-out prompts.
3. When rewards are verifiable (tests, math, format rules) or you need on-policy exploration beyond a fixed
   dataset, or you want a reusable reward signal that can be recombined; GRPO makes this cheaper by dropping the value model.
</details>

### 2 scenario questions

1. Your support bot became noticeably more apologetic and longer after a DPO round on agent-rated pairs. Diagnose.
2. Legal says the bot must refuse to discuss other customers' data, but product says refusals went up 40% on
   harmless questions after your safety DPO run. What do you do?

<details><summary>Answers</summary>

1. Rater bias: agents preferred longer, more apologetic answers (length/empathy bias) and DPO learned it faithfully.
   Audit pairs for length difference between chosen and rejected; add pairs where the concise answer wins;
   track average length as an eval metric; consider length-normalised variants (SimPO) or a length penalty.
2. The safety pairs only taught "refuse". Add contrastive benign pairs where helping is chosen and refusing is
   rejected (like our `refusal` category), evaluate both refusal recall on harmful prompts and false-refusal rate
   on benign ones (`should_refuse: false` prompts in `eval_prompts.jsonl`), and retrain.
</details>

### 1 practical exercise

Using `examples/dpo_loss_numpy.py`, compute the DPO loss for a pair where the policy *raised* both answers:
`log pi(y_w)=-9, log ref(y_w)=-12, log pi(y_l)=-13, log ref(y_l)=-15`, with beta = 0.1 and beta = 0.5.
Is the policy being rewarded? Then run the notebook's "flip 30%" experiment and explain the curve in terms of
this formula.

<details><summary>Answer</summary>

Chosen log-ratio = +3, rejected = +2, margin = beta x 1. beta = 0.1: margin 0.1, loss = -ln sigma(0.1) = 0.6444.
beta = 0.5: margin 0.5, loss = 0.4741. Yes, the loss is below log 2 because the chosen answer rose *more* than
the rejected one; DPO cares about the relative change only. With 30% flipped labels, 30% of pairs push the margin
in the opposite direction, so the average gradient is roughly (0.7 - 0.3) = 0.4 of the clean signal: margins
rise more slowly, and held-out accuracy is lower.
</details>
