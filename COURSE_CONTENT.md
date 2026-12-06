# Course Content — Reinforcement Learning for GenAI Models

**Type:** teaching and demonstration session · **Duration:** 2.5 hours (with a 5-minute break) · **Audience:** software, data and ML engineers (intermediate to advanced)

## 1. Introduction and objectives
This session shows how reinforcement learning shapes modern generative AI models. Learners build a conceptual foundation in RL, place it in the model lifecycle, see how rewards guide behaviour, and compare RLHF with DPO. A side-by-side comparison of **base, LoRA-tuned and RL-tuned** outputs shows what RL changes, what it does not, and when it is worth using.

### Learning outcomes (from the syllabus)
By the end of the session, learners will be able to:
1. Explain the core concepts of RL: agent, environment, action, reward and policy. → Module 1
2. Distinguish reinforcement learning from supervised learning. → Module 1
3. Understand where RL fits in the lifecycle of a generative AI model. → Module 1
4. Explain reward, and how human preference is used as the reward signal. → Module 2
5. Describe how RLHF and DPO differ at an intuitive level. → Module 3
6. Compare the outputs of base, LoRA-tuned and RL-tuned models. → Module 4
7. Identify what RL changes in model behaviour compared with LoRA fine-tuning. → Module 4
8. Recognise risks such as reward hacking, sycophancy and over-optimisation. → Module 5
9. Decide when RL is justified over prompting or LoRA fine-tuning. → Module 5

## 2. Prerequisites and technology stack
- You can write Python for LLM apps (transformers / chat templates).
- You understand the LLM lifecycle conceptually: pretraining, SFT and alignment.
- You know the basics of LoRA.
- Stack: see [README](README.md#technology-stack) and [requirements.txt](requirements.txt).

## 3. Course architecture
```mermaid
flowchart LR
  M1[Module 1<br/>RL fundamentals + lifecycle<br/>40m] --> M2[Module 2<br/>Reward & RL for LLMs<br/>30m]
  M2 --> BR((5m break))
  BR --> M3[Module 3<br/>RLHF & DPO<br/>30m]
  M3 --> M4[Module 4<br/>Base vs LoRA vs RL<br/>30m]
  M4 --> M5[Module 5<br/>Risks, decision, Q&A<br/>15m]
  M3 -. trained adapters .-> M4
  M4 -. findings .-> M5
  M5 --> P[Capstone project<br/>take-home]
```

| Section (syllabus) | Teaching content | Lab | Notebook |
|---|---|---|---|
| 1. RL fundamentals and the GenAI model lifecycle | [concepts](MODULE_01/concepts.md) | [lab01](MODULE_01/labs/lab01.md) | `NOTEBOOKS/01_rl_fundamentals.ipynb` |
| 2. Reward and RL for LLMs | [concepts](MODULE_02/concepts.md) | [lab02](MODULE_02/labs/lab02.md) | `NOTEBOOKS/02_reward_and_rl_for_llms.ipynb` |
| 3. Preference-based RL: RLHF and DPO | [concepts](MODULE_03/concepts.md) | [lab03](MODULE_03/labs/lab03.md) | `NOTEBOOKS/03_rlhf_and_dpo.ipynb` |
| 4. Comparing base, LoRA and RL-tuned outputs | [concepts](MODULE_04/concepts.md) | [lab04](MODULE_04/labs/lab04.md) | `NOTEBOOKS/04_compare_base_lora_rl.ipynb` |
| 5. Risks, conclusion and Q&A | [concepts](MODULE_05/concepts.md) | [lab05](MODULE_05/labs/lab05.md) | `NOTEBOOKS/05_risks_reward_hacking_sycophancy.ipynb` |
| Capstone (additional material) | [PROJECT](PROJECT/README.md) | – | `NOTEBOOKS/06_capstone_support_assistant_alignment.ipynb` |

> **Scope note.** The syllabus asks the instructor to teach training methods *as intuition only, without derivations or code walkthroughs*. The equations, code and labs in this repo are **additional depth** for learners and for instructor preparation. In class, use the slides and the pre-run notebook outputs.

## 4. Instructor run-sheet
| Clock | Activity |
|---|---|
| 0:00–0:40 | Section 1: slides. Do the "identify agent/env/reward" exercise (5 min) and the reward-gaming demo from notebook 01 (pre-run) |
| 0:40–1:10 | Section 2: reward-scoring demo (best-of-N), the KL leash, and the "design a reward and break it" pair exercise |
| 1:10–1:15 | Break |
| 1:15–1:45 | Section 3: RLHF pipeline, DPO, the comparison table, and the data-quality discussion |
| 1:45–2:15 | Section 4: "Predict before reveal" polls on pre-run outputs from notebook 04, evaluation and judge bias |
| 2:15–2:30 | Section 5: risks, the decision flowchart, recap and Q&A |

## 5. Comprehensive revision notes
**RL basics.** An *agent* observes a *state* and takes an *action* in an *environment*. It receives a *reward* and updates its *policy* π(a|s). The goal is to maximise the expected *discounted return* G_t = Σ γ^k r_{t+k+1}, not just the immediate reward. *Exploration* means trying new actions to learn; *exploitation* means using the best-known action. ε-greedy is the simplest way to balance the two.

**RL vs supervised learning.** Supervised learning learns from labelled targets: "the correct answer is y". RL learns from evaluative feedback: "that answer scored 0.7". RL can learn to *rank* good vs better answers. It needs no single correct answer, but it is noisier and can exploit flaws in the reward.

**Lifecycle.** Pretraining gives *knowledge*. SFT/LoRA gives *instruction following* and format, by imitating demonstrations. RL/preference tuning gives *judgement*: preferring the better of several plausible answers (helpfulness, tone, refusals).

**RL for LLMs.** Policy = the model. State = the prompt plus the tokens generated so far. Action = the next token, or the whole response. Reward = a score from a reward model, rule, judge or human. The loop: sample, score, nudge. The objective is max E[r(x,y)] − β·KL(π_θ‖π_ref). The KL "leash" prevents reward hacking, keeps the model fluent, and preserves pretrained knowledge.

**Human preference as reward.** Humans compare two responses more reliably than they assign absolute scores. The Bradley–Terry model is P(y_w ≻ y_l) = σ(r(y_w) − r(y_l)).

**RLHF.** (1) Collect preference pairs. (2) Train a reward model with the pairwise loss. (3) Optimise the policy with PPO against the reward model, using a KL penalty. Four models sit in memory (policy, reference, reward and value). This is powerful and controllable, but expensive and unstable.

**DPO.** Optimises the policy directly on preference pairs, with no reward model and no sampling loop. The loss is −log σ(β[Δ log-ratio(chosen) − Δ log-ratio(rejected)]). It is cheaper and more stable, but works offline (it can't explore) and is sensitive to data quality.

**What RL changes.** Preferences and behaviour: tone, length, refusals, helpfulness. RL does **not** add new knowledge, because it only reweights behaviours the base model can already produce.

**LoRA vs RL.** LoRA-SFT teaches style, format and domain patterns from demonstrations. RL/DPO teaches *which* of the model's possible outputs to prefer. Side effects of RL include verbosity, sycophancy and over-refusal.

**Evaluation.** Rule-based checks are cheap, precise and narrow. LLM-as-judge scales, but has position, verbosity and self-preference biases, so swap positions and calibrate it against humans. Human review is the gold standard, but slow.

**Risks.** Reward hacking, sycophancy, over-refusal and over-optimisation (Goodhart's law: the proxy reward keeps rising while true quality falls). Benchmark gains may not transfer to your domain.

**When to use RL.** Try prompting first, then LoRA-SFT. Reach for RL only when you have a reliable reward or preference signal, enough comparison data, budget for training and evaluation, and capacity to maintain it. Often the best option is to *use an already RL-tuned model through an API*.

## 6. Technical glossary
| Term | Definition |
|---|---|
| Agent | The learner or decision maker (in LLMs, the model) |
| Environment | Everything the agent interacts with; returns states and rewards |
| State (s) | The agent's observation of the situation (prompt plus generated tokens) |
| Action (a) | A choice the agent makes (next token or full response) |
| Reward (r) | A scalar feedback signal |
| Policy π(a\|s) | A mapping from states to an action distribution (the LLM itself) |
| Return G_t | The discounted sum of future rewards |
| Discount factor γ | Weight on future rewards, between 0 and 1 |
| Value function V(s) | The expected return from state s |
| Q-function Q(s,a) | The expected return after taking a in s |
| Advantage A(s,a) | Q(s,a) − V(s): how much better an action is than average |
| ε-greedy | Explore with probability ε, otherwise exploit |
| Reward model | A network that predicts a scalar preference score for (prompt, response) |
| Bradley–Terry | A pairwise preference probability model: σ(r_w − r_l) |
| RLHF | Reinforcement Learning from Human Feedback |
| RLAIF | RL from AI feedback (an AI judge supplies the preferences) |
| PPO | Proximal Policy Optimization: clipped policy-gradient updates |
| GRPO | Group Relative Policy Optimization: PPO without a value network, using a group-normalised advantage |
| DPO | Direct Preference Optimization: a closed-form loss on preference pairs |
| KL divergence | A measure of how far the policy has drifted from the reference model |
| β (beta) | The strength of the KL constraint, or the DPO temperature |
| Reference model π_ref | A frozen copy of the starting (SFT) model |
| LoRA | Low-Rank Adaptation: trains small rank-r matrices added to the frozen weights |
| Reward hacking | Exploiting reward flaws to score high without doing the task |
| Sycophancy | Agreeing with the user rather than being correct |
| Over-refusal | Refusing benign requests |
| Over-optimisation | Pushing a proxy reward past the point where true quality improves |
| LLM-as-judge | Using an LLM to grade outputs |
| Position bias | A judge's preference for the first (or second) answer shown |

## 7. Assessment and assignments
- [Assignments](ASSIGNMENTS/README.md) · [Final assessment with answers](ASSIGNMENTS/final_assessment.md) · [Interview questions](ASSIGNMENTS/interview_questions.md)
- [Evaluation toolkit](EVALUATION/README.md)

## 8. References and further learning
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), free online: http://incompleteideas.net/book/the-book-2nd.html
- Christiano et al. 2017, *Deep RL from Human Preferences*: https://arxiv.org/abs/1706.03741
- Ouyang et al. 2022, *Training language models to follow instructions with human feedback* (InstructGPT): https://arxiv.org/abs/2203.02155
- Schulman et al. 2017, *Proximal Policy Optimization*: https://arxiv.org/abs/1707.06347
- Rafailov et al. 2023, *Direct Preference Optimization*: https://arxiv.org/abs/2305.18290
- Bai et al. 2022, *Constitutional AI: Harmlessness from AI Feedback*: https://arxiv.org/abs/2212.08073
- Gao et al. 2022, *Scaling Laws for Reward Model Overoptimization*: https://arxiv.org/abs/2210.10760
- Sharma et al. 2023, *Towards Understanding Sycophancy in Language Models*: https://arxiv.org/abs/2310.13548
- Shao et al. 2024, *DeepSeekMath* (GRPO): https://arxiv.org/abs/2402.03300
- Zheng et al. 2023, *Judging LLM-as-a-Judge*: https://arxiv.org/abs/2306.05685
- Hugging Face TRL docs: https://huggingface.co/docs/trl
- Hu et al. 2021, *LoRA*: https://arxiv.org/abs/2106.09685
