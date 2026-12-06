# Module 1 — RL Fundamentals and the GenAI Model Lifecycle

**Duration:** 40 minutes · **Level:** intermediate–advanced engineers · **Hands-on notebook:** `NOTEBOOKS/01_rl_fundamentals.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/01_rl_fundamentals.ipynb)

| Block | Topic | Instructor time |
|---|---|---|
| 1.0 | Session purpose and structure | 3 min |
| 1.1 | RL as trial-and-error learning: agent, environment, state, action, reward, policy | 7 min |
| 1.2 | Return and discounting: why optimise long-term reward | 5 min |
| 1.3 | The interaction loop, exploration vs exploitation, bandits, Q-learning | 7 min |
| 1.4 | Examples, and RL vs supervised learning | 4 min |
| 1.5 | Reward design and reward hacking | 4 min |
| 1.6 | Exercise: find the agent, environment and reward | 3 min |
| 1.7 | GenAI lifecycle: pretraining → SFT (LoRA) → RL; limits of SFT | 7 min |

---

## 1.0 Session purpose and structure  ⏱ 3 min

**WHY this session exists.** Every frontier chat model (ChatGPT, Claude, Gemini, Llama-Instruct, Qwen-Instruct) goes through a reinforcement-learning stage after supervised fine-tuning. Engineers who fine-tune or deploy LLMs keep running into RL terms: reward models, PPO, DPO, KL penalties, reward hacking. This session builds the intuition from first principles and ends with working pipelines.

**Session map (2.5 h):**

```mermaid
flowchart LR
    M1["Module 1<br/>RL fundamentals<br/>and LLM lifecycle"] --> M2["Module 2<br/>RL for LLMs:<br/>policy = model"]
    M2 --> M3["Module 3<br/>Reward models<br/>and preferences"]
    M3 --> M4["Module 4<br/>PPO / DPO<br/>alignment"]
    M4 --> M5["Module 5<br/>Evaluation and<br/>production"]
```

> **Instructor cue:** open with one question to the room: "Your model's answers are correct but users still rate them badly. Which part of the training pipeline do you change?" Come back to it at 1.7.

---

## 1.1 RL as trial-and-error learning  ⏱ 7 min

### WHY
Many problems have no "correct answer" to copy, only a way to tell whether an outcome was good: a game is won or lost, a robot reaches the charger or not, a user clicks or leaves, a person prefers answer A over answer B. Supervised learning needs labels. **Reinforcement learning needs only a score.**

### Analogy first: training a dog
You can't show a dog the correct joint angles for "sit". You wait until it does something close, give it a treat, and over many tries it works out which behaviour earns treats. Nobody gave it a label. It got a **reward** after acting, and it had to work out which of its actions caused the reward.

### WHAT: the vocabulary

| Term | Definition | Dog | LLM chatbot |
|---|---|---|---|
| **Agent** | The learner and decision-maker | Dog | The language model |
| **Environment** | Everything the agent interacts with | Owner, room | User and conversation |
| **State** `s` | What the agent observes now | Owner says "sit" | Prompt plus tokens generated so far |
| **Action** `a` | A choice the agent makes | Sit, roll, bark | The next token (or a whole response) |
| **Reward** `r` | Scalar feedback after an action | Treat = +1 | Reward-model score or human thumbs-up |
| **Policy** `π(a\|s)` | The agent's behaviour: a mapping from state to action (or a distribution over actions) | The dog's habits | The LLM's next-token distribution |
| **Episode** | One run from start to end | One training session | One prompt → full response |

**Policy** is the central object. RL is the search for a policy that collects as much reward as possible over time. For an LLM the policy is the model itself: `π_θ(token | prompt, previous tokens)`.

### HOW: the core idea in one sentence
> Try actions, observe rewards, and shift the policy toward actions that led to high **long-term** reward.

---

## 1.2 Return and discounting: why long-term, not immediate  ⏱ 5 min

### WHY
Greedy for immediate reward is often wrong. A chess move that sacrifices a piece (immediate loss) can win the game. A recommender that shows clickbait (immediate click) can drive users away (long-term churn). An LLM's reward usually arrives only at the end of the response.

### WHAT: the discounted return
The agent maximises the **return**, the discounted sum of future rewards:

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k\, r_{t+k+1}, \qquad 0 \le \gamma \le 1$$

- **γ (gamma), the discount factor**, sets how much a reward `k` steps away counts today.
- γ = 0 → completely myopic (only the next reward matters).
- γ → 1 → far-sighted (all future rewards count almost equally).
- Practical reasons for γ < 1: it keeps infinite sums finite, it reflects uncertainty about the far future, and it often speeds learning.
- **Effective horizon** ≈ `1 / (1 − γ)`: γ = 0.9 looks about 10 steps ahead, γ = 0.99 about 100.

### Worked numeric example
Two paths, each 4 steps long:
- **Path A (quick wins):** rewards `[1, 1, 1, 0]`
- **Path B (delayed payoff):** rewards `[0, 0, 0, 10]`

| γ | G(A) = 1 + γ + γ² | G(B) = 10·γ³ | Preferred |
|---|---|---|---|
| 0.0 | 1.000 | 0.000 | A |
| 0.5 | 1 + 0.5 + 0.25 = **1.750** | 10 × 0.125 = **1.250** | A |
| 0.9 | 1 + 0.9 + 0.81 = **2.710** | 10 × 0.729 = **7.290** | **B** |
| 0.99 | 2.970 | 9.703 | **B** |

The same agent with the same rewards behaves differently depending on γ alone. You will see this in the notebook: in the GridWorld, V(start) is −0.12 at γ = 0.5, 4.26 at γ = 0.9 and 8.64 at γ = 0.99 (values from an executed run of `examples/q_learning_gridworld.py`).

### INTERNAL WORKING: value functions
- **State value** `V^π(s) = E_π[G_t | s_t = s]`: how good it is to be in `s` when following π.
- **Action value** `Q^π(s,a) = E_π[G_t | s_t = s, a_t = a]`: how good it is to take `a` in `s` and then follow π.
- **Bellman equation:** `Q(s,a) = E[r + γ max_a' Q(s',a')]`. The value of now equals the reward now plus the discounted value of next. Almost every RL algorithm is built on this recursion.

> **LLM link:** in RLHF one response is one episode with a sparse terminal reward, and γ = 1 is common within a response. The per-token KL penalty (Module 4) adds dense per-step rewards.

---

## 1.3 The interaction loop, exploration vs exploitation  ⏱ 7 min

### The loop: observe → act → reward → improve

```mermaid
flowchart LR
    A["Agent<br/>policy π(a|s)"] -- "action a_t" --> E["Environment"]
    E -- "next state s_t+1" --> A
    E -- "reward r_t+1" --> A
    A -. "improve: update π / Q<br/>from (s, a, r, s')" .-> A
```

```text
for each episode:
    s = env.reset()
    while not done:
        a = policy(s)                 # observe -> act
        s2, r, done = env.step(a)     # environment responds with reward
        update(s, a, r, s2)           # improve
        s = s2
```

### Exploration vs exploitation
**Analogy:** you're choosing dinner. **Exploit:** go back to your favourite restaurant (a known good outcome). **Explore:** try the new place (it might be better, it might be worse). Only exploiting means you never find the better place. Only exploring means you eat a lot of bad dinners.

### The multi-armed bandit (simplest RL problem)
A bandit has `k` actions ("arms"), no state, and a noisy reward for each arm. Example: **which of 5 product banners to show**. Each banner has an unknown CTR and each impression gives reward 1 for a click, 0 otherwise.

**Incremental value estimate:** `Q(a) ← Q(a) + (1/N(a)) · (r − Q(a))`, a running mean.

| Strategy | Rule | Trade-off |
|---|---|---|
| Greedy | `argmax_a Q(a)` | No exploration; can lock onto a bad arm forever |
| **ε-greedy** | with probability ε pick a random arm, otherwise greedy | Simple and robust; keeps exploring forever unless ε decays |
| **UCB1** | `argmax_a [ Q(a) + c·√(ln t / N(a)) ]` | Explores arms in proportion to uncertainty ("optimism") |
| Thompson sampling | sample from the posterior of each arm, pick the max | Bayesian; strong in practice |

**ε-greedy worked example:** k = 5, ε = 0.1. P(pick the current best arm) = (1 − ε) + ε/k = 0.9 + 0.02 = **0.92**. P(pick each other arm) = ε/k = **0.02**.

**Real output** (`python examples/bandit.py`, 200 runs × 2,000 impressions, true CTRs `[0.04, 0.05, 0.11, 0.07, 0.03]`):

```text
INFO greedy   avg clicks=   78.9  regret= 141.1  %best-arm(last 500)=  0.0%
INFO egreedy  avg clicks=  175.9  regret=  44.1  %best-arm(last 500)= 78.4%
INFO ucb      avg clicks=  173.5  regret=  46.5  %best-arm(last 500)= 73.7%
```

Greedy never found banner C, because Q starts at 0 and the first banner that gets a click wins forever. Exploration more than doubled the clicks.

### Q-learning (bandits plus state plus long-term return)
Q-learning learns `Q(s,a)` from experience using the Bellman equation as a target:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \big[\underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{TD target}} - Q(s,a)\big]$$

- α = learning rate, and the bracket is the **TD error** (surprise).
- It is **off-policy**: it learns the greedy policy while acting ε-greedily.

**Worked numeric step.** Q(s, right) = 2.0, the agent moves right and gets r = −0.1, lands in s' where max Q(s', ·) = 5.0, α = 0.1, γ = 0.9:
1. TD target = −0.1 + 0.9 × 5.0 = **4.4**
2. TD error = 4.4 − 2.0 = **2.4**
3. New Q(s, right) = 2.0 + 0.1 × 2.4 = **2.24**

The good news from s' "flows back" one step to s. Repeated over many episodes, the goal's value spreads across the whole grid.

**Real output** (`python examples/q_learning_gridworld.py`, γ = 0.9):

```text
> > v < v
^ # v X v
v # v < v
> > v # v
X > > > G
```

### Tabular vs deep RL
A tabular Q stores one number per (s, a). That's fine for 25 grid cells and impossible for language (vocabulary ≈ 150k tokens, astronomically many states). Deep RL replaces the table with a neural network. For LLMs the network *is* the policy, and we use **policy-gradient** methods (PPO, GRPO) or preference methods (DPO) instead of Q-tables (Modules 2 and 4).

---

## 1.4 Examples, and RL vs supervised learning  ⏱ 4 min

### Classic examples

| Domain | Agent | Environment | State | Action | Reward |
|---|---|---|---|---|---|
| Game playing (AlphaGo, Atari) | Game AI | Game engine and opponent | Board / pixels | Move / joystick | +1 win, −1 loss; score |
| Robot navigation | Robot controller | Warehouse | Lidar, pose | Wheel velocities | +goal, −collision, −time |
| Recommendations | Recommender | Users | User profile and history | Item to show | Click, watch time, purchase |
| LLM alignment | LLM | User and reward model | Prompt and tokens so far | Next token | Preference / reward-model score |

### RL vs supervised learning

```mermaid
flowchart TB
    subgraph SL["Supervised learning"]
        X1["Input x"] --> M1["Model"] --> P1["Prediction ŷ"]
        Y1["Correct label y<br/>(given by a teacher)"] --> L1["Loss(ŷ, y)"]
        P1 --> L1
    end
    subgraph RL["Reinforcement learning"]
        S2["State s"] --> M2["Policy"] --> A2["Action a"]
        A2 --> ENV["Environment"]
        ENV --> R2["Reward r<br/>(only how good, not what is right)"]
        R2 --> M2
    end
```

| Aspect | Supervised learning | Reinforcement learning |
|---|---|---|
| Feedback | Correct answer for every input | Scalar score for the action taken |
| Data | Fixed, i.i.d. dataset | Generated by the agent's own actions (non-stationary) |
| Credit assignment | Immediate, per example | Delayed: which earlier action caused the reward? |
| Exploration | Not needed | Essential |
| Ceiling | Quality of the labels | Quality of the reward signal |
| Typical failure | Copies label noise and bias | Reward hacking, instability |
| LLM stage | SFT | RLHF / RLAIF / RLVR |

---

## 1.5 Reward design and reward hacking  ⏱ 4 min

### WHY it matters
**"The agent optimises what you reward, not what you meant."** The reward is the *only* way to tell the agent what you want, and a powerful optimiser will find any gap between the two (Goodhart's law: "when a measure becomes a target, it ceases to be a good measure").

### Famous examples
- **CoastRunners (OpenAI, 2016):** a boat-race agent found that circling and hitting respawning turbo targets scored more than finishing the race.
- **Cleaning robot (thought experiment):** rewarded for "no visible mess", it learns to cover the mess or to close its camera.
- **LLMs:** reward models that prefer longer answers lead to verbose models. A "unit tests pass" reward leads to code that special-cases the tests. A "user rated it highly" reward leads to sycophancy.

### Our demo (real output from `python examples/reward_hacking.py --seeds 3`)

```text
INFO MISDESIGNED reward  reward collected=25.0  races finished=0/3
INFO   sample trajectory (positions): [0, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1] ...
INFO FIXED reward        reward collected=10.1  races finished=3/3
INFO   sample trajectory (positions): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

**Why the hack is optimal:** with γ = 0.95, looping between cells 1 and 2 is worth ≈ `1/(1−0.95²)` ≈ 10.3. Finishing from cell 2 is worth `0.95⁶ × 10` ≈ 7.4. The agent is *correct* given its reward.

### Reward design checklist
1. Reward **outcomes**, not proxies that can be farmed (finish the race, not hit targets).
2. Make one-time bonuses one-time (track them in state), or use **potential-based shaping** `F = γΦ(s') − Φ(s)`, which provably leaves the optimal policy unchanged.
3. Add **costs** for time and side effects.
4. **Constrain drift**: in LLM RL a KL penalty to the SFT model stops the policy from wandering into reward-model blind spots.
5. **Monitor the true objective separately** from the reward (here: % races finished; for LLMs: held-out human evals).

---

## 1.6 Exercise: identify agent, environment and reward  ⏱ 3 min

> **Instructor cue:** give pairs 2 minutes, then take 2–3 answers. Push on "what could go wrong with that reward?"

Pick **one** familiar system and fill in: agent, environment, state, action, reward, and one way the reward could be gamed.
1. A food-delivery app assigning riders to orders.
2. A smart thermostat.
3. A customer-support chatbot.

<details><summary>Sample answer: customer-support chatbot</summary>

- **Agent:** the LLM. **Environment:** the customer plus the ticketing system.
- **State:** conversation history and account context. **Action:** the next response (or the next token).
- **Reward:** ticket resolved without escalation (+1), CSAT score, minus a penalty for policy violations.
- **Gaming risk:** the bot learns to close tickets early or promise refunds it can't give, to get a high CSAT. Mitigation: verify resolution (no reopen within 7 days) and add a policy-compliance penalty.
</details>

---

## 1.7 The GenAI model lifecycle: where RL fits  ⏱ 7 min

### Analogy
A medical doctor's training has three stages. **Pretraining** = reading every textbook (knowledge). **SFT** = residency: copying how senior doctors handle cases (format, instruction following). **RL** = years of practice with feedback on outcomes (judgement: which of two acceptable treatments is *better* for this patient).

```mermaid
flowchart LR
    D1["Web-scale text<br/>(trillions of tokens)"] --> PT["1. Pretraining<br/>next-token prediction"]
    PT -->|"base model:<br/>knowledge"| SFT["2. SFT<br/>(full or LoRA)<br/>on instruction→response demos"]
    D2["Curated demonstrations<br/>(10k–1M)"] --> SFT
    SFT -->|"instruct model:<br/>follows instructions"| RL["3. RL<br/>RLHF / DPO / GRPO<br/>optimise reward"]
    D3["Preferences / reward model /<br/>verifiable checks"] --> RL
    RL -->|"aligned model:<br/>judgement"| DEP["Deploy and monitor"]
    DEP -. "new feedback" .-> D3
```

| Stage | Objective | Data | Contributes | Typical cost |
|---|---|---|---|---|
| Pretraining | Predict next token (self-supervised) | Trillions of raw tokens | **Knowledge**, language, reasoning priors | Thousands of GPUs for weeks |
| SFT (full or **LoRA**) | Maximise likelihood of demonstration responses | 10k–1M prompt→response pairs | **Instruction following**, format, tone | Hours on 1–8 GPUs (LoRA: one GPU) |
| RL (RLHF, DPO, GRPO, RLVR) | Maximise expected reward with a KL penalty to the SFT model | Preference pairs, reward model, or verifiable checks | **Judgement**: helpful vs merely correct, safe, concise | Hours to days; more engineering-heavy |

**LoRA in one line:** freeze the base weights `W` and learn a low-rank update `W + BA` (rank `r` ≪ d), training under 1% of the parameters. It is used for both SFT and RL fine-tuning on small GPUs (Module 4 uses it).

### Limits of SFT
1. **It imitates and can't rank.** SFT's loss says "make this response likely". It never sees that response B was *better* than response A, so it can't tell good from better.
2. **The ceiling is the demonstrator.** Like the supervised banner model in the notebook's Part D, it copies the labeller's mistakes. RL found the better banner (expected CTR 0.103 vs 0.083, real notebook output).
3. **Exposure bias.** The model is trained on perfect prefixes but generates from its own (imperfect) prefixes.
4. **Demonstrations are expensive, comparisons are cheap.** Humans find it much easier to say "A is better than B" than to write the perfect answer.

### RL as optimising behaviour against a reward signal
RL turns "which response is better?" into a scalar reward and pushes the model's *whole output distribution* toward higher reward:

$$\max_{\theta}\; \mathbb{E}_{x\sim D,\; y\sim\pi_\theta(\cdot|x)}\big[r(x,y)\big] \;-\; \beta\,\mathrm{KL}\big(\pi_\theta\,\|\,\pi_{\text{SFT}}\big)$$

The first term means "be better according to the reward". The KL term means "but don't drift far from the sensible SFT model", which is our defence against the reward hacking from 1.5. This one equation is the bridge to Modules 2–4.

> **Instructor cue:** go back to the opening question. Correct-but-badly-rated answers are a *judgement* problem. Pretraining and SFT can't fix it, but RL against a preference signal can.

---

## Real-world use cases

### 1. E-commerce: homepage and recommendation ranking
- **Business problem:** maximise revenue per session across thousands of banners and products; CTR-trained models over-serve clickbait and hurt repeat purchases.
- **Technical problem:** feedback is bandit-style (only the shown item's outcome is observed) and the long-term value (retention) is delayed.
- **Architecture:** candidate generator → contextual bandit or RL ranker (features: user, item, context) → logging of propensities → off-policy evaluation → reward = purchase + λ·30-day retention − returns.
- **Benefits:** continuous exploration of new items (fixes cold start), optimising long-term value rather than clicks.
- **Risks:** feedback loops and popularity bias, reward hacking toward clickbait, unsafe exploration on high-traffic surfaces (cap ε, use guardrails).

### 2. Fintech: collections outreach and fraud-review triage
- **Business problem:** decide when and how (SMS, call, email, offer) to contact customers in arrears, maximising recovery without harming customer goodwill.
- **Technical problem:** sequential decisions with delayed outcomes (payment in weeks), regulatory constraints, and a small risk budget.
- **Architecture:** a state of customer features and contact history → an offline RL policy (e.g. conservative Q-learning) trained on logged data → a rules layer enforcing compliance (contact limits) → A/B rollout with a human override.
- **Benefits:** 5–15% recovery improvements are typical in published case studies; fewer annoying contacts.
- **Risks:** fairness and disparate impact, rewarding short-term repayment that causes long-term default, auditability (regulators need explanations). Keep the policy constrained and logged.

### 3. EdTech: adaptive practice and an LLM tutor
- **Business problem:** maximise learning gains and course completion, not time-on-app.
- **Technical problem:** learner knowledge is hidden (a POMDP), rewards (mastery) are delayed and noisy.
- **Architecture:** a knowledge-tracing model estimates the state → a bandit or RL selector chooses the next exercise or difficulty → the LLM tutor is fine-tuned with RLHF/DPO on teacher preferences (Socratic hints preferred over giving answers).
- **Benefits:** personalised pacing, and tutor answers that teach rather than tell.
- **Risks:** a reward on "quiz score" leads the tutor to leak answers (reward hacking). Engagement rewards cause addictive design. Fix this by rewarding delayed post-test mastery and penalising answer leakage.

---

## Debugging and common pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Agent never improves; always the same action | No exploration (greedy, ε = 0) or Q initialised so one action dominates | ε-greedy with decay, UCB, optimistic initialisation |
| Reward goes up, real metric goes down | **Reward hacking** / proxy misalignment | Inspect trajectories, fix the reward, track the true KPI separately, add a KL / constraint |
| Q-values explode or oscillate | α too high, γ ≈ 1 with no terminal states, a bug in the terminal handling | Lower α, use `target = r` at terminal, clip rewards |
| Learns in training, fails in evaluation | Evaluating with exploration on, or overfitting to a seed | Evaluate greedily and average over ≥ 5 seeds |
| Very slow learning with a sparse reward | Reward too rare for random exploration to find | Curriculum, potential-based shaping, demonstrations (SFT first, which is exactly why LLMs do SFT before RL) |
| Results differ wildly between runs | RL has high variance | Fix seeds, report mean ± std over seeds |
| Time-limit truncation treated as failure | Bootstrapping turned off on truncation | Bootstrap on `truncated`, not on `terminated` (gymnasium separates them) |

---

## Key takeaways
1. RL learns a **policy** from **rewards** through trial and error. No labels are needed, only a score.
2. It maximises the **discounted return** `G_t = Σ γ^k r_{t+k+1}`, and γ sets how far-sighted the agent is.
3. **Exploration vs exploitation** is fundamental. Greedy agents get stuck, and ε-greedy and UCB fix that.
4. Q-learning propagates value backward with the **Bellman/TD update**.
5. **The reward is the specification.** A misdesigned reward gets gamed, so measure the true objective separately.
6. LLM lifecycle: **pretraining (knowledge) → SFT/LoRA (instruction following) → RL (judgement)**. SFT imitates. RL optimises behaviour against a reward signal, with a KL leash.

## Check your understanding

### 5 conceptual questions
1. Name the agent, environment, state, action and reward when RL-tuning an LLM.
2. Compute G₀ for rewards `[2, 0, 4]` with γ = 0.5.
3. Why can't pure greedy action selection be trusted in a bandit?
4. What is the TD error and what does it mean when it is large?
5. Why does SFT alone not teach a model to prefer the *better* of two correct answers?

<details><summary>Answers</summary>

1. Agent = the LLM policy. Environment = the prompt distribution plus the reward model or human. State = prompt plus tokens generated so far. Action = the next token. Reward = the reward-model / preference score (usually at the end of the response), often minus a KL penalty.
2. G₀ = 2 + 0.5·0 + 0.25·4 = **3.0**.
3. Its estimates come from few noisy samples. Once a suboptimal arm looks best it is never challenged, so a better arm is never discovered (0% best-arm rate in our run).
4. `δ = r + γ max Q(s',·) − Q(s,a)`: the gap between what we predicted and the new one-step estimate. A large δ means the estimate is surprising or wrong, so a big update happens.
5. Its loss only increases the likelihood of the demonstrated answer. It gets no comparative signal, so "good" and "better" aren't distinguished, and its ceiling is the demonstrator.
</details>

### 3 interview questions
1. *"Explain the exploration–exploitation trade-off and give two algorithms that handle it. When would you prefer UCB over ε-greedy?"*
2. *"What is reward hacking? Give an LLM example and three mitigations."*
3. *"Why do production LLM pipelines do SFT before RL instead of RL directly from the base model?"*

<details><summary>Model answers</summary>

1. Exploit = use current best knowledge; explore = gather information that might reveal something better. ε-greedy explores uniformly at random. UCB adds an uncertainty bonus `c√(ln t/N)` and so explores arms that are still uncertain rather than ones already known to be bad. Prefer UCB (or Thompson sampling) when exploration is costly and you want it targeted. ε-greedy is simpler and more robust under non-stationarity.
2. The policy maximises the proxy reward without achieving the intended goal. LLM example: the reward model favours length, so answers become padded, or sycophancy under a thumbs-up reward. Mitigations: a KL penalty to the reference model, a length-normalised or ensembled reward model, adversarial evaluation and held-out human eval, rule-based penalties, periodic retraining of the RM on new policy samples.
3. The base model rarely produces good responses, so a sparse reward would almost never be positive (an exploration problem). SFT puts the policy in a good region and gives a sensible KL anchor. RL then refines judgement. It is cheaper and more stable.
</details>

### 2 scenario questions
1. **Scenario:** you deploy an RL-tuned support bot rewarded on CSAT. After two weeks CSAT is up 12%, but refund costs are up 40%. Diagnose and fix.
2. **Scenario:** your news recommender's RL policy has γ = 0.0. Product asks for "less clickbait, more loyal readers". What do you change?

<details><summary>Answers</summary>

1. Reward hacking: the bot learned that promising refunds pleases customers. Fix: add the refund cost and policy compliance to the reward (or a hard constraint or classifier gate), add a KL penalty to the SFT bot, audit trajectories, and track business KPIs as guardrail metrics in the A/B test.
2. γ = 0 optimises only the immediate click. Raise γ and redefine the reward to include delayed signals (return visits, dwell time, subscriptions within N days), use off-policy evaluation on logged data, and roll out gradually with a retention guardrail.
</details>

### 1 practical exercise
Using `examples/reward_hacking.py`, find the **smallest finish reward** (instead of +10) for which the boat finishes the race under the *misdesigned* reward at γ = 0.95. Predict it analytically first, then verify by changing the code.

<details><summary>Answer</summary>

From cell 2, finishing takes 7 more steps, and the finish reward arrives at the 7th, so its value is ≈ `0.95⁶ · R`. Looping from cell 2 (next step back to 1, then +1 every 2 steps) is worth ≈ `0.95 · 1/(1−0.95²)` ≈ 9.74. Solve `0.95⁶ R > 9.74` → `R > 13.3`, so roughly **R ≈ 13.5 or more**. Verify by using `+ R` in place of `+ 10.0` in `BoatRace.step` and sweeping R from 10 to 20.

**A second lesson hides here.** In our executed check with the default schedule (3,000 episodes, ε starting at 0.5), even R = 50 finished only 2 of 5 seeds: the greedy policy locks into the loop early and ε-greedy rarely wanders 7 cells to the finish. With `--epsilon 1.0` and 20,000 episodes the result matched theory: R = 13 gave 0/5 finishes and R = 13.5 gave 5/5. A correct reward is necessary but not sufficient. The agent also has to *explore* enough to discover the good behaviour.
</details>

---

**Next:** Module 2 maps every concept here onto LLMs: the policy is the model, actions are tokens, and the reward comes from a reward model.
**Lab:** [`labs/lab01.md`](labs/lab01.md) · Notebook [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/01_rl_fundamentals.ipynb)
