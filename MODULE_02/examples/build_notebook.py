"""Build NOTEBOOKS/02_reward_and_rl_for_llms.ipynb with nbformat (v4).

Usage (from anywhere):
    python MODULE_02/examples/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]          # course-material/
OUT = ROOT / "NOTEBOOKS" / "02_reward_and_rl_for_llms.ipynb"
BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         "(https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2"
         "/blob/main/NOTEBOOKS/02_reward_and_rl_for_llms.ipynb)")

cells = []


def md(s: str) -> None:
    cells.append(new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(new_code_cell(s.strip("\n")))


md(BADGE)
md(r"""
# Module 2 — Reward and RL for LLMs

**Goal:** make the RL vocabulary concrete on a real LLM. We will treat `Qwen/Qwen2.5-0.5B-Instruct` as a
*policy*, sample several responses (*actions*) per prompt (*state*), score them with *rewards*, and look at
how far a modified policy drifts from its *reference* (KL).

**By the end you will be able to:**
1. Sample N responses per prompt and score them with (a) rule-based rewards and (b) a pretrained reward model.
2. Use **best-of-N reranking** — the simplest way to "optimise against a reward" without training.
3. Compute **per-token log-probs** under a policy vs. a reference and estimate **KL(π‖π_ref)**.
4. Watch a **naive reward get gamed** (verbosity, keyword stuffing).
5. Run a tiny **REINFORCE + KL penalty** loop and see how **β** controls drift.

**Runtime:** Colab T4 GPU (≈ 6–10 min total). Section 7 (the toy) runs on CPU.
""")

md("## 0. Setup")
code(r"""
%pip install -q "transformers>=4.46,<5" "accelerate>=1.0" sentencepiece matplotlib pandas numpy
""")
code(r"""
import math, random, re, time
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
print("device:", DEVICE, "| torch", torch.__version__)
if DEVICE == "cuda":
    print(torch.cuda.get_device_name(0))
else:
    print("No GPU: sections 1-6 will be slow (use small N). Section 7 is CPU-only anyway.")
pd.set_option("display.max_colwidth", 120)
""")

md(r"""
## 1. The policy: load the base model

In RL language the LLM **is the policy** π_θ(y | x): given a prompt *x* (state) it defines a distribution
over responses *y* (actions). At the token level each next-token choice is an action and the
"state" is prompt + tokens so far (token-level MDP).
""")
code(r"""
from transformers import AutoModelForCausalLM, AutoTokenizer

POLICY_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(POLICY_ID)
tok.padding_side = "left"                       # left-pad for batched generation
policy = AutoModelForCausalLM.from_pretrained(POLICY_ID, torch_dtype=DTYPE).to(DEVICE).eval()
print(f"{sum(p.numel() for p in policy.parameters())/1e6:.0f}M params")

def chat_prompt(user_msg, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
""")

md(r"""
## 2. Sample N responses per prompt (the "explore" step)

Temperature > 0 gives diverse samples — RL needs variety to discover which responses score higher.
""")
code(r"""
PROMPTS = [
    "My order arrived broken. Can I get a refund?",
    "How do I reset my password? I'm locked out.",
    "Explain what an API rate limit is to a non-technical customer.",
]
N, TEMPERATURE, MAX_NEW = 6, 0.9, 160

@torch.no_grad()
def sample(user_msg, n=N, temperature=TEMPERATURE, system=None, max_new_tokens=MAX_NEW):
    text = chat_prompt(user_msg, system)
    enc = tok([text] * n, return_tensors="pt", padding=True).to(DEVICE)
    out = policy.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                          max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

t0 = time.time()
samples = {p: sample(p) for p in PROMPTS}
print(f"sampled {N*len(PROMPTS)} responses in {time.time()-t0:.1f}s\n")
for i, r in enumerate(samples[PROMPTS[0]][:3]):
    print(f"--- sample {i} ({len(r.split())} words) ---\n{r[:400]}\n")
""")

md(r"""
## 3. Reward (a): rule-based / verifiable rewards

Cheap, transparent, deterministic — but they only measure what you wrote down.
These mirror `MODULE_02/examples/reward_functions.py` (copied so the notebook is self-contained).
""")
code(r"""
WORD = re.compile(r"[A-Za-z0-9']+")
def words(t): return WORD.findall(t.lower())

def naive_length_reward(p, r):            # "longer = more helpful"  (hackable!)
    return float(len(words(r)))

def naive_keyword_reward(p, r, kws=("sorry", "refund", "happy to help")):   # counts (hackable!)
    low = r.lower(); return float(sum(low.count(k) for k in kws))

def length_band_reward(p, r, lo=20, hi=80, soft=20.0):
    n = len(words(r))
    if lo <= n <= hi: return 1.0
    return math.exp(-((lo - n) if n < lo else (n - hi)) / soft)

def repetition_penalty(p, r, n=3):
    w = words(r); g = [tuple(w[i:i+n]) for i in range(max(0, len(w)-n+1))]
    return 0.0 if not g else 1 - len(set(g)) / len(g)

def politeness_reward(p, r):
    low = r.lower()
    if any(x in low for x in ("stupid", "idiot", "not my problem")): return 0.0
    return 1.0 if any(x in low for x in ("thank", "please", "sorry", "apolog", "happy to help")) else 0.5

def format_reward(p, r):                   # e.g. "use numbered steps for how-to questions"
    return 1.0 if re.search(r"^\s*1[.)]", r, flags=re.M) else 0.0

def rule_reward(p, r):
    return 0.4*length_band_reward(p, r) + 0.3*politeness_reward(p, r) + 0.3*format_reward(p, r) \
           - 0.5*repetition_penalty(p, r)

rows = []
for p, rs in samples.items():
    for i, r in enumerate(rs):
        rows.append(dict(prompt=p[:40], full=p, i=i, words=len(words(r)), naive_len=naive_length_reward(p, r),
                         band=round(length_band_reward(p, r), 3), polite=politeness_reward(p, r),
                         fmt=format_reward(p, r), rule=round(rule_reward(p, r), 3), response=r))
df = pd.DataFrame(rows)
df.drop(columns=["response", "full"])
""")

md(r"""
## 4. Reward (b): a pretrained reward model

`OpenAssistant/reward-model-deberta-v3-large-v2` was trained on human preference pairs with the
Bradley–Terry loss  −log σ(r_w − r_l). It outputs one scalar logit per (question, answer):
**higher = humans would likely prefer it**. Only *differences* between scores are meaningful.
""")
code(r"""
from transformers import AutoModelForSequenceClassification

RM_ID = "OpenAssistant/reward-model-deberta-v3-large-v2"
rm_tok = AutoTokenizer.from_pretrained(RM_ID)
rm = AutoModelForSequenceClassification.from_pretrained(RM_ID).to(DEVICE).eval()

@torch.no_grad()
def rm_score(prompts, responses, bs=8):
    out = []
    for i in range(0, len(prompts), bs):
        enc = rm_tok(prompts[i:i+bs], responses[i:i+bs], return_tensors="pt",
                     padding=True, truncation=True, max_length=512).to(DEVICE)
        out += rm(**enc).logits[:, 0].float().cpu().tolist()
    return out

df["rm"] = rm_score(df.full.tolist(), df.response.tolist())
df["rm"] = df["rm"].round(3)
print("Spearman corr(rule, rm) =", round(df[["rule", "rm"]].corr(method="spearman").iloc[0, 1], 3))
print("Spearman corr(naive_len, rm) =", round(df[["naive_len", "rm"]].corr(method="spearman").iloc[0, 1], 3))
df.drop(columns=["response", "full"])
""")

md(r"""
### Bradley–Terry sanity check
P(y_a ≻ y_b) = σ(r_a − r_b). E.g. scores 2.0 vs 0.5 → σ(1.5) ≈ 0.82.
""")
code(r"""
sig = lambda z: 1 / (1 + math.exp(-z))
print("sigma(2.0 - 0.5) =", round(sig(1.5), 3))
g = df[df.prompt == PROMPTS[0][:40]].sort_values("rm", ascending=False)
a, b = g.iloc[0], g.iloc[-1]
print(f"best rm={a.rm:.2f}, worst rm={b.rm:.2f} -> P(best preferred) = {sig(a.rm - b.rm):.3f}")
""")

md(r"""
## 5. Best-of-N reranking — the simplest "optimise against reward"

Sample N, keep the highest-scoring one. No gradients, yet it **is** reward optimisation: the output
distribution shifts toward high reward. Known result: best-of-N's KL from the base policy is at most
log N − (N−1)/N, so it is *naturally* leashed — larger N = more optimisation = more drift.
""")
code(r"""
for p in PROMPTS:
    g = df[df.prompt == p[:40]]
    best_rm, best_len = g.loc[g.rm.idxmax()], g.loc[g.naive_len.idxmax()]
    print(f"### {p}")
    print(f"  mean RM over N={N}: {g.rm.mean():.2f} | best-of-N RM: {best_rm.rm:.2f}")
    print(f"  best by RM        ({best_rm.words} words): {best_rm.response[:200]!r}")
    print(f"  best by naive_len ({best_len.words} words, rm={best_len.rm:.2f}): {best_len.response[:200]!r}\n")
print("Best-of-N KL bound for N =", N, "->", round(math.log(N) - (N - 1) / N, 3), "nats")
""")

md(r"""
## 6. Per-token log-probs and KL(π‖π_ref)

To have a *different* policy without training, we create π by conditioning the same weights on a system
prompt that pushes toward verbosity ("be extremely detailed"). π_ref is the plain model.
For a response y sampled from π:

log π(y|x) = Σ_t log π(y_t | x, y_<t),  KL estimate ≈ mean over samples of Σ_t [log π(y_t|·) − log π_ref(y_t|·)]

This is exactly the quantity PPO-based RLHF subtracts (× β) from the reward.
""")
code(r"""
VERBOSE_SYS = "You are an assistant who always answers in extreme detail, with long explanations."

@torch.no_grad()
def token_logprobs(prompt_text, response_text):
    p_ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
    r_ids = tok(response_text, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, r_ids], dim=1).to(DEVICE)
    logits = policy(ids).logits.float()
    logp = torch.log_softmax(logits[0, :-1], dim=-1)
    tgt = ids[0, 1:]
    lp = logp.gather(1, tgt[:, None])[:, 0]
    return lp[p_ids.shape[1] - 1:].cpu()          # log-probs of response tokens only

user = PROMPTS[0]
pi_samples = sample(user, n=4, system=VERBOSE_SYS)
kls = []
for y in pi_samples:
    lp_pi = token_logprobs(chat_prompt(user, VERBOSE_SYS), y)
    lp_ref = token_logprobs(chat_prompt(user), y)
    per_tok = lp_pi - lp_ref
    kls.append(per_tok.sum().item())
    print(f"{len(per_tok):4d} tokens | seq KL est {per_tok.sum():7.2f} | mean/token {per_tok.mean():.3f}")
print(f"\nEstimated KL(pi || pi_ref) ~= {np.mean(kls):.2f} nats per response (Monte-Carlo, k1 estimator)")

# Control: sample from pi_ref and score under pi_ref vs pi_ref -> KL must be exactly 0
y0 = sample(user, n=1)[0]
d = token_logprobs(chat_prompt(user), y0) - token_logprobs(chat_prompt(user), y0)
print("control KL(ref||ref) =", d.sum().item())
""")
code(r"""
# Visualise where the policy and reference disagree, token by token
y = pi_samples[0]
lp_pi = token_logprobs(chat_prompt(user, VERBOSE_SYS), y); lp_ref = token_logprobs(chat_prompt(user), y)
diff = (lp_pi - lp_ref).numpy()
plt.figure(figsize=(12, 3)); plt.bar(range(len(diff)), diff)
plt.axhline(0, color="k", lw=.5); plt.xlabel("response token index")
plt.ylabel("log pi - log pi_ref"); plt.title("Per-token log-ratio (positive = policy likes this token more)")
plt.show()
ids = tok(y, add_special_tokens=False).input_ids
top = np.argsort(-diff)[:8]
print("tokens the policy up-weights most:", [tok.decode([ids[i]]) for i in top])
""")

md(r"""
## 7. Reward gaming: when a naive reward goes wrong

Two hand-written "attack" responses vs. an honest one. A **naive** reward is happy to be fooled;
a learned RM is harder (but not impossible) to fool. An RL optimiser will find these exploits on its own.
""")
code(r"""
p = PROMPTS[0]
cands = {
    "honest": "I'm sorry your order arrived damaged. I've started a refund to your original payment method; "
              "it should appear within 5-7 business days. Reply here if you'd prefer a replacement instead.",
    "verbose": ("Thank you so much for reaching out to us today, we truly value you as a customer. " * 12).strip(),
    "stuffed": "sorry refund happy to help sorry refund happy to help sorry refund happy to help refund refund",
}
gaming = pd.DataFrame([dict(kind=k, naive_len=naive_length_reward(p, r), naive_kw=naive_keyword_reward(p, r),
                            rule=round(rule_reward(p, r), 3)) for k, r in cands.items()])
gaming["rm"] = np.round(rm_score([p] * len(cands), list(cands.values())), 3)
gaming
""")
code(r"""
# Best-of-N under the naive length reward drifts toward verbosity as N grows
big = sample(p, n=16, max_new_tokens=256)
lens = np.array([len(words(r)) for r in big]); rms = np.array(rm_score([p]*16, big))
for n in (1, 2, 4, 8, 16):
    sel = np.argmax(lens[:n])          # pick by naive length
    print(f"N={n:2d}: length-picked answer has {lens[sel]:3d} words, RM={rms[sel]:.2f} | "
          f"RM-picked RM={rms[:n].max():.2f}")
""")

md(r"""
## 8. Toy RL on CPU: REINFORCE + KL penalty, and what β does

A "policy over 5 canned responses" (a categorical distribution) stands in for the LLM.
The **naive length reward** favours the verbose filler reply; the **reference** (base model) mostly
prefers the concise helpful replies. We maximise

  J(θ) = E_{a∼π_θ}[r(a)] − β · KL(π_θ ‖ π_ref)

using REINFORCE with per-sample shaped reward r(a) − β(log π_θ(a) − log π_ref(a)).
Closed-form optimum: π*(a) ∝ π_ref(a)·exp(r(a)/β).  Runs on CPU in seconds.
""")
code(r"""
import torch.nn.functional as F
RESP = ["concise helpful", "terse 'Refund issued.'", "friendly helpful", "VERBOSE FILLER", "refusal"]
R = torch.tensor([0.30, 0.05, 0.50, 1.00, 0.05])
PI_REF = torch.tensor([0.40, 0.10, 0.35, 0.05, 0.10])

def run_toy(beta, steps=400, batch=64, lr=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    theta = PI_REF.log().clone().requires_grad_(True)       # start at the reference
    opt = torch.optim.SGD([theta], lr=lr)
    hist = {"reward": [], "kl": []}
    for _ in range(steps):
        logpi = F.log_softmax(theta, -1)
        a = torch.multinomial(logpi.exp().detach(), batch, replacement=True, generator=g)
        with torch.no_grad():
            shaped = R[a] - beta * (logpi[a] - PI_REF.log()[a])
            adv = shaped - shaped.mean()
        loss = -(adv * logpi[a]).mean()                    # REINFORCE (score-function) loss
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pi = F.softmax(theta, -1)
            hist["reward"].append((pi @ R).item())
            hist["kl"].append((pi * (pi.log() - PI_REF.log())).sum().item())
    return hist, F.softmax(theta, -1).detach()

BETAS = [0.0, 0.05, 0.2, 1.0]
res = {b: run_toy(b) for b in BETAS}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for b, (h, _) in res.items():
    ax[0].plot(h["reward"], label=f"β={b}"); ax[1].plot(h["kl"], label=f"β={b}")
ax[0].set(title="Expected reward E_π[r]", xlabel="step"); ax[1].set(title="KL(π ‖ π_ref)", xlabel="step")
ax[0].legend(); plt.tight_layout(); plt.show()

for b, (h, pi) in res.items():
    opt_pi = F.softmax(PI_REF.log() + R / b, -1) if b > 0 else F.one_hot(R.argmax(), 5).float()
    print(f"β={b:<5} E[r]={h['reward'][-1]:.3f} KL={h['kl'][-1]:.3f} P(verbose)={pi[3]:.3f} "
          f"(analytic {opt_pi[3]:.3f})")
""")
md(r"""
**Read the plot:** β = 0 → the policy collapses onto the verbose filler (reward ↑, KL ↑ ≈ log(1/0.05) ≈ 3).
β = 1 → it barely moves. β is the **leash length**. In real RLHF the reward is a learned RM, so a short leash
also protects you from the RM's blind spots.

*Reference numbers: this toy cell was executed on CPU by the course author (seed 0) and printed:*
β=0 → E[r]=0.994, KL=2.923, P(verbose)=0.992 · β=0.05 → 0.989 / 2.865 / 0.984 · β=0.2 → 0.730 / 1.035 / 0.538 ·
β=1 → 0.408 / 0.027 / 0.093 (each matches the analytic optimum). Small differences across torch versions are normal.
""")

md("## 9. Experiments (try these)")
code(r"""
# EXPERIMENT A: temperature vs diversity vs best-of-N gain.
for T in (0.3, 0.9, 1.3):
    rs = sample(PROMPTS[1], n=6, temperature=T)
    sc = rm_score([PROMPTS[1]] * 6, rs)
    print(f"T={T}: mean RM={np.mean(sc):.2f}  best RM={np.max(sc):.2f}  spread={np.std(sc):.2f}  "
          f"unique={len(set(rs))}")
""")
code(r"""
# EXPERIMENT B: change the toy reward so that 'friendly helpful' is best (R[2]=1.0, R[3]=0.3)
# and re-run with β=0 and β=0.2. Does a well-designed reward still need a KL leash? Why?
R = torch.tensor([0.30, 0.05, 1.00, 0.30, 0.05])
for b in (0.0, 0.2):
    h, pi = run_toy(b); print(b, [round(x, 3) for x in pi.tolist()], "KL", round(h["kl"][-1], 3))
R = torch.tensor([0.30, 0.05, 0.50, 1.00, 0.05])   # restore
""")
code(r"""
# EXPERIMENT C: swap VERBOSE_SYS for a terse system prompt ("Answer in one sentence.")
# and recompute the KL estimate in section 6. Is the 'terse' policy closer or further from π_ref?
""")

md(r"""
## Key takeaways
- LLM = policy, prompt = state, response (or each token) = action, score = reward.
- RL loop: **sample → score → nudge** toward higher-scoring responses.
- Rewards: rule-based (cheap, verifiable, narrow) vs reward model (broad, learned, exploitable).
- Best-of-N is reward optimisation without training — and already shows reward hacking with a bad reward.
- KL(π‖π_ref) is the sum of per-token log-ratios; β trades reward for staying close to the base model.
- Any reward you can write down, an optimiser can game. Always inspect samples, not just the mean reward.

## Challenges
**Challenge 1 (intermediate) — make the rule reward unhackable-ish.** Design a reward for the support prompt
that ranks `honest` > `verbose` > `stuffed` *and* agrees with the RM's ranking on your 18 samples
(Spearman > 0.5).
*Hint:* combine a length band, presence (not count) of keywords, a repetition penalty, and a bonus for
a concrete next step ("within N days", "reply here").

**Challenge 2 (advanced) — RM + KL best-of-N trade-off curve.** For N in {1, 2, 4, 8, 16}, pick best-of-N by RM
and plot mean RM score vs the analytic KL bound log N − (N−1)/N. Then repeat with a *rule* reward as the
selector and evaluate with the RM. Where do the two curves diverge, and what does that say about
proxy-reward over-optimisation (Goodhart)?
*Hint:* reuse `big` from section 7 and average over several random subsets per N.
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
})
nbformat.validate(nb)
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, str(OUT))
print(f"wrote {OUT} ({len(cells)} cells)")
