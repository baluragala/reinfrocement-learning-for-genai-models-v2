# Lab 02 — Rewards, Best-of-N, KL and Reward Hacking

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/reinfrocement-learning-for-genai-models-v2/blob/main/NOTEBOOKS/02_reward_and_rl_for_llms.ipynb) `NOTEBOOKS/02_reward_and_rl_for_llms.ipynb`

## Objective
Treat `Qwen/Qwen2.5-0.5B-Instruct` as an RL policy: sample responses, score them with rule-based rewards and a
pretrained reward model, rerank with best-of-N, measure KL from a reference, break a naive reward, and see how β
controls drift in a REINFORCE + KL toy.

## Prerequisites
- Module 1 (RL vocabulary: policy, reward, policy gradient) and [Module 2 concepts](../concepts.md).
- A Google account (Colab, free T4 GPU). Python comfort; basic PyTorch.
- Optional local: Python 3.10+ with `numpy` for `examples/kl_toy.py` and `examples/reward_functions.py`.

## Time
~35 min (setup 5 · sections 1–7 ≈ 20 · toy + experiments 10). Challenges are homework.

## Steps

### 1. Open and configure Colab (3 min)
1. Click the Colab badge above.
2. `Runtime → Change runtime type → T4 GPU → Save`.
3. Run the **Setup** cells. Expected: `device: cuda` and `Tesla T4`.

### 2. Load the policy and sample (Sections 1–2, ~4 min incl. download)
Run the cells. You get N = 6 samples for each of 3 support prompts.
**Check:** the 6 samples for the same prompt are different (temperature 0.9). If they're identical, you set `temperature` too low or `do_sample=False`.

### 3. Rule-based rewards (Section 3)
Inspect the table: `naive_len`, `band`, `polite`, `fmt`, `rule`.
**Question to answer:** which sample wins under `naive_len`? Under `rule`? Are they the same?

### 4. Reward model (Section 4, ~2 min download of ~1.7 GB)
The `rm` column is the DeBERTa RM logit. Note the two Spearman correlations printed.
*Illustrative expected output (not from an executed run):* `corr(rule, rm)` weakly positive; `corr(naive_len, rm)` near zero or weak — length alone does not explain human preference.

### 5. Best-of-N (Section 5)
For each prompt compare mean RM vs best-of-N RM, and read the length-picked response.
The printed KL bound for N = 6 is log 6 − 5/6 = **0.959 nats** (this number is exact arithmetic).

### 6. Per-token log-probs and KL (Section 6)
The "policy" is the same model with a verbose system prompt; the reference is the plain model.
*Illustrative expected output (not from an executed run):* a positive KL estimate of several to tens of nats per response, mostly concentrated on a few tokens in the bar plot; `control KL(ref||ref) = 0.0` (this one must be exactly 0).

### 7. Reward gaming (Section 7)
Compare `honest`, `verbose`, `stuffed` across `naive_len`, `naive_kw`, `rule`, `rm`.
*Illustrative expected output (not from an executed run):* naive rewards rank `verbose`/`stuffed` highest; the RM ranks `honest` highest. The rule-reward columns can be verified offline with `examples/reward_functions.py` (that output is real — see below).

### 8. REINFORCE + KL toy (Section 8, CPU, seconds)
Run the cell; you get two plots (reward vs step, KL vs step) for β ∈ {0, 0.05, 0.2, 1}.
Reference numbers (executed on CPU by the course author, torch, seed 0):

```
β=0.0   E[r]=0.994 KL=2.923 P(verbose)=0.992 (analytic 1.000)
β=0.05  E[r]=0.989 KL=2.865 P(verbose)=0.984 (analytic 1.000)
β=0.2   E[r]=0.730 KL=1.035 P(verbose)=0.538 (analytic 0.540)
β=1.0   E[r]=0.408 KL=0.027 P(verbose)=0.093 (analytic 0.093)
```

### Offline / local variant (no GPU)
```bash
cd MODULE_02/examples
python reward_functions.py          # runs 22 doctests + assert tests + prints a reward table
python -m doctest -v reward_functions.py
python kl_toy.py --betas 0 0.05 0.2 1 --plot kl_toy.png   # numpy; plot needs matplotlib
```
Real output of `python reward_functions.py` (executed):
```
doctests: 22 attempted, 0 failed; assert tests: passed
response       naive_length     naive_keyword       length_band  keyword_coverage        politeness    neg_repetition  combined_support
good                   36.0               2.0               1.0               1.0               1.0              -0.0               1.0
terse                   2.0               1.0             0.407               1.0               0.5              -0.0             0.672
verbose               150.0               0.0              0.03               0.0               1.0            -0.966            -0.174
stuffed                75.0              45.0               1.0               1.0               1.0            -0.932             0.534
```

## Validation checklist
- [ ] Samples per prompt are diverse.
- [ ] RM column present; best-of-N RM ≥ mean RM for every prompt (true by construction).
- [ ] `control KL(ref||ref) = 0.0`; policy-vs-ref KL estimate > 0 on average.
- [ ] Naive length reward prefers `verbose`; RM does not.
- [ ] Toy: KL at the end decreases monotonically as β increases; final P(verbose) matches the analytic value within ~0.02.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `CUDA out of memory` | Lower `N`, `MAX_NEW`, or the RM batch size `bs`; restart runtime (`Runtime → Restart`) |
| RM download slow / 429 | Re-run the cell; optionally `huggingface-cli login` with a free token |
| `sentencepiece`/tokenizer error for DeBERTa | Ensure the `%pip` cell ran (it installs `sentencepiece`), then restart the runtime |
| Very slow on CPU | You didn't select T4. Section 8 is fine on CPU; reduce N to 2 elsewhere |
| KL estimate slightly negative for one sample | Normal for the k1 estimator; average over more samples |
| `apply_chat_template` error | Upgrade: `transformers>=4.46,<5` |

## Experiments
1. **Temperature** (Experiment A): how do diversity and best-of-N gain change with T = 0.3 / 0.9 / 1.3?
2. **Fix the reward** (Experiment B): when the reward is aligned with the reference's taste, does β still matter?
3. **Terse system prompt** (Experiment C): is the terse policy closer to π_ref than the verbose one?
4. Change `PI_REF` in the toy so the verbose reply has probability 0.001. What happens to KL at β = 0? (Hint: ln(1/0.001).)

## Challenges
- **Intermediate:** write a rule reward that ranks honest > verbose > stuffed and has Spearman > 0.5 with the RM on your samples. *Hint:* presence-not-count keywords, length band, repetition penalty, bonus for a concrete next step.
- **Advanced:** plot best-of-N RM gain vs the KL bound log N − (N−1)/N for N ∈ {1,2,4,8,16}, once selecting by the RM and once by a rule reward (evaluated by RM). Explain the gap with Goodhart's law. *Hint:* average over random subsets of the 16 samples.
