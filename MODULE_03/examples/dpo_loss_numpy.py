"""Bradley-Terry and DPO losses computed by hand with NumPy (CPU only, no model).

Run:  python MODULE_03/examples/dpo_loss_numpy.py

Every number is printed so you can follow the arithmetic in concepts.md.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def bradley_terry(r_w, r_l):
    """P(chosen beats rejected) and the reward-model loss -log sigma(r_w - r_l)."""
    p = sigmoid(r_w - r_l)
    return p, -np.log(p)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """DPO loss for one pair. Inputs are sequence log-probs (sum over response tokens)."""
    chosen_logratio = pi_w - ref_w        # how much more the policy likes y_w than the ref does
    rejected_logratio = pi_l - ref_l      # same for y_l
    margin = beta * (chosen_logratio - rejected_logratio)
    loss = -np.log(sigmoid(margin))
    # gradient of the loss w.r.t. the margin's inner term: -beta * sigma(-margin)
    grad_weight = beta * sigmoid(-margin)
    return {
        "chosen_logratio": chosen_logratio,
        "rejected_logratio": rejected_logratio,
        "rewards/chosen": beta * chosen_logratio,      # what TRL logs
        "rewards/rejected": beta * rejected_logratio,
        "rewards/margins": margin,
        "sigma(margin)": sigmoid(margin),
        "loss": loss,
        "grad_weight": grad_weight,
    }


def show(title, d):
    print(f"\n{title}")
    for k, v in d.items():
        print(f"  {k:<20s} {v: .4f}")


def main():
    print("=" * 64)
    print("1) Bradley-Terry: reward model loss")
    print("=" * 64)
    for r_w, r_l in [(2.0, 0.5), (0.5, 0.5), (0.0, 1.5)]:
        p, loss = bradley_terry(r_w, r_l)
        print(f"  r_w={r_w:4.1f} r_l={r_l:4.1f}  P(w>l)=sigma({r_w - r_l:+.1f})={p:.4f}  loss={loss:.4f}")

    print("\n" + "=" * 64)
    print("2) DPO: one pair, beta = 0.1")
    print("=" * 64)
    # Step 0: policy == reference  -> margin 0, loss = log 2
    show("Step 0 (policy == reference)",
         dpo_loss(pi_w=-12.0, pi_l=-15.0, ref_w=-12.0, ref_l=-15.0, beta=0.1))
    # After some training: policy raised chosen by 2 nats, lowered rejected by 3 nats
    show("After training (chosen +2 nats, rejected -3 nats)",
         dpo_loss(pi_w=-10.0, pi_l=-18.0, ref_w=-12.0, ref_l=-15.0, beta=0.1))
    # Wrong direction
    show("Wrong direction (chosen -2, rejected +2)",
         dpo_loss(pi_w=-14.0, pi_l=-13.0, ref_w=-12.0, ref_l=-15.0, beta=0.1))

    print("\n" + "=" * 64)
    print("3) Effect of beta on the SAME log-prob shift (chosen +2, rejected -3)")
    print("=" * 64)
    for beta in [0.01, 0.1, 0.5, 1.0]:
        d = dpo_loss(-10.0, -18.0, -12.0, -15.0, beta)
        print(f"  beta={beta:<5} margin={d['rewards/margins']:.3f}  loss={d['loss']:.4f}  "
              f"grad_weight={d['grad_weight']:.4f}")
    print("  -> larger beta: loss saturates sooner, so the policy stops moving away from")
    print("     the reference earlier (stronger implicit KL leash).")

    print("\n" + "=" * 64)
    print("4) Batch of 4 pairs, beta = 0.1 (what one DPO step averages)")
    print("=" * 64)
    pi_w = np.array([-10.0, -20.0, -8.0, -30.0])
    pi_l = np.array([-18.0, -19.0, -9.0, -25.0])
    ref_w = np.array([-12.0, -20.0, -8.5, -29.0])
    ref_l = np.array([-15.0, -20.0, -9.0, -27.0])
    d = dpo_loss(pi_w, pi_l, ref_w, ref_l, 0.1)
    for k in ["rewards/chosen", "rewards/rejected", "rewards/margins", "loss"]:
        print(f"  {k:<18s} {np.round(d[k], 4)}  mean={d[k].mean():.4f}")
    acc = (d["rewards/margins"] > 0).mean()
    print(f"  rewards/accuracies (fraction with margin > 0) = {acc:.2f}")


if __name__ == "__main__":
    main()
