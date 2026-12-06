# RLHF vs DPO
```mermaid
flowchart TB
  subgraph RLHF
    P1[Preference pairs x, y_w, y_l] --> RM[Train reward model r_phi]
    RM --> PPO[PPO: sample → score → update policy<br/>with KL penalty to reference]
    REF1[Reference policy] --> PPO
  end
  subgraph DPO
    P2[Preference pairs x, y_w, y_l] --> DL[DPO loss on log-prob ratios<br/>policy vs reference]
    REF2[Reference policy] --> DL
  end
```
