# GenAI model lifecycle
```mermaid
flowchart LR
  A[Pretraining<br/>next-token prediction on web-scale text] -->|knowledge| B[Supervised fine-tuning / LoRA<br/>imitate demonstrations]
  B -->|instruction following| C[Preference / RL tuning<br/>RLHF · DPO · GRPO]
  C -->|judgement: which answer is better| D[Deployed assistant]
  D -. feedback, preferences .-> C
```
