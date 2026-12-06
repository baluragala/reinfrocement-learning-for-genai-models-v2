# Base vs LoRA vs RL comparison experiment
```mermaid
flowchart LR
  BASE[Qwen2.5-0.5B-Instruct] --> G0[Generate]
  BASE --> SFT[LoRA-SFT on chosen responses] --> G1[Generate]
  BASE --> DPO[DPO + LoRA on preference pairs] --> G2[Generate]
  EP[eval_prompts.jsonl<br/>identical prompts + decoding] --> G0 & G1 & G2
  G0 & G1 & G2 --> E[Rule checks · LLM-as-judge with position swap · human rubric]
  E --> R[comparison.csv + charts]
```
