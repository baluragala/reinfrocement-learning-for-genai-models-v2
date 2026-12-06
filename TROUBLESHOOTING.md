# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch size or sequence length too large for a T4 (15 GB) | Set `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=512`, `gradient_checkpointing=True`. Free GPU memory between models with `del model; gc.collect(); torch.cuda.empty_cache()` |
| `TypeError: __init__() got an unexpected keyword argument 'tokenizer'` | TRL ≥ 0.12 renamed it | Pass `processing_class=tokenizer` |
| `unexpected keyword 'max_seq_length'` in SFTConfig | TRL ≥ 0.16 renamed it | Use `max_length` (both names are handled in the notebooks) |
| `ValueError: ... pad_token` | Model has no pad token | `tokenizer.pad_token = tokenizer.eos_token` |
| Training loss is `nan` | fp16 overflow | Use `bf16=False, fp16=True` on a T4, lower the LR to 5e-6 (DPO) or 1e-4 (LoRA), or use fp32 on CPU |
| DPO `rewards/margins` stays near 0 | LR too low, β too high or too few steps | Raise `learning_rate`, lower `beta` to 0.1, raise `max_steps` |
| DPO accuracy goes to 1.0 fast but outputs get worse | Over-optimisation, or chosen and rejected are trivially separable | Lower the LR, raise β, check data quality (see Module 5) |
| Dataset download fails (404) | Repo is not public yet, or the notebook is opened outside Colab | The notebooks fall back to the local `DATASETS/` path. Clone the repo, or upload the file in the Colab Files panel |
| Hugging Face rate limit or slow download | Anonymous download | `from huggingface_hub import login; login()` with a free read token |
| Mermaid diagrams don't render on GitHub | Syntax error | Paste the diagram into https://mermaid.live to find the error |
| Slides are blank on GitHub Pages | Pages isn't enabled | Settings → Pages → Deploy from branch → `main` / `/docs` |
| `ImportError: bitsandbytes` | Optional dependency | It isn't needed. The notebooks use full-precision LoRA on the 0.5B model |
| Colab disconnects mid-training | Idle timeout | Keep the tab active; outputs/adapters are saved per step under `./outputs` |

**Debugging habit (from the syllabus):** read the *whole* traceback, find the first frame in *your* code, print shapes and dtypes, reproduce on 2 examples, then scale up.
