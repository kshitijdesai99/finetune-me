# English to Kannada translation

Fine-tuning Qwen3.5-4B on 16,702 English and Kannada sentence pairs raised its character-level F-score (chrF2) from **45.66 to 60.20** on 4,017 validation pairs.

I used Low-Rank Adaptation (LoRA) to train a small set of weights while keeping the base model frozen. The same experiment on the 0.8B model raised its score from 20.57 to 48.15.

Start with the [zero-shot evaluation](Inference_pipeline/README.md) to see how each base model translates the same sentences. The [4B model card](lora_3/hf_model_card_4B.md) covers the trained adapter.

## Current Best Result

Completed LoRA fine-tuning runs for `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B` on the full `16,702 / 4,017` train/val split using `unsloth` on `NVIDIA H100 NVL`.

| Model / Method | Hardware | chrF2 |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` zero-shot | RTX 5090 | `20.57` |
| `Qwen/Qwen3.5-0.8B` + LoRA | H100 NVL | `48.15` |
| `Qwen/Qwen3.5-4B` zero-shot | RTX 5090 | `45.66` |
| `Qwen/Qwen3.5-4B` + LoRA | H100 NVL | `60.20` |
| `Qwen/Qwen3.5-9B` zero-shot | RTX 5090 | `51.45` |

**Current best result:** `Qwen/Qwen3.5-4B + LoRA` at `60.20 chrF2`

**Absolute gains from LoRA:** `+27.58 chrF2` on `0.8B`, `+14.54 chrF2` on `4B`

Training details:

- **Base model**: `Qwen/Qwen3.5-4B`
- **Train batch size**: `128`
- **Eval batch size**: `128`
- **Gradient accumulation**: `2`
- **Effective batch size**: `256`
- **Epochs**: `5`
- **Final train loss**: `0.4130`
- **Best eval loss**: `0.5300` at step `200`
- **Training runtime**: `4660.39s` (~`1h 17m 40s`)
- **Validation chrF2**: `60.20`

Environment notes:

- **Completed 0.8B run backend**: `xformers` fallback
- **Completed 4B run backend**: `Flash Attention 2` active via `flash-attn==2.8.3`
- **Current H100 environment**: `torch==2.10.0`, `CUDA 12.8`, `Python 3.12`, `bfloat16`
- **Best fine-tuned model so far**: `Qwen/Qwen3.5-4B + LoRA`, beating zero-shot `9B` by `+8.75 chrF2`

Artifacts:

- **0.8B training summary**: `lora_3/outputs/qwen3.5-0.8b/training_summary.json`
- **4B training summary**: `lora_3/outputs/qwen3.5-4b/training_summary.json`
- **4B adapter** (generated during training, excluded from Git): `lora_3/outputs/qwen3.5-4b/adapter_model.safetensors`
- **4B fine-tuned predictions**: `Inference_pipeline_finetuned/predictions_4b.jsonl`
- **HF upload script**: `lora_3/push_to_hf_4b.py`
