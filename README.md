# Kannada Translation Fine-Tuning Benchmark

## Goal

Compare parameter-efficient fine-tuning methods for **English → Kannada translation** using `Qwen/Qwen3.5-0.8B`.

---

## Setup

* Same model, dataset, and evaluation across all methods — only **method changes**
* 16,702 training pairs / 4,017 validation pairs

---

## Methods

| Method | Rationale |
|--------|-----------|
| **LoRA** | Primary baseline |
| **QLoRA** | Tests quantization impact |
| **Adapters** | Architectural alternative |
| **Prefix Tuning** | No weight modification |

---

## Metric

**chrF** — character-level F-score.

Kannada is agglutinative — words change form heavily based on grammar. chrF handles this better than BLEU, which fails on word-boundary mismatches for the same correct meaning.

---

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
- **4B adapter**: `lora_3/outputs/qwen3.5-4b/adapter_model.safetensors`
- **4B fine-tuned predictions**: `Inference_pipeline_finetuned/predictions_4b.jsonl`
- **HF upload script**: `lora_3/push_to_hf_4b.py`

---

## Question

```text
Which PEFT method best learns English → Kannada translation at ~1.8K pairs?
```