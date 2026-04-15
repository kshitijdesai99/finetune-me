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

Completed LoRA fine-tuning for `Qwen/Qwen3.5-0.8B` on the full `16,702 / 4,017` train/val split using `unsloth` on `NVIDIA H100 NVL`.

| Model / Method | Hardware | chrF2 |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` zero-shot | RTX 5090 | `20.57` |
| `Qwen/Qwen3.5-0.8B` + LoRA | H100 NVL | `48.15` |

**Absolute gain from LoRA:** `+27.58 chrF2`

Training details:

- **Train batch size**: `64`
- **Eval batch size**: `64`
- **Gradient accumulation**: `2`
- **Effective batch size**: `128`
- **Epochs**: `3`
- **Final train loss**: `0.7813`
- **Final eval loss**: `0.8166`
- **Training runtime**: `19m 32s`

Environment notes:

- **Completed 0.8B run backend**: `xformers` fallback
- **Current H100 environment**: `flash-attn==2.8.3` installed for `torch==2.10.0`, `CUDA 12.8`, `Python 3.12`
- **Next experiment**: fresh `Qwen/Qwen3.5-4B` LoRA run on H100 with `BATCH_SIZE=64`, `EVAL_BATCH=64`, `GRAD_ACCUM=2`

Artifacts:

- **Training summary**: `lora_3/outputs/qwen3.5-0.8b/training_summary.json`
- **Adapter**: `lora_3/outputs/qwen3.5-0.8b/adapter_model.safetensors`
- **Fine-tuned predictions**: `Inference_pipeline_finetuned/predictions.jsonl`

---

## Question

```text
Which PEFT method best learns English → Kannada translation at ~1.8K pairs?
```