# Inference Pipeline — Zero-Shot EN→KN Translation

## Setup

**GPU:** NVIDIA RTX 5090 (32 GB VRAM, CUDA 12.8 driver)  
**PyTorch:** `2.7.0+cu128` (downgraded from `2.11.0+cu130` which was incompatible with the driver)  
**Framework:** `transformers`, `sacrebleu`

---

## Files

| File | Description |
|---|---|
| `1.ipynb` | Initial exploration — single inference with Qwen3.5-0.8B |
| `2.py` | Batch inference script — Qwen3.5-0.8B on full val set |
| `3.py` | Batch inference script — Qwen3.5-2B on full val set |
| `4.py` | Batch inference script — Qwen3.5-4B on full val set |
| `5.py` | Batch inference script — Qwen3.5-9B on full val set |
| `2_predictions.jsonl` | Predictions from Qwen3.5-0.8B (4017 examples, chrF2=20.57) |
| `3_predictions.jsonl` | Predictions from Qwen3.5-2B (4017 examples, chrF2=34.11) |
| `4_predictions.jsonl` | Predictions from Qwen3.5-4B (4017 examples, chrF2=45.66) |
| `5_predictions.jsonl` | Predictions from Qwen3.5-9B (4017 examples, chrF2=51.45) |

---

## Results

### 1-batch sample (with `enable_thinking=False`)

| Model | Params | Batch size | Examples | chrF2 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | 0.8B | 256 | 256 | 21.30 |
| `Qwen/Qwen3.5-2B` | 2B | 256 | 256 | 33.67 |
| `Qwen/Qwen3.5-4B` | 4B | 128 | 128 | **44.69** |

Strong scaling trend: each model step adds ~11–12 chrF2 points.

### Full val set (4017 examples)

| Model | Params | chrF2 | Δ vs prev |
|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | 0.8B | 20.57 | — |
| `Qwen/Qwen3.5-2B` | 2B | 34.11 | +13.54 |
| `Qwen/Qwen3.5-4B` | 4B | 45.66 | +11.55 |
| `Qwen/Qwen3.5-9B` | 9B | **51.45** | +5.79 |

Scaling gains are diminishing: 0.8B→2B (+13.5), 2B→4B (+11.6), 4B→9B (+5.8). The jump from 4B to 9B is roughly half the previous step — a sign of flattening returns at this task/dataset size.

### Fine-tuned 0.8B (LoRA on H100)

| Model | Method | Hardware | chrF2 | Δ vs zero-shot 0.8B |
|---|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | Zero-shot | RTX 5090 | 20.57 | — |
| `Qwen/Qwen3.5-0.8B` | LoRA fine-tuned | H100 NVL | **48.15** | **+27.58** |

This closes most of the gap to larger zero-shot models: the fine-tuned `0.8B` model substantially outperforms zero-shot `2B` (`34.11`) and lands close to zero-shot `4B` (`45.66`) / `9B` (`51.45`) quality, while using the smallest base model.

Current H100 training environment note: the completed `0.8B` LoRA result above was produced before `Flash Attention 2` was installed, so that run used an `xformers` fallback backend. The H100 environment was then updated with `flash-attn==2.8.3`, and the completed `Qwen/Qwen3.5-4B` LoRA run below used `Flash Attention 2` successfully.

### Fine-tuned 4B (LoRA on H100)

| Model | Method | Hardware | chrF2 | Δ vs zero-shot 4B |
|---|---|---|---|---|
| `Qwen/Qwen3.5-4B` | Zero-shot | RTX 5090 | 45.66 | — |
| `Qwen/Qwen3.5-4B` | LoRA fine-tuned | H100 NVL | **60.20** | **+14.54** |

The fine-tuned `4B` adapter becomes the strongest model in this benchmark so far: it beats the fine-tuned `0.8B` result by `+12.05 chrF2` and also surpasses zero-shot `9B` by `+8.75 chrF2`.

---

## Key Findings & Fixes

### 1. PyTorch / CUDA version mismatch
The default `torch>=2.11.0` resolves to `2.11.0+cu130` which requires CUDA 13.0 driver support. The RTX 5090 driver only supports CUDA 12.8, causing `cuda.is_available()` to return `False`.

**Fix:** Install from the cu128 index:
```bash
uv pip install --reinstall "torch==2.7.0" --index-url https://download.pytorch.org/whl/cu128
```

### 2. Slow inference on Qwen3.5-0.8B
Qwen3.5 uses a **recurrent linear attention (delta-rule)** kernel that is inherently sequential — generation time scales linearly with sequence length and does not benefit from standard CUDA attention kernels.

**Mitigation:** Use `bfloat16` (better throughput on Blackwell), increase batch size, reduce `MAX_NEW_TOKENS`.

Observed throughput: ~23s per batch of 256 sequences (128 max new tokens).

### 3. Decoding bug with left-padded batches
Using `attention_mask[i].sum()` to find the input length is incorrect for left-padded batches — it counts non-pad tokens but the padded input tensor is the same length for all sequences. The generated output tensor is `[padded_input_len + new_tokens]`, so the correct slice is:

```python
prompt_len = enc["input_ids"].shape[1]
decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
```

### 4. Few-shot examples must use chat turns, not system prompt text
Embedding few-shot examples as raw text in the system prompt causes the model to echo them at generation time. The correct approach for chat models:

```python
FEW_SHOT = [
    {"role": "user",      "content": "Translate to Kannada: <example_en>"},
    {"role": "assistant", "content": "<example_kn>"},
    ...
]
messages = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT, {"role": "user", "content": query}]
```

### 5. Qwen3.5 thinking tokens
Qwen3.5 is a thinking model. Smaller models (0.8B, 2B) emit short `<think>...</think>` blocks; larger models (4B+) emit much longer `Thinking Process:` blocks that can consume the entire `MAX_NEW_TOKENS` budget before producing any translation.

**Fix:** Disable thinking mode via the chat template rather than stripping post-hoc:

```python
tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
```

This inserts a `<think></think>` empty block in the prompt, signalling the model to skip reasoning and respond directly.

---

## Inference Config (current)

```python
BATCH_SIZE     = 256
MAX_NEW_TOKENS = 128
MAX_BATCHES    = 1      # set to None or remove break to run full val set
dtype          = torch.bfloat16
truncation_side = "left"
padding_side    = "left"
```

---

## Research Plan

### Scaling × Fine-tuning Matrix

| Model | Params | Min VRAM | Hardware | Zero-shot chrF2 | Fine-tuned chrF2 |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.8B | ~2 GB | RTX 5090 / H100 | 20.57 ✅ | 48.15 ✅ |
| Qwen3.5-2B | 2B | ~5 GB | RTX 5090 | 34.11 ✅ | — |
| Qwen3.5-4B | 4B | ~9 GB | RTX 5090 / H100 | 45.66 ✅ | 60.20 ✅ |
| Qwen3.5-9B | 9B | ~19 GB | RTX 5090 | 51.45 ✅ | — |
| Qwen3.5-27B | 27B | ~55 GB bf16 | H100 80GB | — | — |
| Qwen3.5-35B-A3B | 35B MoE | ~74 GB bf16 LoRA | H100 80GB | — | — |
| Qwen3.5-122B-A10B | 122B MoE | ~200+ GB | Multi-GPU H100 | — | — |

### Next Steps
1. ~~Run 4B and 9B zero-shot on this machine to complete the small-model scaling curve~~ ✅ Done (4B=45.66, 9B=51.45)
2. ~~Fine-tune 0.8B with LoRA (see `../lora_3/train.py`) and fill in fine-tuned column~~ ✅ Done (`48.15 chrF2`, `+27.58` vs zero-shot)
3. ~~Run fresh `Qwen/Qwen3.5-4B` LoRA training on H100 and evaluate the final adapter~~ ✅ Done (`60.20 chrF2`, `+14.54` vs zero-shot 4B, `+8.75` vs zero-shot 9B)
4. Move to H100 for 27B and 35B-A3B experiments
