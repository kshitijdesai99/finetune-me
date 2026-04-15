# LoRA Fine-Tuning — Dry Run

## Setup

- **Model**: `Qwen/Qwen3.5-0.8B`
- **Method**: LoRA via `unsloth`
- **GPU**: `NVIDIA H100 NVL`
- **Precision**: `bfloat16`
- **Backend during completed 0.8B run**: `xformers` fallback (`Flash Attention 2` unavailable at that time)

## Dry Run Config

- **Train samples**: `8`
- **Eval samples**: `4`
- **Batch size**: `1`
- **Gradient accumulation**: `1`
- **Total steps**: `1`
- **Epoch reached**: `0.125`

## Training Stats

- **Train loss**: `1.088`
- **Eval loss**: `1.333`
- **Grad norm**: `6.576`
- **Final reported loss**: `1.0879395008087158`

## Runtime Stats

- **Train runtime**: `32.03s`
- **Train samples/sec**: `0.031`
- **Train steps/sec**: `0.031`
- **Eval runtime**: `9.572s`
- **Eval samples/sec**: `0.418`
- **Eval steps/sec**: `0.104`

## Trainable Parameters

- **Trainable params**: `6,389,760`
- **Total params**: `859,375,680`
- **Trainable percent**: `0.74%`

## Status

Dry run completed successfully. The LoRA training pipeline is runnable and ready for the full fine-tuning run.

## Full Training Run

### Final Config

- **Train examples**: `16,702`
- **Eval examples**: `4,017`
- **Train batch size**: `64`
- **Eval batch size**: `64`
- **Gradient accumulation**: `2`
- **Effective batch size**: `128`
- **Epochs**: `3`
- **Learning rate**: `2e-4`
- **Warmup ratio**: `0.05`
- **Logging / eval / save steps**: `10 / 100 / 100`

### Final Metrics

- **Train loss**: `0.7813`
- **Final eval loss**: `0.8166`
- **Train runtime**: `1172.14s` (~`19m 32s`)
- **Train samples/sec**: `42.747`
- **Train steps/sec**: `0.335`
- **Final eval runtime**: `30.25s`
- **Final eval samples/sec**: `132.796`
- **Final eval steps/sec**: `2.083`

### Eval Loss Progression

- **Step 100**: `0.9809`
- **Step 200**: `0.8636`
- **Step 300**: `0.8260`
- **Step 393**: `0.8166`

### Saved Artifacts

- **Final adapter**: `lora_3/outputs/qwen3.5-0.8b/adapter_model.safetensors`
- **Training log**: `lora_3/outputs/qwen3.5-0.8b/train.log`
- **Trainer state**: `lora_3/outputs/qwen3.5-0.8b/trainer_state.json`
- **Training summary**: `lora_3/outputs/qwen3.5-0.8b/training_summary.json`
- **Checkpoints**: `checkpoint-100`, `checkpoint-200`, `checkpoint-300`, `checkpoint-393`

### Notes

- Training completed successfully on `NVIDIA H100 NVL`.
- Backend remained `xformers` fallback; `Flash Attention 2` was not active for this completed run.
- Loss improved steadily throughout training, with the best recorded eval loss at the final checkpoint.

## Environment Update After 0.8B Run

- **Installed FA2 wheel**: `flash-attn==2.8.3`
- **Matched stack**: `torch==2.10.0`, `CUDA 12.8`, `Python 3.12`
- **Purpose**: enable Flash Attention 2 for subsequent H100 LoRA runs
- **Current 4B training config**: `Qwen/Qwen3.5-4B`, `BATCH_SIZE=64`, `EVAL_BATCH=64`, `GRAD_ACCUM=2`, `NUM_EPOCHS=5`
