# Hyperparameter Reasoning — Qwen3.5-0.8B LoRA Run

This note explains why the completed `Qwen/Qwen3.5-0.8B` LoRA run used the following hyperparameters:

- **LoRA rank**: `16`
- **LoRA alpha**: `16`
- **LoRA dropout**: `0.0`
- **Train batch size**: `64`
- **Eval batch size**: `64`
- **Gradient accumulation**: `2`
- **Effective batch size**: `128`
- **Epochs**: `3`
- **Learning rate**: `2e-4`
- **Warmup ratio**: `0.05`
- **Logging / eval / save steps**: `10 / 100 / 100`
- **MAX_SEQ_LENGTH**: `512`

## Overall objective

The goal was to choose a configuration that was:

- stable for supervised fine-tuning
- efficient on `NVIDIA H100 NVL`
- simple enough to serve as a strong baseline
- strong enough to produce a meaningful gain over zero-shot inference

## LoRA hyperparameters

### LoRA rank = 16

`r=16` is a strong standard LoRA setting.

Why this was chosen:

- it gives the adapter enough capacity to learn a focused task like English → Kannada translation
- it stays parameter-efficient
- it avoids the added cost of larger ranks like `32` unless there is evidence they are needed

For a `0.8B` base model and a narrow task, `16` is a good middle ground between expressiveness and efficiency.

### LoRA alpha = 16

Setting `alpha` equal to `rank` is a common stable default.

Why this was chosen:

- it keeps the LoRA scaling straightforward
- it avoids introducing another variable too early
- it works well as a first benchmark configuration

### LoRA dropout = 0.0

The first run used no LoRA dropout.

Why this was chosen:

- the dataset is reasonably sized for a focused translation task
- zero dropout keeps the baseline simple
- it avoids weakening learning during the initial benchmark run

If regularization becomes necessary later, `0.05` would be a reasonable next experiment.

## Sequence length

### MAX_SEQ_LENGTH = 512

This was chosen based on the dataset and prompt format.

Why this was chosen:

- examples are relatively short
- `512` tokens provides room for system prompt + user prompt + assistant response
- larger sequence lengths would waste memory and compute

This keeps training efficient while still covering the task comfortably.

## Batch sizing and throughput

### Train batch size = 64

This was chosen to better use the H100.

Why this was chosen:

- the `0.8B` model fits comfortably on `80 GB` H100 memory in bf16 LoRA mode
- a larger real batch improves throughput more than relying heavily on gradient accumulation
- it reduces the performance penalty from too many accumulation steps

### Eval batch size = 64

This matches the training-side batching strategy.

Why this was chosen:

- validation can also exploit the H100 memory budget
- larger eval batches reduce evaluation runtime
- it keeps eval overhead manageable

### Gradient accumulation = 2

This was chosen to complement the per-device train batch size.

Why this was chosen:

- it gives an effective batch size of `128`
- it preserves optimization stability without making training too slow
- it is much more hardware-efficient than using a smaller real batch and larger accumulation

### Effective batch size = 128

Computed as:

```text
64 × 2 = 128
```

Why this was chosen:

- large enough for reasonably stable optimization
- not so large that updates become unnecessarily sluggish
- a practical SFT batch size for this dataset and model scale

## Epochs

### Epochs = 3

This was chosen as a strong first training budget.

Why this was chosen:

- `1` or `2` epochs could easily undertrain the adapter
- `5` or `10` epochs were possible, but would be a higher-cost choice without first establishing a baseline
- `3` epochs is often a good starting point for a dataset of this size (`16,702` training examples)

The completed run showed that validation loss improved steadily through epoch 3, which confirms that `3` was a sensible baseline rather than an arbitrary number.

## Learning rate and schedule

### Learning rate = 2e-4

This is a common LoRA fine-tuning learning rate.

Why this was chosen:

- LoRA adapters usually tolerate higher learning rates than full-model fine-tuning
- `2e-4` is aggressive enough to learn quickly
- it remains within a standard stable range for SFT

### Warmup ratio = 0.05

A `5%` warmup was used.

Why this was chosen:

- warmup helps avoid unstable updates early in training
- `0.05` is a common default
- it is simple and reliable for a first run

## Logging, evaluation, and checkpoint cadence

### Logging / eval / save steps = 10 / 100 / 100

These values were chosen to balance observability and efficiency.

#### Logging steps = 10

Why this was chosen:

- frequent enough to monitor loss behavior
- not so frequent that logs become too noisy

#### Eval steps = 100

Why this was chosen:

- enough to see validation progress several times during the run
- not so frequent that evaluation overhead slows training too much

#### Save steps = 100

Why this was chosen:

- aligns checkpoints with evaluation points
- makes it easy to inspect and compare saved states
- keeps storage growth controlled

## Why these values worked well together

This configuration was intended to be a practical, H100-aware LoRA baseline:

- enough LoRA capacity to adapt meaningfully
- enough real batch size to use the GPU properly
- a sequence length that fits the task without waste
- a learning schedule that is standard and stable
- a training budget large enough to learn but not excessive

## Outcome from the completed run

The final `0.8B` LoRA run achieved:

- **Final train loss**: `0.7813`
- **Final eval loss**: `0.8166`
- **Zero-shot chrF2**: `20.57`
- **Fine-tuned chrF2**: `48.15`
- **Absolute improvement**: `+27.58`

These results validate the hyperparameter choices as a strong first baseline.

## If tuning further

The next hyperparameters worth exploring would be:

- **epochs**: allow up to `5` with early stopping
- **learning rate**: compare `1e-4`, `1.5e-4`, `2e-4`
- **LoRA rank**: compare `8`, `16`, `32`
- **dropout**: compare `0.0` vs `0.05`

The current configuration should be treated as a solid baseline rather than the only possible optimum.
