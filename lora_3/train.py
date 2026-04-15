import os
import json
from unsloth import FastLanguageModel
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from transformers import EarlyStoppingCallback
from unsloth.chat_templates import train_on_responses_only

# ── config ────────────────────────────────────────────────────────────────────
MODEL_ID       = "Qwen/Qwen3.5-4B"
MAX_SEQ_LENGTH = 512
LORA_R         = 16
LORA_ALPHA     = 16
LORA_DROPOUT   = 0.0

TRAIN_PATH = "/kshitij-exp/finetune-me/dataset/output/train.jsonl"
VAL_PATH   = "/kshitij-exp/finetune-me/dataset/output/val.jsonl"
OUTPUT_DIR = "/kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b"

BATCH_SIZE   = 128
EVAL_BATCH   = 128
GRAD_ACCUM   = 2        # effective batch = 256  (H100 80 GB)
NUM_EPOCHS   = 5
LR           = 2e-4
WARMUP_RATIO = 0.05
LOGGING_STEPS = 10
EVAL_STEPS    = 100
SAVE_STEPS    = 100
EARLY_STOPPING_PATIENCE = 2
EARLY_STOPPING_THRESHOLD = 0.0

SYSTEM_PROMPT = (
    "You are a helpful assistant. Translate the given English text to Kannada. "
    "Output only the Kannada translation, nothing else."
)

# ── model ─────────────────────────────────────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.bfloat16, # H100 is always bf16-capable
    load_in_4bit=False,   # pure LoRA — no quantization needed (H100 80 GB)
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing=False,
    random_state=42,
    use_rslora=False,
)

# ── data ──────────────────────────────────────────────────────────────────────
def load_jsonl(path: str) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def format_example(record: dict) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *record["messages"],   # user (EN prompt) + assistant (KN reference)
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,   # no <think> blocks during training
    )


train_records = load_jsonl(TRAIN_PATH)
val_records   = load_jsonl(VAL_PATH)

train_dataset = Dataset.from_dict({"text": [format_example(r) for r in train_records]})
val_dataset   = Dataset.from_dict({"text": [format_example(r) for r in val_records]})

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

# ── trainer ───────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=4,
        # batch / grad
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        # schedule
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        # precision
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        # optimizer
        optim="adamw_8bit",
        weight_decay=0.01,
        # logging / saving
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # output
        output_dir=OUTPUT_DIR,
        report_to="none",
        seed=42,
    ),
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
        )
    ],
)

# Mask loss on system+user tokens; train only on assistant (KN) completions
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

# ── train ─────────────────────────────────────────────────────────────────────
print(f"\nFine-tuning {MODEL_ID} — LoRA r={LORA_R}, alpha={LORA_ALPHA}")
trainer_stats = trainer.train()
print(f"\nTraining complete. Loss: {trainer_stats.training_loss:.4f}")
trainer.save_metrics("train", trainer_stats.metrics)
trainer.save_state()

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
with open(os.path.join(OUTPUT_DIR, "training_summary.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "model_id": MODEL_ID,
            "train_examples": len(train_dataset),
            "eval_examples": len(val_dataset),
            "batch_size": BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH,
            "gradient_accumulation_steps": GRAD_ACCUM,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LR,
            "warmup_ratio": WARMUP_RATIO,
            "logging_steps": LOGGING_STEPS,
            "eval_steps": EVAL_STEPS,
            "save_steps": SAVE_STEPS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "early_stopping_threshold": EARLY_STOPPING_THRESHOLD,
            "training_loss": trainer_stats.training_loss,
            "metrics": trainer_stats.metrics,
            "log_history": trainer.state.log_history,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"LoRA adapter saved to {OUTPUT_DIR}")
