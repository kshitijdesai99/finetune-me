import os
import re
import json
import warnings
import logging
import torch
from unsloth import FastLanguageModel
from tqdm import tqdm
from sacrebleu.metrics import CHRF

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
logging.getLogger("transformers").setLevel(logging.ERROR)

# ── config ────────────────────────────────────────────────────────────────────
ADAPTER_PATH   = "/kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-0.8b"
VAL_PATH       = "/kshitij-exp/finetune-me/dataset/output/val.jsonl"
MAX_SEQ_LENGTH = 512
BATCH_SIZE     = 512   # H100 80 GB
MAX_NEW_TOKENS = 128

SYSTEM_PROMPT = (
    "You are a helpful assistant. Translate the given English text to Kannada. "
    "Output only the Kannada translation, nothing else."
)

# ── model ─────────────────────────────────────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.bfloat16,  # H100 is always bf16-capable
    load_in_4bit=False,
)
FastLanguageModel.for_inference(model)   # enables 2x faster generation

tokenizer.padding_side   = "left"
tokenizer.truncation_side = "left"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"Loaded fine-tuned model from {ADAPTER_PATH}")

# ── data ──────────────────────────────────────────────────────────────────────
val_records = []
with open(VAL_PATH, encoding="utf-8") as f:
    for line in f:
        val_records.append(json.loads(line))
print(f"Loaded {len(val_records)} val examples")

# ── inference ─────────────────────────────────────────────────────────────────
def build_prompt(en_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": en_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run_batch(prompts: list) -> list:
    enc = tokenizer(
        text=prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    prompt_len = enc["input_ids"].shape[1]
    results = []
    for seq in out:
        decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        decoded = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()
        results.append(decoded)
    return results


predictions, references = [], []

for i in tqdm(range(0, len(val_records), BATCH_SIZE), desc="Inferring"):
    batch   = val_records[i : i + BATCH_SIZE]
    prompts = [build_prompt(r["messages"][0]["content"]) for r in batch]
    refs    = [r["messages"][1]["content"] for r in batch]
    preds   = run_batch(prompts)
    predictions.extend(preds)
    references.extend(refs)

print(f"\nDone. {len(predictions)} predictions generated.")

# ── eval ──────────────────────────────────────────────────────────────────────
chrf = CHRF()
score = chrf.corpus_score(predictions, [references])
print(f"\nFine-tuned chrF score : {score.score:.2f}")
print(f"Zero-shot baseline    : 20.57  (Qwen3.5-0.8B, from Inference_pipeline/2.py)")
print(f"Delta                 : {score.score - 20.57:+.2f}")

# ── save ──────────────────────────────────────────────────────────────────────
OUT_PATH = os.path.join(os.path.dirname(__file__), "predictions.jsonl")
with open(OUT_PATH, "w", encoding="utf-8") as f:
    for pred, ref in zip(predictions, references):
        f.write(json.dumps({"prediction": pred, "reference": ref}, ensure_ascii=False) + "\n")
print(f"Saved predictions to {OUT_PATH}")

print("\n--- Sample predictions ---")
for i in range(5):
    en = val_records[i]["messages"][0]["content"].replace("Translate to Kannada: ", "")
    print(f"[{i+1}] EN : {en}")
    print(f"     REF: {references[i]}")
    print(f"     PRE: {predictions[i]}")
    print()
