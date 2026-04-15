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

ADAPTER_PATH = "/kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b"
VAL_PATH = "/kshitij-exp/finetune-me/dataset/output/val.jsonl"
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 1024
MAX_NEW_TOKENS = 128
ZERO_SHOT_BASELINE = 45.66
FINE_TUNED_08B = 48.15
ZERO_SHOT_9B = 51.45

SYSTEM_PROMPT = (
    "You are a helpful assistant. Translate the given English text to Kannada. "
    "Output only the Kannada translation, nothing else."
)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.bfloat16,
    load_in_4bit=False,
)
FastLanguageModel.for_inference(model)

tokenizer.padding_side = "left"
tokenizer.truncation_side = "left"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"Loaded fine-tuned model from {ADAPTER_PATH}")

val_records = []
with open(VAL_PATH, encoding="utf-8") as f:
    for line in f:
        val_records.append(json.loads(line))
print(f"Loaded {len(val_records)} val examples")


def build_prompt(en_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": en_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run_batch(prompts: list[str]) -> list[str]:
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

for i in tqdm(range(0, len(val_records), BATCH_SIZE), desc="Inferring-4B-FT"):
    batch = val_records[i : i + BATCH_SIZE]
    prompts = [build_prompt(r["messages"][0]["content"]) for r in batch]
    refs = [r["messages"][1]["content"] for r in batch]
    preds = run_batch(prompts)
    predictions.extend(preds)
    references.extend(refs)

print(f"\nDone. {len(predictions)} predictions generated.")

chrf = CHRF()
score = chrf.corpus_score(predictions, [references])
print(f"\nFine-tuned 4B chrF score : {score.score:.2f}")
print(f"Zero-shot 4B baseline   : {ZERO_SHOT_BASELINE:.2f}  (from Inference_pipeline/4.py)")
print(f"Delta vs zero-shot 4B   : {score.score - ZERO_SHOT_BASELINE:+.2f}")
print(f"Fine-tuned 0.8B         : {FINE_TUNED_08B:.2f}")
print(f"Delta vs fine-tuned 0.8B: {score.score - FINE_TUNED_08B:+.2f}")
print(f"Zero-shot 9B            : {ZERO_SHOT_9B:.2f}")
print(f"Delta vs zero-shot 9B   : {score.score - ZERO_SHOT_9B:+.2f}")

out_path = os.path.join(os.path.dirname(__file__), "predictions_4b.jsonl")
with open(out_path, "w", encoding="utf-8") as f:
    for pred, ref in zip(predictions, references):
        f.write(json.dumps({"prediction": pred, "reference": ref}, ensure_ascii=False) + "\n")
print(f"Saved predictions to {out_path}")

print("\n--- Sample predictions ---")
for i in range(5):
    en = val_records[i]["messages"][0]["content"].replace("Translate to Kannada: ", "")
    print(f"[{i+1}] EN : {en}")
    print(f"     REF: {references[i]}")
    print(f"     PRE: {predictions[i]}")
    print()
