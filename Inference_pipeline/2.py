import os
import re
import json
import warnings
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from sacrebleu.metrics import CHRF

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
logging.getLogger("transformers").setLevel(logging.ERROR)

# ── device ────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
elif torch.cuda.is_available():
    device, dtype = "cuda", torch.bfloat16
else:
    device, dtype = "cpu", torch.float32

print(f"device={device}  dtype={dtype}")

# ── model ─────────────────────────────────────────────────────────────────────
model_id = "Qwen/Qwen3.5-0.8B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "left"
tokenizer.truncation_side = "left"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
model.eval()

# ── data ──────────────────────────────────────────────────────────────────────
VAL_PATH = "/root/kshitij-exp/finetune-me/dataset/output/val.jsonl"
val_records = []
with open(VAL_PATH, encoding="utf-8") as f:
    for line in f:
        val_records.append(json.loads(line))
print(f"Loaded {len(val_records)} val examples")

# ── inference ─────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a helpful assistant. Translate the given English text to Kannada. "
    "Output only the Kannada translation, nothing else."
)
BATCH_SIZE = 256
MAX_NEW_TOKENS = 128
MAX_BATCHES = 1

FEW_SHOT = [
    {"role": "user", "content": "Translate to Kannada: It has always been the right time for women to become fighter pilots."},
    {"role": "assistant", "content": "ಮಹಿಳೆಯರಿಗೆ ಯುದ್ಧ ವಿಮಾನಗಳ ಪೈಲಟ್ಗಳಾಗಲು ಯಾವಾಗಲೂ ಸೂಕ್ತ ಸಮಯವೇ ಆಗಿತ್ತು."},
    {"role": "user", "content": "Translate to Kannada: She would then ask whether she needed more or less for the next year."},
    {"role": "assistant", "content": "ಆಕೆ ಮುಂದಿನ ವರ್ಷಕ್ಕೆ ಹೆಚ್ಚಿನ ಅಥವಾ ಕಡಿಮೆ ಅಗತ್ಯವಿದೆಯೇ ಎಂದು ಕೇಳಿಕೊಳ್ಳುತ್ತಾರೆ."},
    {"role": "user", "content": "Translate to Kannada: The children played happily in the garden until sunset."},
    {"role": "assistant", "content": "ಮಕ್ಕಳು ಸೂರ್ಯಾಸ್ತದವರೆಗೂ ತೋಟದಲ್ಲಿ ಸಂತೋಷದಿಂದ ಆಟವಾಡಿದರು."},
]


def build_prompt(en_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT,
        {"role": "user", "content": en_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def run_batch(prompts: list) -> list:
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    prompt_len = enc["input_ids"].shape[1]
    results = []
    for i, seq in enumerate(out):
        decoded = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        decoded = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()
        results.append(decoded)
    return results


predictions, references = [], []

for batch_idx, i in enumerate(tqdm(range(0, len(val_records), BATCH_SIZE), desc="Inferring", total=MAX_BATCHES)):
    if batch_idx >= MAX_BATCHES:
        break
    batch = val_records[i : i + BATCH_SIZE]
    prompts = [build_prompt(r["messages"][0]["content"]) for r in batch]
    refs = [r["messages"][1]["content"] for r in batch]
    preds = run_batch(prompts)
    predictions.extend(preds)
    references.extend(refs)

print(f"\nDone. {len(predictions)} predictions generated.")

# ── eval ──────────────────────────────────────────────────────────────────────
chrf = CHRF()
score = chrf.corpus_score(predictions, [references])
print(f"\nZero-shot chrF score: {score.score:.2f}")

OUT_PATH = os.path.join(os.path.dirname(__file__), "2_predictions.jsonl")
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
