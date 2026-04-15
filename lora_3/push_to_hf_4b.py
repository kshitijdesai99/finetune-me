import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path("/kshitij-exp/finetune-me")
ADAPTER_DIR = PROJECT_ROOT / "lora_3" / "outputs" / "qwen3.5-4b"
MODEL_CARD_PATH = PROJECT_ROOT / "lora_3" / "hf_model_card_4B.md"
DEFAULT_REPO_ID = "kshitijdesai99/Qwen-3.5-4B-finetuned_mt-nllb-en-kn"
INCLUDE_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "training_summary.json",
    "train_results.json",
    "all_results.json",
]


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_dotenv(PROJECT_ROOT / ".env")

repo_id = os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID)
token = os.environ.get("HF_TOKEN")

if not token:
    raise RuntimeError("HF_TOKEN is not set. Add it to the environment or /kshitij-exp/finetune-me/.env before uploading.")

if not ADAPTER_DIR.exists():
    raise FileNotFoundError(f"Adapter directory not found: {ADAPTER_DIR}")

if not MODEL_CARD_PATH.exists():
    raise FileNotFoundError(f"Model card not found: {MODEL_CARD_PATH}")

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

with tempfile.TemporaryDirectory() as tmp_dir:
    staging_dir = Path(tmp_dir)
    for relative_name in INCLUDE_FILES:
        source = ADAPTER_DIR / relative_name
        if not source.exists():
            raise FileNotFoundError(f"Expected artifact missing: {source}")
        shutil.copy2(source, staging_dir / relative_name)
    shutil.copy2(MODEL_CARD_PATH, staging_dir / "README.md")

    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(staging_dir),
        commit_message="Upload Qwen3.5-4B LoRA adapter and model card",
    )

print(f"Uploaded adapter to https://huggingface.co/{repo_id}")
print(f"Commit: {commit_info.oid}")
