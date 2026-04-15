# Commands

## Training

### Launch 4B LoRA training

```bash
bash -lc 'mkdir -p /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b && /kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/lora_3/train.py 2>&1 | tee /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b/train.log'
```

### Training script path

```bash
/kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/lora_3/train.py
```

## Logging and Monitoring

### Watch the training log live

```bash
tail -f /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b/train.log
```

### Inspect saved training summary

```bash
cat /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b/training_summary.json
```

### Inspect saved trainer state

```bash
cat /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b/trainer_state.json
```

### List final adapter and checkpoints

```bash
find /kshitij-exp/finetune-me/lora_3/outputs/qwen3.5-4b -maxdepth 2 -type f | sort
```

## Inference

### Run the dedicated fine-tuned 4B evaluation script

```bash
bash -lc '/kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/Inference_pipeline_finetuned/inference_4b.py 2>&1 | tee /kshitij-exp/finetune-me/Inference_pipeline_finetuned/inference_4b.log'
```

### Run the existing fine-tuned inference script

```bash
/kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/Inference_pipeline_finetuned/inference.py
```

### Open the saved 4B predictions

```bash
cat /kshitij-exp/finetune-me/Inference_pipeline_finetuned/predictions_4b.jsonl
```

## Hugging Face Upload

### Push the 4B adapter with the default repo id

```bash
/kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/lora_3/push_to_hf_4b.py
```

### Push the 4B adapter with a custom repo id

```bash
HF_REPO_ID=yourname/your-repo /kshitij-exp/finetune-me/.venv/bin/python /kshitij-exp/finetune-me/lora_3/push_to_hf_4b.py
```

### Expected token in `.env`

```bash
HF_TOKEN=your_huggingface_token
```

## Optional Checks

### Syntax check the inference and upload scripts

```bash
/kshitij-exp/finetune-me/.venv/bin/python -m py_compile /kshitij-exp/finetune-me/lora_3/push_to_hf_4b.py /kshitij-exp/finetune-me/Inference_pipeline_finetuned/inference_4b.py
```

### Inspect the generated 4B model card

```bash
cat /kshitij-exp/finetune-me/lora_3/hf_model_card_4B.md
```
