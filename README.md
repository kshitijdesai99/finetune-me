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

## Question

```text
Which PEFT method best learns English → Kannada translation at ~1.8K pairs?
```