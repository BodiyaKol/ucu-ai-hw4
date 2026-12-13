---
base_model: google/gemma-3-4b-it
library_name: peft
license: gemma
language: uk
tags:
  - lora
  - math
  - ukrainian
  - unsloth
---

# Model description

LoRA fine-tune for solving Ukrainian grade-school mathematics problems with concise chain-of-thought reasoning and a normalized final numeric answer.

## Base model

Google Gemma 3 4B IT (`google/gemma-3-4b-it`).

## Training data

Filtered synthetic solutions generated for the training portion of the UCU AI HW4 split. A teacher solution is retained only when its extracted answer matches the training answer. Validation rows are excluded from teacher generation and SFT.

Teacher solved share: <TEACHER_SOLVED_PCT>; kept training examples: <TEACHER_KEPT_N>.

## Training setup

Unsloth LoRA SFT, rank 16, alpha 16, dropout 0, all selected attention and MLP linear projections, two epochs, learning rate 2e-4, effective batch size 16, sequence length 1024, seed 42. Training uses fp16 on CUDA and does not use bf16.

## Evaluation

- Validation accuracy before fine-tuning (Gemma CoT): 0.8867
- Gemma validation accuracy after fine-tuning: <VAL_FT_GEMMA>
- MamayLM validation accuracy after fine-tuning: <VAL_FT_MAMAY>

## Usage

```python
from unsloth import FastModel

model, tokenizer = FastModel.from_pretrained(
    model_name="Bodiya/gemma-3-4b-it-ukr-math-lora",
    max_seq_length=1024,
    load_in_4bit=False,
    dtype=None,
)
FastModel.for_inference(model)
```

## Limitations

This adapter is intended for Ukrainian elementary-school arithmetic. It may produce incorrect reasoning or answers, especially for ambiguous or out-of-domain problems. Validate generated answers before relying on them.

## Competition citation

Developed for the [Ukrainian School Math SLM HW4 UCU AI 2026](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026) competition.