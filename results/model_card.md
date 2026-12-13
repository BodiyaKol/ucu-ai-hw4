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

LoRA adapter for Ukrainian elementary-school math problems. It is trained to provide short reasoning followed by a normalized numeric answer.

## Base model

Google Gemma 3 4B IT (`google/gemma-3-4b-it`).

## Training data

Training data contains synthetic solutions generated from the train portion of the UCU AI HW4 split. We kept a solution only when its extracted answer matched the gold answer, then selected the shortest correct solution for each problem. Validation rows were excluded from teacher generation and SFT.

Teacher solved share: 99.4%; kept training examples: 1219.

## Training setup

Unsloth LoRA SFT, rank 16, alpha 16, dropout 0, all selected attention and MLP linear projections, two epochs, learning rate 2e-4, effective batch size 16, sequence length 1024, seed 42. Training uses fp16 on CUDA and does not use bf16.

## Evaluation

- Validation accuracy before fine-tuning (Gemma CoT): 0.8867
- Gemma validation accuracy after fine-tuning: 0.9667
- MamayLM validation accuracy after fine-tuning: 0.9767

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

This adapter targets Ukrainian elementary-school arithmetic. It can produce incorrect reasoning or answers, particularly on ambiguous or out-of-domain problems. Check generated answers before using them.

## Competition citation

Developed for the [Ukrainian School Math SLM HW4 UCU AI 2026](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026) competition.