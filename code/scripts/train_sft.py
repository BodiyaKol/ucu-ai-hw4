"""Fine-tune a Gemma-family model on filtered teacher conversations with LoRA."""
import argparse
import inspect
import json
import random
from pathlib import Path

import yaml


def load_records(path, tokenizer):
    records = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records.append({
                    "text": tokenizer.apply_chat_template(
                        record["messages"], tokenize=False, add_generation_prompt=False),
                })
    if not records:
        raise ValueError(f"no training records in {path}")
    return records


def supported_kwargs(callable_obj, values):
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return values
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return values
    return {key: value for key, value in values.items() if key in params}


def response_markers(tokenizer, model_name):
    template = getattr(tokenizer, "chat_template", None) or ""
    if "gemma" in model_name.lower():
        markers = ("<start_of_turn>user\n", "<start_of_turn>model\n")
    else:
        markers = ("<|im_start|>user\n", "<|im_start|>assistant\n")
    return markers if all(marker in template for marker in markers) else None


def maybe_train_on_responses_only(trainer, tokenizer, model_name):
    markers = response_markers(tokenizer, model_name)
    if markers is None:
        return trainer
    try:
        from unsloth.chat_templates import train_on_responses_only
    except ImportError:
        return trainer
    try:
        return train_on_responses_only(
            trainer, instruction_part=markers[0], response_part=markers[1])
    except Exception as exc:
        print(f"response-only masking unavailable ({type(exc).__name__}); using full-chat SFT")
        return trainer


def load_training_model(FastModel, torch, config):
    options = {
        "model_name": config["base_model"],
        "max_seq_length": config["max_seq_len"],
        "load_in_4bit": False,
        "dtype": None,
        "full_finetuning": False,
    }
    try:
        return FastModel.from_pretrained(**options)
    except Exception as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
            isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())
        if not is_oom:
            raise
        print("CUDA OOM loading full precision weights; retrying with 4-bit", flush=True)
        torch.cuda.empty_cache()
        options["load_in_4bit"] = True
        return FastModel.from_pretrained(**options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    import torch
    from datasets import Dataset
    from unsloth import FastModel
    from trl import SFTTrainer

    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    model, tokenizer = load_training_model(FastModel, torch, config)
    model = FastModel.get_peft_model(
        model,
        r=config["r"],
        target_modules=config["target_modules"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config["seed"],
        finetune_language_layers=True,
        finetune_vision_layers=False,
    )
    tokenizer.padding_side = "right"
    dataset = Dataset.from_list(load_records(config["data_path"], tokenizer))

    try:
        from trl import SFTConfig
        args_class = SFTConfig
    except ImportError:
        from transformers import TrainingArguments
        args_class = TrainingArguments

    training_args = {
        "output_dir": config["output_dir"],
        "num_train_epochs": config["epochs"],
        "per_device_train_batch_size": config["batch_size"],
        "gradient_accumulation_steps": config["grad_accum"],
        "learning_rate": config["lr"],
        "warmup_ratio": config["warmup_ratio"],
        "lr_scheduler_type": config["lr_scheduler_type"],
        "max_steps": config["max_steps"],
        "logging_steps": 1,
        "save_strategy": "no",
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "report_to": "none",
        "seed": config["seed"],
        "dataset_text_field": "text",
        "packing": False,
    }
    try:
        args_params = inspect.signature(args_class).parameters
    except (TypeError, ValueError):
        args_params = {}
    if "max_seq_length" in args_params or not args_params:
        training_args["max_seq_length"] = config["max_seq_len"]
    elif "max_length" in args_params:
        training_args["max_length"] = config["max_seq_len"]
    trainer_args = args_class(**supported_kwargs(args_class, training_args))

    trainer_kwargs = {
        "model": model,
        "train_dataset": dataset,
        "args": trainer_args,
    }
    try:
        trainer_params = inspect.signature(SFTTrainer).parameters
    except (TypeError, ValueError):
        trainer_params = {}
    tokenizer_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer_kwargs[tokenizer_key] = tokenizer
    if "dataset_text_field" in trainer_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params:
        trainer_kwargs["max_seq_length"] = config["max_seq_len"]
    trainer = SFTTrainer(**supported_kwargs(SFTTrainer, trainer_kwargs))
    trainer = maybe_train_on_responses_only(trainer, tokenizer, config["base_model"])

    train_result = trainer.train()
    for item in trainer.state.log_history:
        if "loss" in item:
            print(f"step={item.get('step', '?')} loss={item['loss']:.5f}", flush=True)
    final_loss = train_result.metrics.get("train_loss")
    print(f"final train_loss={final_loss}", flush=True)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"adapter and tokenizer saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()