import os

os.environ.setdefault("UNSLOTH_LORA_FOLD_GENERATE", "0")

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.answer import extract_answer, normalize
from src.data import load_protocol, load_split, read_csv
from src.eval import score
from src.prompts import build_messages
from src.submission import make_submission, validate_submission
from src.tools import pot_pred
from src.vote import majority_vote

# heavy libraries (unsloth, vllm, torch, transformers) are imported inside the generate_*
# functions so tests and other modules work without them


def load_data(split, data_dir, protocol_path):
    """(rows to predict, train part of the split for few-shot examples, protocol seed)."""
    protocol = load_protocol(protocol_path)
    protocol["data_dir"] = data_dir
    train_df, val_df = load_split(protocol)
    rows = val_df if split == "val" else read_csv(Path(data_dir) / "test.csv")
    return rows, train_df, protocol["seed"]


def make_conversations(rows, cfg, train_df: pd.DataFrame | None = None, seed=42):
    if cfg["strategy"] == "fewshot_cot" and train_df is None:
        raise ValueError("strategy 'fewshot_cot' needs train_df")
    return [build_messages(r["statement"], cfg["strategy"], fewshot_pool=train_df,
                           skill=r["skill"], problem_id=r["id"],
                           k=cfg.get("fewshot_k", 3), seed=seed)
            for r in rows.to_dict("records")]


def predict(raw, strategy):
    """(pred, code_ok); code_ok is None for non-program strategies."""
    if strategy == "pot":
        return pot_pred(raw)
    return normalize(extract_answer(raw)), None


def batched_generate(model, tok, prompts, batch_size, gen_kwargs, device, n=1):
    """Generate for prompts sorted by length; returns n texts per prompt in original order."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    n_batches = (len(order) + batch_size - 1) // batch_size
    raws = [[] for _ in prompts]
    start = time.time()
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        texts = generate_with_oom_retry(model, tok, [prompts[i] for i in idx], gen_kwargs, device, n)
        for i, t in zip(idx, texts):
            raws[i] = t
        print(f"batch {b + 1}/{n_batches}, elapsed {time.time() - start:.0f}s", flush=True)
    return raws, time.time() - start


def generate_once(model, tok, batch, gen_kwargs, device, n):
    import torch

    # the chat template already contains <bos>, so no extra special tokens
    enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [texts[j * n:(j + 1) * n] for j in range(len(batch))]  # rows are grouped by prompt


def generate_with_oom_retry(model, tok, batch, gen_kwargs, device, n):
    """On CUDA OOM or LoRA-fold failure, halve the batch and retry recursively."""
    import torch

    try:
        return generate_once(model, tok, batch, gen_kwargs, device, n)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        retryable = isinstance(exc, torch.cuda.OutOfMemoryError) or any(
            marker in str(exc).lower() for marker in ("out of memory", "lora-folded"))
        if not retryable:
            raise
        torch.cuda.empty_cache()
        if len(batch) <= 1:
            raise
    half = (len(batch) + 1) // 2
    print(f"generation memory/fold failure: retry with batch {half}", flush=True)
    return (generate_with_oom_retry(model, tok, batch[:half], gen_kwargs, device, n)
            + generate_with_oom_retry(model, tok, batch[half:], gen_kwargs, device, n))


def unsloth_model_source(cfg):
    return cfg.get("adapter_path") or cfg.get("model", cfg.get("teacher_model"))


def generate_unsloth(cfg, conversations):
    from unsloth import FastModel  # must be imported before transformers
    import torch

    torch.manual_seed(cfg.get("seed", 42))
    model_name = unsloth_model_source(cfg)
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=cfg.get("max_model_len", cfg.get("max_seq_len", 2048)),
        load_in_4bit=False,
        dtype=None,
        full_finetuning=False,
    )
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # processor -> text tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_prompt(messages):
        if cfg.get("enable_thinking") is False:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        mm = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
              for m in messages]  # Gemma 3 processor format
        try:
            return tokenizer.apply_chat_template(mm, tokenize=False, add_generation_prompt=True)
        except Exception:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    prompts = [to_prompt(m) for m in conversations]
    do_sample = cfg["temperature"] > 0
    gen_kwargs = dict(max_new_tokens=cfg["max_tokens"], do_sample=do_sample,
                      num_return_sequences=cfg["n"], use_cache=True,
                      pad_token_id=tok.pad_token_id)
    if do_sample:  # temperature/top_p only make sense when sampling
        gen_kwargs.update(temperature=cfg["temperature"], top_p=cfg.get("top_p", 1.0))
    return batched_generate(model, tok, prompts, cfg.get("batch_size", 32), gen_kwargs,
                            "cuda", cfg["n"])


def generate_vllm(cfg, conversations):
    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=cfg["model"],
        dtype=cfg["dtype"],
        tensor_parallel_size=cfg["tensor_parallel_size"],
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        seed=cfg["seed"],
        limit_mm_per_prompt={"image": 0},
    )
    for key in ("enforce_eager", "attention_backend"):
        if key in cfg:
            llm_kwargs[key] = cfg[key]
    llm = LLM(**llm_kwargs)
    params = SamplingParams(
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        n=cfg["n"],
        seed=cfg["seed"],
    )

    start = time.time()
    outputs = llm.chat(conversations, params)
    elapsed = time.time() - start
    return [[c.text for c in o.outputs] for o in outputs], elapsed


def load_hf_model(name):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = dict(torch_dtype=torch.float32, device_map="auto", attn_implementation="eager")
    try:
        return AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except Exception as e:  # multimodal gemma3 config may not map to a causal LM class
        print(f"AutoModelForCausalLM failed ({type(e).__name__}: {e}); "
              f"falling back to Gemma3ForConditionalGeneration", flush=True)
        from transformers import Gemma3ForConditionalGeneration
        return Gemma3ForConditionalGeneration.from_pretrained(name, **kwargs)


def generate_hf(cfg, conversations):
    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_hf_model(cfg["model"])
    model.eval()

    prompts = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
               for m in conversations]
    do_sample = cfg["temperature"] > 0
    gen_kwargs = dict(max_new_tokens=cfg["max_tokens"], do_sample=do_sample,
                      pad_token_id=tokenizer.pad_token_id)
    if do_sample:
        gen_kwargs["temperature"] = cfg["temperature"]
    return batched_generate(model, tokenizer, prompts, cfg.get("hf_batch_size", 32),
                            gen_kwargs, model.device)


def generate_mock(cfg, conversations):
    """Canned outputs without a model, for local pipeline checks."""
    if cfg["strategy"] == "pot":
        text = "```python\nprint(2+3)\n```"
    else:
        text = "Міркування...\nВідповідь: 5"
    return [[text] * cfg.get("n", 1) for _ in conversations], 0.0


GENERATORS = {"unsloth": generate_unsloth, "vllm": generate_vllm, "hf": generate_hf,
              "mock": generate_mock}


def finalize(out, exp_id, split, data_dir, out_dir, cfg=None, elapsed=None, sample_path=None):
    """Save the full predictions csv, then metrics (val) or a validated submission (test).
    sample_path defaults to <data_dir>/sample_submission.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{exp_id}_{split}.csv", index=False)

    if split == "val":
        accuracy, per_skill = score(out)
        print(f"accuracy={accuracy:.4f} n={len(out)}")
        print(per_skill.round(3).to_string())
        metrics = {
            "exp_id": exp_id,
            "accuracy": accuracy,
            "n": len(out),
            "per_skill": {k: {"acc": float(r["acc"]), "n": int(r["n"])}
                          for k, r in per_skill.iterrows()},
            "config": cfg,
            "elapsed_s": elapsed,
        }
        metrics_dir = Path("results/metrics")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        with open(metrics_dir / f"{exp_id}_val.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    else:
        sample = read_csv(sample_path or Path(data_dir) / "sample_submission.csv")
        sub = make_submission(out, sample)
        validate_submission(sub, sample)
        sub.to_csv(out_dir / f"submission_{exp_id}.csv", index=False)
        print(f"submission saved: {out_dir / f'submission_{exp_id}.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--limit", type=int, default=None, help="first N rows (smoke test)")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--backend", default=None, help="override config backend (e.g. mock)")
    args = parser.parse_args()

    cfg = load_protocol(args.config)
    exp_id = Path(args.config).stem
    df, train_df, seed = load_data(args.split, args.data_dir, args.protocol)
    if args.limit:
        df = df.head(args.limit)
    df = df.iloc[args.shard_id::args.num_shards]

    backend = args.backend or cfg.get("backend", "vllm")
    if backend not in GENERATORS:
        raise ValueError(f"unknown backend {backend!r}, expected one of {sorted(GENERATORS)}")
    conversations = make_conversations(df, cfg, train_df, seed)
    samples, elapsed = GENERATORS[backend](cfg, conversations)

    strategy = cfg["strategy"]
    results = [[predict(r, strategy) for r in texts] for texts in samples]
    raws = [texts[0] if texts else "" for texts in samples]
    out = pd.DataFrame({
        "id": df["id"].tolist(),
        "skill": df["skill"].tolist(),
        "raw": raws,
        "pred": [majority_vote([p for p, _ in res]) for res in results],
    })
    if cfg.get("n", 1) > 1:
        out["preds_all"] = ["|".join(p for p, _ in res) for res in results]
    if strategy == "pot":
        out["code_ok"] = [bool(res and res[0][1]) for res in results]  # for the first sample
    if args.split == "val":
        out["answer"] = df["answer"].tolist()

    print(f"exp_id={exp_id} backend={backend} split={args.split} rows={len(out)} "
          f"shard={args.shard_id}/{args.num_shards}")
    print(f"empty_outputs={sum(not r.strip() for r in raws)}")
    print(f"no_answer_marker={sum('відповідь' not in r.lower() for r in raws)}")
    if "code_ok" in out:
        print(f"code_ok={int(out['code_ok'].sum())}/{len(out)}")
    print(f"elapsed_s={elapsed:.1f}")
    for r in raws[:2]:
        print("--- sample ---")
        print(r[:300])

    if args.num_shards > 1:
        # partial result: merge_shards.py writes the full csv, metrics and submission
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{exp_id}_{args.split}_shard{args.shard_id}.csv"
        out.to_csv(path, index=False)
        print(f"shard saved: {path}")
    else:
        finalize(out, exp_id, args.split, args.data_dir, args.out_dir, cfg, elapsed)


if __name__ == "__main__":
    main()
