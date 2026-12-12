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

# heavy libraries (vllm, torch, transformers) are imported inside the generate_* functions
# so tests and other modules work without them


def load_rows(split, data_dir, protocol_path):
    if split == "val":
        protocol = load_protocol(protocol_path)
        protocol["data_dir"] = data_dir
        return load_split(protocol)[1]
    return read_csv(Path(data_dir) / "test.csv")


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
    return [o.outputs[0].text if o.outputs else "" for o in outputs], elapsed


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
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    do_sample = cfg["temperature"] > 0
    gen_kwargs = dict(max_new_tokens=cfg["max_tokens"], do_sample=do_sample,
                      pad_token_id=tokenizer.pad_token_id)
    if do_sample:
        gen_kwargs["temperature"] = cfg["temperature"]

    batch_size = cfg.get("hf_batch_size", 32)
    n_batches = (len(order) + batch_size - 1) // batch_size
    raws = [""] * len(prompts)
    start = time.time()
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        # the chat template already contains <bos>, so no extra special tokens
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kwargs)
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            raws[i] = text
        print(f"hf batch {b + 1}/{n_batches} done, {time.time() - start:.0f}s", flush=True)
    return raws, time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--limit", type=int, default=None, help="first N rows (smoke test)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    cfg = load_protocol(args.config)
    exp_id = Path(args.config).stem
    df = load_rows(args.split, args.data_dir, args.protocol)
    if args.limit:
        df = df.head(args.limit)

    conversations = [build_messages(s, cfg["strategy"]) for s in df["statement"]]
    backend = cfg.get("backend", "vllm")
    if backend == "vllm":
        raws, elapsed = generate_vllm(cfg, conversations)
    elif backend == "hf":
        raws, elapsed = generate_hf(cfg, conversations)
    else:
        raise ValueError(f"unknown backend {backend!r}, expected 'vllm' or 'hf'")

    out = pd.DataFrame({
        "id": df["id"].tolist(),
        "skill": df["skill"].tolist(),
        "raw": raws,
        "pred": [normalize(extract_answer(r)) for r in raws],
    })
    if args.split == "val":
        out["answer"] = df["answer"].tolist()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{exp_id}_{args.split}.csv", index=False)

    print(f"exp_id={exp_id} backend={backend} split={args.split} rows={len(out)}")
    print(f"empty_outputs={sum(not r.strip() for r in raws)}")
    print(f"no_answer_marker={sum('відповідь' not in r.lower() for r in raws)}")
    print(f"elapsed_s={elapsed:.1f}")
    for r in raws[:2]:
        print("--- sample ---")
        print(r[:300])

    if args.split == "val":
        accuracy, per_skill = score(out)
        print(f"accuracy={accuracy:.4f}")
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
        sample = read_csv(Path(args.data_dir) / "sample_submission.csv")
        sub = make_submission(out, sample)
        validate_submission(sub, sample)
        sub.to_csv(out_dir / f"submission_{exp_id}.csv", index=False)
        print(f"submission saved: {out_dir / f'submission_{exp_id}.csv'}")


if __name__ == "__main__":
    main()
