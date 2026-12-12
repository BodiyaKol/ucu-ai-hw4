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


def load_rows(split, data_dir, protocol_path):
    if split == "val":
        protocol = load_protocol(protocol_path)
        protocol["data_dir"] = data_dir
        return load_split(protocol)[1]
    return read_csv(Path(data_dir) / "test.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--limit", type=int, default=None, help="first N rows (smoke test)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams  # imported here so the rest stays importable without vllm

    cfg = load_protocol(args.config)
    exp_id = Path(args.config).stem
    df = load_rows(args.split, args.data_dir, args.protocol)
    if args.limit:
        df = df.head(args.limit)

    llm = LLM(
        model=cfg["model"],
        dtype=cfg["dtype"],
        tensor_parallel_size=cfg["tensor_parallel_size"],
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        seed=cfg["seed"],
        limit_mm_per_prompt={"image": 0},
    )
    params = SamplingParams(
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        n=cfg["n"],
        seed=cfg["seed"],
    )

    conversations = [build_messages(s, cfg["strategy"]) for s in df["statement"]]
    start = time.time()
    outputs = llm.chat(conversations, params)
    elapsed = time.time() - start

    raws = [o.outputs[0].text if o.outputs else "" for o in outputs]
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

    print(f"exp_id={exp_id} split={args.split} rows={len(out)}")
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
