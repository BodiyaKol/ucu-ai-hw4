"""Generate and filter CoT teacher solutions from the train portion of the split."""
import argparse
import json
from pathlib import Path

import pandas as pd

from run_infer import generate_mock, generate_unsloth, make_conversations
from src.answer import extract_answer, normalize
from src.data import load_protocol, load_split
from src.prompts import build_messages


def parse_shard(value):
    if value is None:
        return None
    try:
        shard_id, num_shards = map(int, value.split("/", 1))
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError("shard must be formatted i/k") from exc
    if num_shards < 1 or shard_id < 0 or shard_id >= num_shards:
        raise argparse.ArgumentTypeError("shard index must satisfy 0 <= i < k")
    return shard_id, num_shards


def load_teacher_rows(data_dir, protocol_path, limit=None, shard=None):
    protocol = load_protocol(protocol_path)
    protocol["data_dir"] = data_dir
    train_df, _ = load_split(protocol)
    if limit is not None:
        train_df = train_df.head(limit)
    if shard is not None:
        shard_id, num_shards = shard
        train_df = train_df.iloc[shard_id::num_shards]
    return train_df.reset_index(drop=True)


def select_teacher_records(rows, generations):
    if len(rows) != len(generations):
        raise ValueError("one generation list is required for every teacher row")
    records = []
    for row, candidates in zip(rows.to_dict("records"), generations):
        gold = normalize(row["answer"])
        correct = [text for text in candidates
                   if (answer := extract_answer(text)) is not None and normalize(answer) == gold]
        if not correct:
            continue
        solution = min(correct, key=len)
        prompt = build_messages(row["statement"], "cot")[0]["content"]
        records.append({
            "id": row["id"],
            "skill": row["skill"],
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": solution},
            ],
        })
    return records


def write_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="code/configs/ft/teacher_qwen3.yaml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", type=parse_shard, default=None)
    parser.add_argument("--backend", choices=("unsloth", "mock"), default=None)
    args = parser.parse_args()

    config = load_protocol(args.config)
    limit = args.limit if args.limit is not None else config.get("limit")
    rows = load_teacher_rows(args.data_dir, args.protocol, limit, args.shard)
    conversations = make_conversations(
        rows, {"strategy": "cot"}, train_df=None, seed=config.get("seed", 42))
    generation_config = {**config, "model": config["teacher_model"]}
    backend = args.backend or config.get("backend", "unsloth")
    generator = {"unsloth": generate_unsloth, "mock": generate_mock}[backend]
    generations, _ = generator(generation_config, conversations)
    records = select_teacher_records(rows, generations)

    output = Path("outputs")
    if args.shard is None:
        path = output / "teacher_cot.jsonl"
    else:
        shard_id, num_shards = args.shard
        path = output / f"teacher_cot_shard{shard_id}of{num_shards}.jsonl"
    write_jsonl(records, path)

    solved_ids = {record["id"] for record in records}
    print(f"problems={len(rows)} solved={len(solved_ids)}/{len(rows)} "
          f"({len(solved_ids) / len(rows):.1%})" if len(rows) else "problems=0 solved=0/0")
    stats = pd.DataFrame({"skill": rows["skill"], "solved": rows["id"].isin(solved_ids)})
    if len(stats):
        grouped = stats.groupby("skill")["solved"].agg(solved="sum", problems="size")
        grouped["share"] = grouped["solved"] / grouped["problems"]
        print(grouped.to_string())
    print("examples kept:")
    for record in records[:3]:
        solution = record["messages"][1]["content"]
        print(f"  {record['id']}: {solution[:140]!r}")
    print(f"written: {path}")


if __name__ == "__main__":
    main()