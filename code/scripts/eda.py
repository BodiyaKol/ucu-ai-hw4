import argparse
from pathlib import Path

import pandas as pd

from src.answer import normalize
from src.data import load_protocol, load_split, read_csv


def answer_type(ans):
    if "/" in ans:
        return "fraction"
    if "." in ans:
        return "decimal"
    return "integer"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/configs/protocol.yaml")
    parser.add_argument("--data-dir", default=None, help="override cfg['data_dir']")
    args = parser.parse_args()

    cfg = load_protocol(args.config)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir  # also used by load_split()
    data_dir = Path(cfg["data_dir"])
    train = read_csv(data_dir / "train.csv")
    test = read_csv(data_dir / "test.csv")
    print(f"train={train.shape} test={test.shape}")

    types = train["answer"].map(answer_type)
    print("\n== answer types ==")
    print(types.value_counts().to_string())
    print(f"negative: {train['answer'].str.startswith('-').sum()}")

    print("\n== skill x answer type ==")
    ct = pd.crosstab(train["skill"], types)
    ct.insert(0, "skill_title", train.groupby("skill")["skill_title"].first().str.slice(0, 40))
    print(ct.to_string())

    print("\n== statement length (chars) ==")
    lengths = pd.DataFrame({"train": train["statement"].str.len(),
                            "test": test["statement"].str.len()})
    print(lengths.describe().round(1).to_string())

    non_canonical = train[train["answer"].map(normalize) != train["answer"]]
    print(f"\nnon-canonical train answers: {len(non_canonical)}")
    if len(non_canonical):
        head = non_canonical[["id", "answer"]].head(5).copy()
        head["normalized"] = head["answer"].map(normalize)
        print(head.to_string(index=False))

    if Path(cfg["split_path"]).exists():
        train_part, val_part = load_split(cfg)
        counts = pd.DataFrame({"train": train_part["skill"].value_counts(),
                               "val": val_part["skill"].value_counts()})
        print("\n== train vs val skill counts ==")
        print(counts.fillna(0).astype(int).sort_index().to_string())
    else:
        print(f"\nno split at {cfg['split_path']} (run make_split.py first)")


if __name__ == "__main__":
    main()
