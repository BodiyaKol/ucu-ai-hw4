from pathlib import Path

import pandas as pd
import yaml


def load_protocol(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_csv(path):
    # dtype=str keeps ids like "123e45" as strings
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_split(cfg):
    df = read_csv(Path(cfg["data_dir"]) / "train.csv")
    val_ids = set(read_csv(cfg["split_path"])["id"])
    is_val = df["id"].isin(val_ids)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
