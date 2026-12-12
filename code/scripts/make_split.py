import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data import load_protocol, read_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/configs/protocol.yaml")
    parser.add_argument("--data-dir", default=None, help="override cfg['data_dir']")
    args = parser.parse_args()

    cfg = load_protocol(args.config)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    df = read_csv(Path(cfg["data_dir"]) / "train.csv")
    key = cfg["stratify_by"]

    train_df, val_df = train_test_split(
        df, test_size=cfg["val_size"], stratify=df[key], random_state=cfg["seed"]
    )

    out = Path(cfg["split_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    val_df[["id", "skill"]].sort_values("id").to_csv(out, index=False)

    print(f"train={len(train_df)} val={len(val_df)} "
          f"skills_in_val={val_df[key].nunique()}/{df[key].nunique()}")


if __name__ == "__main__":
    main()
