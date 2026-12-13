"""Export compact validation prediction CSVs without model-generated text."""
import argparse
from pathlib import Path

import pandas as pd


BASE_COLUMNS = ["id", "skill", "pred", "answer"]


def export_val_preds(in_dir, out_dir):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    files = sorted(in_dir.rglob("*_val.csv"))
    for path in files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [column for column in BASE_COLUMNS if column not in frame]
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        columns = BASE_COLUMNS + (["code_ok"] if "code_ok" in frame else [])
        target = out_dir / path.relative_to(in_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame[columns].to_csv(target, index=False)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", required=True, help="directory containing validation CSVs")
    parser.add_argument("--out-dir", required=True, help="directory for compact CSVs")
    args = parser.parse_args()
    count = export_val_preds(args.in_dir, args.out_dir)
    print(f"exported {count} validation CSV file(s)")


if __name__ == "__main__":
    main()