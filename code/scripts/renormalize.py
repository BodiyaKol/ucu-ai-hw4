"""Re-apply answer normalization to prediction CSVs in a directory."""
import argparse
from pathlib import Path

import pandas as pd

from src.answer import normalize


def renormalize_dir(in_dir, out_dir):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.csv"))
    processed = 0
    for path in files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        column = "pred" if "pred" in frame.columns else "answer" if "answer" in frame.columns else None
        if column is None:
            print(f"skipped {path.name}: no pred or answer column")
            continue
        frame[column] = frame[column].map(normalize)
        frame.to_csv(out_dir / path.name, index=False)
        processed += 1
    return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", required=True, help="directory containing prediction CSVs")
    parser.add_argument("--out-dir", required=True, help="directory for normalized CSVs")
    args = parser.parse_args()
    count = renormalize_dir(args.in_dir, args.out_dir)
    print(f"processed {count} CSV file(s)")


if __name__ == "__main__":
    main()