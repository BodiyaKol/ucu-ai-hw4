import argparse
from pathlib import Path

import pandas as pd

from run_infer import finalize
from src.data import load_protocol, read_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    paths = sorted(Path(args.out_dir).glob(f"{args.exp_id}_{args.split}_shard*.csv"))
    if not paths:
        raise SystemExit(f"no shards found: {args.out_dir}/{args.exp_id}_{args.split}_shard*.csv")
    out = pd.concat([read_csv(p) for p in paths], ignore_index=True)
    print(f"merged {len(paths)} shards -> {len(out)} rows")

    cfg_path = Path("code/configs/infer") / f"{args.exp_id}.yaml"
    cfg = load_protocol(cfg_path) if cfg_path.exists() else None
    finalize(out, args.exp_id, args.split, args.data_dir, args.out_dir, cfg)


if __name__ == "__main__":
    main()
