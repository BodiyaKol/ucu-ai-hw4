"""Majority-vote ensemble of existing predictions (no model needed).

Example (from repo root):
  python code/scripts/ensemble.py --name top3 \
      --exps m2_cot_gemma m3_pot_gemma m3_pot_mamay \
      --val-dir outputs/m3 --test-dir outputs/sub1 outputs/sub2 \
      --sample outputs/sub1/submission_m2_cot_mamay.csv
"""
import argparse
from pathlib import Path

from run_infer import finalize
from src.answer import normalize
from src.data import read_csv
from src.eval import score
from src.vote import majority_vote


def ensemble_predictions(frames):
    """frames: DataFrames with id, pred in priority order (best first).
    Returns a copy of the first frame with pred = majority vote of normalized preds and preds_all;
    ties go to the earliest frame, ids missing in a frame count as "0" (ignored by the vote)."""
    out = frames[0].copy()
    lookups = [dict(zip(f["id"], f["pred"])) for f in frames]
    votes = [[normalize(lk.get(i, "0")) for lk in lookups] for i in out["id"]]
    out["pred"] = [majority_vote(v) for v in votes]
    out["preds_all"] = ["|".join(v) for v in votes]
    return out.drop(columns=[c for c in ("raw", "code_ok") if c in out])


def find_test_csv(exp, dirs):
    for d in dirs:
        path = Path(d) / f"{exp}_test.csv"
        if path.exists():
            return path
    return None


def save_val_analysis_csv(frame, exp_id, out_dir="outputs"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["id", "skill", "pred", "answer"]
    frame[columns].to_csv(out_dir / f"{exp_id}_val.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", required=True, help="exp_ids, best val first")
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--test-dir", nargs="*", default=[])
    parser.add_argument("--data-dir", default=None, help="for sample_submission.csv if --sample not given")
    parser.add_argument("--sample", default=None, help="sample_submission.csv (or a validated submission)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    exp_id = f"ens_{args.name}"
    cfg = {"exps": args.exps}

    if args.val_dir:
        frames = [read_csv(Path(args.val_dir) / f"{e}_val.csv") for e in args.exps]
        for e, f in zip(args.exps, frames):
            print(f"{e:24s} val_acc={score(f)[0]:.4f}")
        out = ensemble_predictions(frames)
        print(f"{exp_id:24s} val_acc={score(out)[0]:.4f}  <- ensemble")
        finalize(out, exp_id, "val", args.data_dir, args.out_dir, cfg)
        save_val_analysis_csv(out, exp_id)

    if args.test_dir:
        paths = {e: find_test_csv(e, args.test_dir) for e in args.exps}
        missing = [e for e, p in paths.items() if p is None]
        if missing:
            print(f"test skipped: no {{exp}}_test.csv for {missing} in {args.test_dir}")
            return
        if not args.sample and not args.data_dir:
            raise SystemExit("test needs --sample or --data-dir (sample_submission order)")
        out = ensemble_predictions([read_csv(paths[e]) for e in args.exps])
        finalize(out, exp_id, "test", args.data_dir, args.out_dir, cfg, sample_path=args.sample)


if __name__ == "__main__":
    main()
