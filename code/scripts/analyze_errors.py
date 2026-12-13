import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from src.answer import find_numbers, normalize
from src.data import read_csv
from src.eval import score


def same_value(pred, gold):
    try:
        return Fraction(pred) == Fraction(gold)
    except (ValueError, ZeroDivisionError):
        return False


def md_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def plot_heatmap(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * table.shape[1] + 4, 0.32 * table.shape[0] + 1.8))
    im = ax.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    for (i, j), v in np.ndenumerate(values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v < 0.5 else "black")
    fig.colorbar(im, ax=ax, label="accuracy")
    ax.set_title("Validation accuracy per skill")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def match_typical_error(pred, raw):
    if not raw:
        return ""
    try:
        errors = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        errors = None
    if isinstance(errors, list):
        for error in errors:
            if isinstance(error, dict) and error.get("value") is not None:
                if normalize(pred) == normalize(error["value"]):
                    label = error.get("id", "typical error")
                    explanation = error.get("explanation", "")
                    return f"{label}: {explanation} (value: {error['value']})"
        return ""
    if normalize(pred) in {normalize(number) for number in find_numbers(str(raw))}:
        return str(raw)
    return ""


def _with_context(frame, metadata=None):
    frame = frame.copy()
    missing = [column for column in ("statement", "typical_errors") if column not in frame]
    if metadata is not None and missing and "id" in metadata:
        context = metadata[["id", *[c for c in missing if c in metadata]]].drop_duplicates("id")
        frame = frame.merge(context, on="id", how="left", sort=False)
    for column in ("statement", "typical_errors"):
        if column not in frame:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)
    return frame


def analyze_predictions(frames, out_dir, metadata=None):
    """Write summary tables, heatmap and error details from named prediction frames."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched = {name: _with_context(frame, metadata) for name, frame in frames.items()}
    summary_rows, skill_scores = [], {}
    for name, frame in enriched.items():
        accuracy, per_skill = score(frame)
        skill_scores[name] = per_skill["acc"]
        row = {"exp_id": name, "accuracy": accuracy, "n": len(frame)}
        if "code_ok" in frame:
            row["code_ok_rate"] = float(frame["code_ok"].astype(str).str.lower().isin(
                ("true", "1", "yes")).mean())
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("accuracy", ascending=False)
    table = pd.DataFrame(skill_scores)
    table.index.name = "skill"
    if enriched:
        reference = max(enriched.values(), key=len)
        counts = reference.groupby("skill").size()
        table.insert(0, "n", counts.reindex(table.index).fillna(0).astype(int))
    heatmap = table.drop(columns="n", errors="ignore")
    if not heatmap.empty:
        ordering = heatmap.max(axis=1).sort_values(ascending=False).index
        heatmap = heatmap.loc[ordering]
    summary.to_csv(out_dir / "summary.csv", index=False)
    table.to_csv(out_dir / "per_skill.csv")
    plot_heatmap(heatmap, out_dir / "figures" / "per_skill_heatmap.png")

    ensemble_names = [name for name in enriched if name.split("__")[-1].startswith("ens_")]
    single_names = [name for name in enriched if name not in ensemble_names]
    best_names = []

    def best_full_run(names):
        max_rows = max(len(enriched[name]) for name in names)
        candidates = [name for name in names if len(enriched[name]) == max_rows]
        return max(candidates, key=lambda name: score(enriched[name])[0])

    if single_names:
        best_names.append(("Best single experiment", best_full_run(single_names)))
    if ensemble_names:
        best_names.append(("Best ensemble", best_full_run(ensemble_names)))

    lines = ["# Error analysis", ""]
    for title, name in best_names:
        frame = enriched[name].copy()
        frame["_gold"] = frame["answer"].astype(str).str.strip()
        frame["_pred"] = frame["pred"].map(normalize)
        wrong = frame[frame["_pred"] != frame["_gold"]].copy()
        wrong["_typical_match"] = [match_typical_error(p, raw) for p, raw in zip(
            wrong["_pred"], wrong["typical_errors"])]
        typical_count = int((wrong["_typical_match"] != "").sum())
        format_count = sum(same_value(p, gold) for p, gold in zip(wrong["_pred"], wrong["_gold"]))
        code_rows = frame.get("code_ok")
        if code_rows is None:
            code_failure = "N/A (not a PoT run)"
        else:
            failed = code_rows.astype(str).str.lower().isin(("false", "0", "no"))
            code_failure = _share(int(failed.sum()), len(frame))

        lines.extend([
            f"## {title}: `{name}` ({score(frame)[0]:.4f} accuracy)",
            "",
            f"- Wrong predictions matching a value in that row's `typical_errors`: "
            f"{_share(typical_count, len(wrong))}",
            f"- Right value in the wrong format (`Fraction(pred) == Fraction(gold)`): "
            f"{_share(format_count, len(wrong))}",
            f"- PoT rows where code failed: {code_failure}",
            "",
            "### Example errors",
            "",
            "| statement | gold | pred | matched typical error |",
            "|---|---|---|---|",
        ])
        for row in wrong.head(8).to_dict("records"):
            lines.append(f"| {md_cell(row['statement'][:120])} | {md_cell(row['_gold'])} | "
                         f"{md_cell(row['_pred'])} | {md_cell(row['_typical_match'])} |")
        lines.append("")
    report = "\n".join(lines)
    (out_dir / "error_analysis.md").write_text(report, encoding="utf-8")
    return summary, table, report


def _share(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "0/0 (n/a)"


def _experiment_id(path, root):
    relative = path.relative_to(root)
    stem = path.stem[:-4] if path.stem.endswith("_val") else path.stem
    return "__".join((*relative.parts[:-1], stem))


def _discover_data_dir():
    local = Path("data") / "train.csv"
    if local.exists():
        return local.parent
    kaggle_input = Path("/kaggle/input")
    candidates = sorted(kaggle_input.glob("**/train.csv")) if kaggle_input.exists() else []
    preferred = [p for p in candidates if "ukrainian-school-math-slm-hw4-ucu-ai-2026" in p.as_posix()]
    return (preferred or candidates)[0].parent if preferred or candidates else None


def _load_metadata(data_dir):
    if data_dir is None:
        return None
    path = Path(data_dir) / "train.csv"
    if not path.exists():
        raise FileNotFoundError(f"training data not found: {path}")
    frame = read_csv(path)
    return frame[[column for column in ("id", "statement", "typical_errors") if column in frame]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds-dir", default="results/val_preds")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--data-dir", default=None, help="optional directory containing train.csv")
    args = parser.parse_args()

    preds_dir = Path(args.preds_dir)
    paths = sorted(preds_dir.rglob("*_val.csv"))
    if not paths:
        raise SystemExit(f"no *_val.csv in {preds_dir}")
    frames = {_experiment_id(path, preds_dir): read_csv(path) for path in paths}
    metadata = _load_metadata(args.data_dir or _discover_data_dir())
    if metadata is not None:
        raw_errors = metadata.get("typical_errors", pd.Series(dtype=str))
    else:
        raw_errors = pd.concat([frame.get("typical_errors", pd.Series(dtype=str))
                                for frame in frames.values()], ignore_index=True)
    examples = [str(value) for value in raw_errors if str(value).strip()][:2]
    print("typical_errors examples:")
    for value in examples:
        print(f"  {value[:220]!r}")
    if not examples:
        print("  unavailable (training metadata not found)")

    summary, _, _ = analyze_predictions(frames, args.out_dir, metadata)
    print(summary.head(8).round(4).to_string(index=False))
    if len(summary) > 8:
        print(f"... {len(summary) - 8} more experiments in summary.csv")
    print(f"written: {args.out_dir}/summary.csv, per_skill.csv, error_analysis.md, "
          f"figures/per_skill_heatmap.png")


if __name__ == "__main__":
    main()
