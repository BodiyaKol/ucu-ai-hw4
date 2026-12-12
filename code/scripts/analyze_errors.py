import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from src.answer import find_numbers, normalize
from src.data import load_protocol, load_split, read_csv
from src.eval import score

RESULTS = Path("results")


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    paths = sorted(Path(args.out_dir).glob("*_val.csv"))
    if not paths:
        raise SystemExit(f"no *_val.csv in {args.out_dir}")
    protocol = load_protocol(args.protocol)
    protocol["data_dir"] = args.data_dir
    val = load_split(protocol)[1]

    frames, summary, per_skill = {}, [], {}
    for path in paths:
        exp_id = path.name[:-len("_val.csv")]
        df = read_csv(path)
        frames[exp_id] = df
        accuracy, skill_table = score(df)
        per_skill[exp_id] = skill_table["acc"]
        row = {
            "exp_id": exp_id,
            "accuracy": accuracy,
            "n": len(df),
        }
        if "raw" in df:  # ensemble outputs have no raw text
            row["empty_rate"] = float((df["raw"].str.strip() == "").mean())
            row["no_answer_rate"] = float((~df["raw"].str.lower().str.contains("відповідь")).mean())
        if "code_ok" in df:
            row["code_ok_rate"] = float((df["code_ok"] == "True").mean())
        summary.append(row)

    summary = pd.DataFrame(summary).sort_values("accuracy", ascending=False)
    table = pd.DataFrame(per_skill).sort_index()
    table.insert(0, "n", val["skill"].value_counts().reindex(table.index).fillna(0).astype(int))

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    table.to_csv(RESULTS / "per_skill.csv", index_label="skill")
    plot_heatmap(table.drop(columns="n"), RESULTS / "figures" / "per_skill_heatmap.png")

    # error analysis for the best experiment
    best = summary.iloc[0]
    df = frames[best["exp_id"]].merge(val[["id", "statement", "typical_errors"]], on="id", how="left")
    df[["statement", "typical_errors"]] = df[["statement", "typical_errors"]].fillna("")
    wrong = df[df["pred"].map(normalize) != df["answer"].str.strip()]
    n_wrong = len(wrong)

    te_examples = val.loc[val["typical_errors"].str.strip() != "", "typical_errors"].head(2).tolist()
    in_typical = sum(normalize(p) in set(find_numbers(t))
                     for p, t in zip(wrong["pred"], wrong["typical_errors"]))
    wrong_format = sum(same_value(normalize(p), g.strip())
                       for p, g in zip(wrong["pred"], wrong["answer"]))

    def share(k):
        return f"{k}/{n_wrong} ({k / n_wrong:.1%})" if n_wrong else "0/0"

    lines = [
        "# Error analysis",
        "",
        f"Best experiment: **{best['exp_id']}**, val accuracy {best['accuracy']:.4f} "
        f"({n_wrong} wrong of {len(df)}).",
        "",
        "## Raw `typical_errors` (format check)",
        "",
        *[f"- `{md_cell(t)}`" for t in te_examples],
        "",
        "## Wrong predictions",
        "",
        f"- pred matches a number from the row's typical_errors: {share(in_typical)}",
        f"- right value in the wrong format (Fraction(pred) == Fraction(gold)): {share(wrong_format)}",
        "",
        "## Example errors",
        "",
        "| statement | gold | pred |",
        "|---|---|---|",
        *[f"| {md_cell(r['statement'][:120])} | {md_cell(r['answer'])} | {md_cell(r['pred'])} |"
          for r in wrong.head(5).to_dict("records")],
        "",
    ]
    (RESULTS / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary.round(4).to_string(index=False))
    print("\ntypical_errors examples:")
    for t in te_examples:
        print(f"  {t[:200]!r}")
    print(f"\nbest={best['exp_id']} wrong={n_wrong} in_typical_errors={share(in_typical)} "
          f"wrong_format={share(wrong_format)}")
    print(f"written: {RESULTS}/summary.csv, per_skill.csv, error_analysis.md, "
          f"figures/per_skill_heatmap.png")


if __name__ == "__main__":
    main()
