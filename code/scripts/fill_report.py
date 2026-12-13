"""Fill M6 result placeholders in the report and model card."""
import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT_FILES = ("README.md", "docs/index.md", "results/model_card.md")
ALIASES = {
    "teacher_kept": {"teacher_kept_n", "kept_n", "kept_count"},
    "teacher_pct": {"teacher_solved_pct", "solved_pct", "solved_share_pct"},
    "ft_gemma": {"val_ft_gemma", "ft_gemma", "gemma_val_accuracy"},
    "ft_mamay": {"val_ft_mamay", "ft_mamay", "mamay_val_accuracy"},
}


def _walk_dict(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key).lower(), item
            yield from _walk_dict(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dict(item)


def read_m6_metrics(metrics_dir):
    metrics_dir = Path(metrics_dir)
    values = {}
    if not metrics_dir.exists():
        return values
    for path in sorted(metrics_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        flattened = list(_walk_dict(data))
        for key, value in flattened:
            for name, aliases in ALIASES.items():
                if key in aliases and value is not None:
                    values.setdefault(name, value)

        teacher = data.get("teacher")
        if isinstance(teacher, dict):
            kept = teacher.get("kept", teacher.get("kept_n"))
            solved = teacher.get("solved", teacher.get("n_solved"))
            problems = teacher.get("problems", teacher.get("n_problems"))
            if kept is not None:
                values.setdefault("teacher_kept", kept)
            if solved is not None and problems:
                values.setdefault("teacher_pct", 100 * float(solved) / float(problems))

        lower_name = path.name.lower()
        if "m6_sft_cot_gemma" in lower_name or "ft_gemma" in lower_name:
            accuracy = data.get("accuracy", data.get("val_accuracy"))
            if accuracy is not None:
                values.setdefault("ft_gemma", accuracy)
        if "m6_sft_cot_mamay" in lower_name or "ft_mamay" in lower_name:
            accuracy = data.get("accuracy", data.get("val_accuracy"))
            if accuracy is not None:
                values.setdefault("ft_mamay", accuracy)
    return values


def _format_pct(value):
    if isinstance(value, str) and "%" in value:
        return value
    number = float(value)
    return f"{number * 100:.1f}%" if abs(number) <= 1 else f"{number:.1f}%"


def _format_score(value):
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def fill_reports(root=ROOT, metrics_dir=None, teacher_kept=None, teacher_pct=None,
                 ft_gemma=None, ft_mamay=None):
    root = Path(root)
    discovered = read_m6_metrics(metrics_dir or root / "outputs" / "m6_all")
    values = {
        "TEACHER_KEPT_N": teacher_kept if teacher_kept is not None else discovered.get("teacher_kept"),
        "TEACHER_SOLVED_PCT": teacher_pct if teacher_pct is not None else discovered.get("teacher_pct"),
        "VAL_FT_GEMMA": ft_gemma if ft_gemma is not None else discovered.get("ft_gemma"),
        "VAL_FT_MAMAY": ft_mamay if ft_mamay is not None else discovered.get("ft_mamay"),
    }
    replacements = {}
    for placeholder, value in values.items():
        if value is not None:
            replacements[f"<{placeholder}>"] = (
                _format_pct(value) if placeholder == "TEACHER_SOLVED_PCT"
                else str(value) if placeholder == "TEACHER_KEPT_N"
                else _format_score(value)
            )

    changed = []
    for relative in REPORT_FILES:
        path = root / relative
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        updated = content
        for placeholder, value in replacements.items():
            updated = updated.replace(placeholder, value)
        if updated != content:
            path.write_text(updated, encoding="utf-8")
            changed.append(relative)
    all_content = "\n".join(
        (root / relative).read_text(encoding="utf-8")
        for relative in REPORT_FILES
        if (root / relative).is_file()
    )
    remaining = sorted(set(re.findall(
        r"<(?:TEACHER_SOLVED_PCT|TEACHER_KEPT_N|VAL_FT_GEMMA|VAL_FT_MAMAY)>", all_content)))
    return changed, remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-kept")
    parser.add_argument("--teacher-pct")
    parser.add_argument("--ft-gemma")
    parser.add_argument("--ft-mamay")
    parser.add_argument("--metrics-dir", default="outputs/m6_all")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    changed, remaining = fill_reports(
        root=args.root,
        metrics_dir=Path(args.metrics_dir) if Path(args.metrics_dir).is_absolute()
        else args.root / args.metrics_dir,
        teacher_kept=args.teacher_kept,
        teacher_pct=args.teacher_pct,
        ft_gemma=args.ft_gemma,
        ft_mamay=args.ft_mamay,
    )
    print(f"updated: {', '.join(changed) if changed else 'no report files changed'}")
    if remaining:
        print(f"still missing: {', '.join(remaining)}")


if __name__ == "__main__":
    main()