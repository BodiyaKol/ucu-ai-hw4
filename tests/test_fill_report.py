import json

from fill_report import fill_reports


def test_fill_reports_uses_metrics_and_updates_all_documents(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "outputs" / "m6_all").mkdir(parents=True)
    report_text = (
        "<TEACHER_SOLVED_PCT> <TEACHER_KEPT_N> "
        "<VAL_FT_GEMMA> <VAL_FT_MAMAY>\n"
    )
    for path in ("README.md", "docs/index.md", "results/model_card.md"):
        (tmp_path / path).write_text(report_text, encoding="utf-8")
    (tmp_path / "outputs" / "m6_all" / "metrics.json").write_text(json.dumps({
        "teacher_solved_pct": 0.875,
        "teacher_kept_n": 1073,
        "val_ft_gemma": 0.91,
        "val_ft_mamay": 0.89,
    }), encoding="utf-8")

    changed, remaining = fill_reports(root=tmp_path)

    assert len(changed) == 3
    assert remaining == []
    for path in ("README.md", "docs/index.md", "results/model_card.md"):
        assert (tmp_path / path).read_text(encoding="utf-8") == "87.5% 1073 0.9100 0.8900\n"


def test_fill_reports_preserves_unavailable_placeholders(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    text = "<TEACHER_KEPT_N> <VAL_FT_GEMMA>"
    (tmp_path / "README.md").write_text(text, encoding="utf-8")

    changed, remaining = fill_reports(root=tmp_path, teacher_kept=123)

    assert changed == ["README.md"]
    assert remaining == ["<VAL_FT_GEMMA>"]
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "123 <VAL_FT_GEMMA>"