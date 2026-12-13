import pandas as pd

from analyze_errors import analyze_predictions, match_typical_error


def make_frame(preds):
    return pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "skill": ["fractions", "fractions", "addition", "addition"],
        "pred": preds,
        "answer": ["1", "1/2", "4", "5"],
        "statement": ["A" * 130, "fraction", "sum", "last"],
        "typical_errors": [
            '[{"id":"add_instead","value":"2","explanation":"added terms"}]',
            "[]",
            '[{"id":"multiply","value":"3","explanation":"multiplied instead"}]',
            "[]",
        ],
        "code_ok": ["False", "True", "True", "True"],
    })


def test_match_typical_error_uses_structured_value_and_text():
    raw = '[{"id":"add_instead","value":"2","explanation":"added terms"}]'
    assert match_typical_error("2.0", raw) == "add_instead: added terms (value: 2)"
    assert match_typical_error("7", raw) == ""


def test_analyze_predictions_writes_metrics_and_error_report(tmp_path):
    frames = {
        "single_partial": make_frame(["1", "1/2", "4", "5"]).head(1),
        "single_pot": make_frame(["2", "0.5", "3", "5"]),
        "ens_demo": make_frame(["1", "0.5", "4", "5"]),
    }
    summary, per_skill, report = analyze_predictions(frames, tmp_path)

    assert summary.set_index("exp_id").loc["ens_demo", "accuracy"] == 0.75
    assert per_skill.loc["fractions", "n"] == 2
    assert "Best single experiment: `single_pot`" in report
    assert "Best ensemble: `ens_demo`" in report
    assert "1/3 (33.3%)" in report
    assert "1/4 (25.0%)" in report
    assert "added terms" in report
    assert len((tmp_path / "figures" / "per_skill_heatmap.png").read_bytes()) > 0
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "per_skill.csv").exists()
    assert (tmp_path / "error_analysis.md").exists()
    assert "A" * 121 not in report


def test_analyze_predictions_joins_statement_metadata_by_id(tmp_path):
    predictions = make_frame(["2", "1/2", "4", "5"]).drop(
        columns=["statement", "typical_errors", "code_ok"])
    metadata = make_frame(["0", "0", "0", "0"])[["id", "statement", "typical_errors"]]

    _, _, report = analyze_predictions({"single_cot": predictions}, tmp_path, metadata)

    assert "add_instead: added terms (value: 2)" in report
    assert "A" * 120 in report