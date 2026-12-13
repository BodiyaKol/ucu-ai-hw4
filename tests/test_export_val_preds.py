import pandas as pd

from export_val_preds import export_val_preds


def test_export_val_preds_preserves_relative_paths_and_drops_raw(tmp_path):
    in_dir = tmp_path / "outputs"
    out_dir = tmp_path / "val_preds"
    source = in_dir / "m3" / "model_val.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame({
        "id": ["2", "1"], "skill": ["fractions", "addition"],
        "pred": ["3/4", "5"], "answer": ["3/4", "5"],
        "code_ok": ["True", "False"], "raw": ["large text", "more text"],
    }).to_csv(source, index=False)
    pd.DataFrame({
        "id": ["x"], "skill": ["addition"], "pred": ["1"], "answer": ["1"],
        "raw": ["not retained"],
    }).to_csv(in_dir / "cot_val.csv", index=False)

    assert export_val_preds(in_dir, out_dir) == 2
    exported = pd.read_csv(out_dir / "m3" / "model_val.csv", dtype=str)
    assert exported.columns.tolist() == ["id", "skill", "pred", "answer", "code_ok"]
    assert exported["id"].tolist() == ["2", "1"]
    assert "large text" not in (out_dir / "m3" / "model_val.csv").read_text()
    assert pd.read_csv(out_dir / "cot_val.csv").columns.tolist() == ["id", "skill", "pred", "answer"]