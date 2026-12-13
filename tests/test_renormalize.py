import pandas as pd

from renormalize import renormalize_dir


def test_renormalize_prediction_csvs(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    pd.DataFrame({
        "id": ["b", "a"],
        "pred": ["7198.0000000000001847", "0.3333333333333333"],
        "answer": ["12.34567891", "3/4"],
        "raw": ["first", "second"],
    }).to_csv(in_dir / "validation.csv", index=False)
    pd.DataFrame({
        "id": ["z", "x"],
        "answer": ["-12.34567891", "6/8"],
    }).to_csv(in_dir / "submission.csv", index=False)

    assert renormalize_dir(in_dir, out_dir) == 2
    validation = pd.read_csv(out_dir / "validation.csv", dtype=str, keep_default_na=False)
    submission = pd.read_csv(out_dir / "submission.csv", dtype=str, keep_default_na=False)
    assert validation.columns.tolist() == ["id", "pred", "answer", "raw"]
    assert validation["id"].tolist() == ["b", "a"]
    assert validation["pred"].tolist() == ["7198", "0.333333"]
    assert validation["answer"].tolist() == ["12.34567891", "3/4"]
    assert validation["raw"].tolist() == ["first", "second"]
    assert submission["answer"].tolist() == ["-12.345679", "3/4"]