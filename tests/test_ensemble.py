import pandas as pd

from ensemble import ensemble_predictions, save_val_analysis_csv


def frame(preds, ids=("a", "b", "c")):
    return pd.DataFrame({"id": list(ids), "skill": ["s"] * len(ids), "pred": preds})


def test_majority_vote_with_normalization():
    out = ensemble_predictions([
        frame(["1", "2", "3/4"]),
        frame(["1", "5", "6/8"]),  # 6/8 normalizes to 3/4
        frame(["7", "5.0", "3/4"]),  # 5.0 normalizes to 5
    ])
    assert out["pred"].tolist() == ["1", "5", "3/4"]
    assert out["preds_all"].tolist() == ["1|1|7", "2|5|5", "3/4|3/4|3/4"]


def test_tie_goes_to_first_exp():
    out = ensemble_predictions([frame(["4"], ids=["a"]), frame(["9"], ids=["a"])])
    assert out["pred"].tolist() == ["4"]


def test_missing_id_is_ignored():
    out = ensemble_predictions([frame(["0", "2", "3"]), frame(["8", "9"], ids=["a", "b"])])
    assert out["pred"].tolist() == ["8", "2", "3"]  # "0" failure ignored; c only in first
    assert out["id"].tolist() == ["a", "b", "c"]


def test_save_val_analysis_csv_is_compact(tmp_path):
    out = frame(["3"], ids=["a"]).assign(answer=["3"], raw=["private model text"])
    save_val_analysis_csv(out, "ens_demo", tmp_path)
    saved = pd.read_csv(tmp_path / "ens_demo_val.csv", dtype=str)
    assert saved.columns.tolist() == ["id", "skill", "pred", "answer"]
    assert saved.iloc[0].tolist() == ["a", "s", "3", "3"]
