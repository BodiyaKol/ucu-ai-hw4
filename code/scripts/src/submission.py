import pandas as pd


def make_submission(pred_df, sample_df):
    preds = dict(zip(pred_df["id"], pred_df["pred"]))
    sub = pd.DataFrame({"id": sample_df["id"].tolist()})
    sub["answer"] = sub["id"].map(preds).fillna("0").astype(str).str.strip()
    sub.loc[sub["answer"] == "", "answer"] = "0"
    return sub


def validate_submission(sub, sample):
    assert list(sub.columns) == ["id", "answer"], \
        f"columns must be ['id', 'answer'], got {list(sub.columns)}"
    assert sub["id"].is_unique, \
        f"duplicate ids: {sub.loc[sub['id'].duplicated(), 'id'].head(5).tolist()}"
    assert len(sub) == len(sample), f"expected {len(sample)} rows, got {len(sub)}"
    assert sub["id"].tolist() == sample["id"].tolist(), \
        "ids differ from sample_submission (set or order)"
    n_empty = int((sub["answer"].astype(str).str.strip() == "").sum())
    assert n_empty == 0, f"{n_empty} empty answers"
