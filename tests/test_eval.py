import pandas as pd
import pytest

from src.eval import score


def test_score():
    df = pd.DataFrame({
        "skill": ["a", "a", "b", "b"],
        "answer": ["1", "3/4", "2.5", "7"],
        "pred": ["1.0", "6/8", "2,50", "8"],
    })
    accuracy, per_skill = score(df)

    assert accuracy == pytest.approx(0.75)
    assert list(per_skill.columns) == ["acc", "n"]
    assert list(per_skill.index) == ["b", "a"]  # sorted by acc ascending
    assert per_skill.loc["a", "acc"] == pytest.approx(1.0)
    assert per_skill.loc["b", "acc"] == pytest.approx(0.5)
    assert per_skill["n"].tolist() == [2, 2]
