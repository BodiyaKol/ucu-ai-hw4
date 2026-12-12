from pathlib import Path

import pytest

from src.data import load_split
from src.prompts import FORMAT, PROMPTS, build_messages

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def split():
    train, val = load_split({"data_dir": FIX, "split_path": FIX / "val_ids.csv"})
    return train, val


@pytest.mark.parametrize("strategy", sorted(PROMPTS))
def test_each_strategy_builds_messages(strategy, split):
    train, val = split
    row = val.iloc[0]
    messages = build_messages(row["statement"], strategy, fewshot_pool=train,
                              skill=row["skill"], problem_id=row["id"])
    assert messages[-1]["role"] == "user"
    assert row["statement"] in messages[-1]["content"]
    assert FORMAT in messages[-1]["content"]


def test_unknown_strategy_and_missing_pool():
    with pytest.raises(ValueError):
        build_messages("x", "nope")
    with pytest.raises(ValueError):
        build_messages("x", "fewshot_cot")


def test_fewshot_uses_only_train_rows_of_same_skill(split):
    train, val = split
    for row in val.to_dict("records"):
        messages = build_messages(row["statement"], "fewshot_cot", fewshot_pool=train,
                                  skill=row["skill"], problem_id=row["id"], k=2, seed=42)
        examples = messages[:-1]
        assert len(examples) == 4  # 2 x (user, assistant)
        assert [m["role"] for m in examples] == ["user", "assistant"] * 2
        same_skill = train.loc[train["skill"] == row["skill"], "statement"].tolist()
        for m in examples[::2]:
            assert any(s in m["content"] for s in same_skill)
            assert not any(s in m["content"] for s in val["statement"])
        for m in examples[1::2]:
            assert m["content"].splitlines()[-1].startswith("Відповідь: ")


def test_fewshot_is_deterministic(split):
    train, val = split
    row = val.iloc[0]
    kwargs = dict(fewshot_pool=train, skill=row["skill"], problem_id=row["id"], k=2, seed=42)
    assert build_messages(row["statement"], "fewshot_cot", **kwargs) == \
        build_messages(row["statement"], "fewshot_cot", **kwargs)
