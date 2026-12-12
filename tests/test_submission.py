import pandas as pd
import pytest

from src.submission import make_submission, validate_submission

SAMPLE = pd.DataFrame({"id": ["c", "a", "b"], "answer": ["0", "0", "0"]})


def make_sub():
    preds = pd.DataFrame({"id": ["a", "c"], "pred": ["3/4", "12"]})
    return make_submission(preds, SAMPLE)


def test_make_submission_fills_missing_and_keeps_order():
    sub = make_sub()
    assert sub["id"].tolist() == ["c", "a", "b"]
    assert sub["answer"].tolist() == ["12", "3/4", "0"]
    validate_submission(sub, SAMPLE)


def test_validate_fails_on_wrong_order():
    sub = make_sub().iloc[::-1].reset_index(drop=True)
    with pytest.raises(AssertionError):
        validate_submission(sub, SAMPLE)


def test_validate_fails_on_duplicate_id():
    sub = pd.DataFrame({"id": ["c", "a", "a"], "answer": ["1", "2", "3"]})
    with pytest.raises(AssertionError):
        validate_submission(sub, SAMPLE)


def test_validate_fails_on_extra_column():
    sub = make_sub().assign(extra=1)
    with pytest.raises(AssertionError):
        validate_submission(sub, SAMPLE)
