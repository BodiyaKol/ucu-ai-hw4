import pytest

from src.vote import majority_vote


@pytest.mark.parametrize("preds, expected", [
    (["5", "5", "3"], "5"),
    (["0", "0", "0", "7"], "7"),  # failures ignored
    (["0", "0"], "0"),  # all failures
    (["3/4", "2", "2", "3/4"], "3/4"),  # tie -> first occurrence
    (["9"], "9"),
    ([], "0"),
])
def test_majority_vote(preds, expected):
    assert majority_vote(preds) == expected
