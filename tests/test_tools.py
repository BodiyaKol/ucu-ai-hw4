import pytest

from src.answer import normalize
from src.tools import extract_code, format_number, pot_pred, run_code


def test_extract_code_last_python_block():
    text = "```python\nprint(1)\n```\nтекст\n```python\nprint(2)\n```"
    assert extract_code(text) == "print(2)"


def test_extract_code_generic_block_and_none():
    assert extract_code("```\nx = 3\nprint(x)\n```") == "x = 3\nprint(x)"
    assert extract_code("no code here") is None
    assert extract_code("") is None


def test_extract_code_unclosed_block():
    assert extract_code("```python\nprint(7)") == "print(7)"


def test_run_code_ok():
    assert run_code("print('debug')\nprint(2 + 3)") == "5"


def test_run_code_syntax_error():
    assert run_code("print(2 +") is None


def test_run_code_timeout():
    assert run_code("while True:\n    pass", timeout=1) is None


def test_run_code_fraction_print():
    assert run_code("from fractions import Fraction\nprint(Fraction(6, 8))") == "3/4"


@pytest.mark.parametrize("raw, expected", [
    ("0.30000000000000004", "0.3"),
    ("3/4", "3/4"),
    ("7.5", "7.5"),
    ("12", "12"),
])
def test_format_number(raw, expected):
    assert normalize(format_number(raw)) == expected


def test_format_number_none():
    assert format_number(None) is None


def test_pot_pred_runs_code():
    assert pot_pred("```python\nprint(0.1 + 0.2)\n```") == ("0.3", True)


def test_pot_pred_falls_back_to_answer_line():
    assert pot_pred("```python\nprint(1/0)\n```\nВідповідь: 4") == ("4", False)
