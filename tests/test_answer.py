import pytest

from src.answer import extract_answer, normalize


@pytest.mark.parametrize("text, expected", [
    ("Рахуємо... Відповідь: 1 220", "1220"),
    ("Відповідь: 17,70 см", "17.7"),
    ("Відповідь: 6/8", "3/4"),
    ("Відповідь: 4/2", "2"),
    ("Відповідь: 1 1/2", "3/2"),
    (r"Відповідь: \frac{9}{10}", "9/10"),
    ("**Відповідь:** 3.50", "3.5"),
    ("Відповідь: 25%", "25"),
    ("Відповідь: -0", "0"),
    ("Отже, 12 яблук", "12"),
    ("Відповідь: 5. Перевіримо ще раз. Відповідь: 7", "7"),
    ("", "0"),
    ("no numbers", "0"),
    (r"\boxed{42}", "42"),
])
def test_extract_and_normalize(text, expected):
    assert normalize(extract_answer(text)) == expected


@pytest.mark.parametrize("raw, expected", [
    ("5.0", "5"),
    ("0.50", "0.5"),
    ("10/4", "5/2"),
    ("1/0", "0"),
    ("7198.0000000000001847", "7198"),
    ("0.3333333333333333", "0.333333"),
    ("-12.34567891", "-12.345679"),
    ("12.345678", "12.345678"),
    ("-42", "-42"),
    ("6/8", "3/4"),
    ("abc", "0"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("canonical", ["3/4", "17.7", "1220"])
def test_normalize_idempotent(canonical):
    assert normalize(canonical) == canonical
    assert normalize(normalize(canonical)) == canonical
