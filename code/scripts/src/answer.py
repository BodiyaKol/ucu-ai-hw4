import re
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction

ANSWER_RE = re.compile(r"відповідь\s*:?", re.IGNORECASE)
NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")
LATEX_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
MIXED_RE = re.compile(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)")
# space / no-break space / narrow no-break space between digits, followed by exactly 3 digits
THOUSANDS_RE = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))")


def _mixed_to_improper(m):
    sign, whole, num, den = m.groups()
    return f"{sign}{int(whole) * int(den) + int(num)}/{den}"


def _clean(text):
    text = LATEX_FRAC_RE.sub(r"\1/\2", text)
    text = text.replace("\\boxed", "")
    for token in ("{", "}", "**", "$"):
        text = text.replace(token, "")
    text = MIXED_RE.sub(_mixed_to_improper, text)
    text = THOUSANDS_RE.sub("", text)
    return text


def _compact(number):
    return re.sub(r"\s+", "", number)


def extract_answer(text):
    if not text:
        return None
    markers = list(ANSWER_RE.finditer(text))
    if markers:
        m = NUMBER_RE.search(_clean(text[markers[-1].end():]))
        if m:
            return _compact(m.group(0))
    # no "Відповідь" (or no number after it): last number in the whole text
    numbers = NUMBER_RE.findall(_clean(text))
    return _compact(numbers[-1]) if numbers else None


def find_numbers(text):
    """All numbers in a text, cleaned and normalized (e.g. for parsing typical_errors)."""
    return [normalize(_compact(n)) for n in NUMBER_RE.findall(_clean(text or ""))]


def normalize(ans):
    if ans is None:
        return "0"
    s = str(ans).strip().replace(",", ".").replace("%", "")
    s = re.sub(r"\s+", "", s)
    if not s:
        return "0"
    try:
        if "/" in s:
            p, q = s.split("/", 1)
            f = Fraction(Fraction(p), Fraction(q))
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
        d = Decimal(s)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return "0"
    if not d.is_finite():
        return "0"
    if d.as_tuple().exponent < -6:
        with localcontext() as context:
            context.prec = max(context.prec, len(d.as_tuple().digits), d.adjusted() + 7)
            d = d.quantize(Decimal("0.000001"))
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")
