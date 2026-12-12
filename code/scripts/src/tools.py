import re
import subprocess
import sys
import tempfile

from src.answer import extract_answer, normalize

PY_BLOCK_RE = re.compile(r"```(?:python|py)[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
OPEN_PY_BLOCK_RE = re.compile(r"```(?:python|py)[^\n]*\n(.*)\Z", re.DOTALL | re.IGNORECASE)
PLAIN_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def extract_code(text):
    """Last ```python block, else last ``` block, else an unclosed ```python block (truncated output)."""
    if not text:
        return None
    blocks = PY_BLOCK_RE.findall(text) or ANY_BLOCK_RE.findall(text)
    if blocks:
        code = blocks[-1]
    else:
        m = OPEN_PY_BLOCK_RE.search(text)
        code = m.group(1) if m else ""
    return code.strip() or None


def run_code(code, timeout=5):
    """Run code in an isolated subprocess; return the last non-empty stdout line or None."""
    if not code:
        return None
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", code],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, cwd=tempfile.gettempdir(),
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else None


def format_number(s):
    """Round float noise like 0.30000000000000004 to 9 decimals; leave fractions and the rest as is."""
    if s is None:
        return None
    s = s.strip()
    if "/" in s:
        return s
    try:
        value = float(s)
    except ValueError:
        return s
    if ("." in s or "e" in s.lower()) and len(repr(value)) > 12:
        return f"{round(value, 9):.9f}"
    return s


def pot_pred(raw):
    """(pred, code_ok): run the program; if it gives no number, fall back to 'Відповідь' parsing."""
    value = format_number(run_code(extract_code(raw)))
    if value is not None and PLAIN_NUMBER_RE.fullmatch(value.replace(",", ".").replace(" ", "")):
        return normalize(value), True
    return normalize(extract_answer(raw)), False
