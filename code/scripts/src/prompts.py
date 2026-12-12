import hashlib
import json
import random

# Gemma has no system role, so the instruction is placed inside the user message.
FORMAT = (
    "Формат числа: ціле без пробілів (1220), десятковий дріб з крапкою без зайвих нулів (3.5), "
    "звичайний дріб як a/b у нескоротному вигляді (9/10). Без одиниць виміру."
)

COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй коротко крок за кроком, "
    "перевір обчислення. В останньому рядку напиши лише: Відповідь: <число>\n"
    + FORMAT + "\n\nЗадача: {statement}"
)

ZERO_SHOT = (
    "Розв'яжи задачу з математики для 5 класу. Не пиши розв'язання, "
    "дай лише відповідь одним рядком: Відповідь: <число>\n"
    + FORMAT + "\n\nЗадача: {statement}"
)

POT = (
    "Розв'яжи задачу з математики для 5 класу за допомогою програми на Python. "
    "Напиши рівно один блок ```python ... ```, який обчислює відповідь і виводить через print() "
    "лише фінальне число. Для звичайних дробів використовуй fractions.Fraction "
    "(print(Fraction(3, 4)) виведе 3/4), для десяткових дробів — точну арифметику "
    "(decimal.Decimal), а не float. Якщо в задачі десяткові дроби, виведи десятковий дріб; "
    "якщо звичайні — звичайний дріб. Без одиниць виміру.\n"
    + FORMAT + "\n\nЗадача: {statement}"
)

# user turn for few-shot example problems (the instruction comes with the final problem)
EXAMPLE_USER = "Задача: {statement}"

PROMPTS = {
    "cot": COT,
    "zero_shot": ZERO_SHOT,
    "fewshot_cot": COT,
    "pot": POT,
}


def render_steps(steps):
    """Steps field as one line; accepts plain text or a JSON list of strings."""
    steps = (steps or "").strip()
    try:
        parsed = json.loads(steps)
        if isinstance(parsed, list):
            steps = " ".join(str(s).strip() for s in parsed)
    except ValueError:
        pass
    return steps


def example_answer(row):
    steps = render_steps(row["steps"])
    answer = f"Відповідь: {row['answer']}"
    return f"Кроки: {steps}\n{answer}" if steps else answer


def select_examples(pool, skill, problem_id, k, seed):
    """k train rows of the same skill, deterministic per (seed, problem id)."""
    candidates = pool[(pool["skill"] == skill) & (pool["id"] != problem_id)].sort_values("id")
    digest = int(hashlib.sha256(str(problem_id).encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed + digest)
    picked = rng.sample(range(len(candidates)), min(k, len(candidates)))
    return candidates.iloc[picked]


def build_messages(statement, strategy, fewshot_pool=None, skill=None, problem_id="",
                   k=3, seed=42):
    if strategy not in PROMPTS:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {sorted(PROMPTS)}")
    messages = []
    if strategy == "fewshot_cot":
        if fewshot_pool is None:
            raise ValueError("strategy 'fewshot_cot' needs fewshot_pool (train rows of the split)")
        for row in select_examples(fewshot_pool, skill, problem_id, k, seed).to_dict("records"):
            messages.append({"role": "user", "content": EXAMPLE_USER.format(statement=row["statement"])})
            messages.append({"role": "assistant", "content": example_answer(row)})
    messages.append({"role": "user", "content": PROMPTS[strategy].format(statement=statement)})
    return messages
