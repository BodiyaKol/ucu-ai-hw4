# Gemma has no system role, so the instruction is placed inside the user message.
COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй коротко крок за кроком, "
    "перевір обчислення. В останньому рядку напиши лише: Відповідь: <число>\n"
    "Формат числа: ціле без пробілів (1220), десятковий дріб з крапкою без зайвих нулів (3.5), "
    "звичайний дріб як a/b у нескоротному вигляді (9/10). Без одиниць виміру.\n\n"
    "Задача: {statement}"
)

PROMPTS = {
    "cot": COT,
}


def build_messages(statement, strategy):
    if strategy not in PROMPTS:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {sorted(PROMPTS)}")
    return [{"role": "user", "content": PROMPTS[strategy].format(statement=statement)}]
