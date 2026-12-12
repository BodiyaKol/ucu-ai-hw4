# Error analysis

Best experiment: **m2_cot_gemma**, val accuracy 0.8867 (34 wrong of 300).

## Raw `typical_errors` (format check)

- `[{"id": "add_instead", "value": "29", "explanation": "Схоже, швидкість і час додано. Але це різні величини. Шлях, швидкість і час пов'язані множенням або діленням."}, {"id": "divide_instead", "value": "27/2", "explanation": "Схоже, швидкість поділено на час. Щоб знайти шлях, швидкість множать на час руху."}]`
- `[{"id": "multiply_instead", "value": "2700", "explanation": "Схоже, дані перемножено, хоча шукану величину знаходять діленням. Згадай, як пов'язані шлях, швидкість і час."}]`

## Wrong predictions

- pred matches a number from the row's typical_errors: 4/34 (11.8%)
- right value in the wrong format (Fraction(pred) == Fraction(gold)): 0/34 (0.0%)

## Example errors

| statement | gold | pred |
|---|---|---|
| Обчисли: 4,6 + 7,8 | 12.4 | 25 |
| Обчисли: 926 : 1000 | 463/500 | 0.0926 |
| Округли число 599659 до сотень. | 599700 | 600000 |
| Знайди найменше спільне кратне чисел 21 і 18. | 126 | 42 |
| Скороти дріб 100/140 повністю. Який чисельник має скорочений дріб? | 5 | 5/7 |
