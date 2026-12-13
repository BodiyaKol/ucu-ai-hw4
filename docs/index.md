---
layout: default
title: Ukrainian School Math SLM (UCU AI 2026 HW4)
---

# Ukrainian School Math SLM (UCU AI 2026 HW4)

## Title & Links

**Репозиторій:** https://github.com/BodiyaKol/ucu-ai-hw4  
**Змагання:** https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026  
**LoRA-моделі:** https://huggingface.co/Bodiya/gemma-3-4b-it-ukr-math-lora та https://huggingface.co/Bodiya/mamaylm-gemma-3-4b-ukr-math-lora

## 1. Задача та дані

Мета — розв’язувати українські текстові задачі з математики рівня 5 класу й повертати машинно-перевірювану числову відповідь. Набір містить 1526 train і 3561 test задач, розподілених за 29 навичками; ліцензія даних — CC BY 4.0. Основна метрика — exact-match accuracy після канонічної нормалізації: цілі числа записуються без розділювачів (`1220`), десяткові — з крапкою та без зайвих нулів (`3.5`), звичайні дроби — нескоротними (`9/10`). Формати не є взаємозамінними: `0.5` не дорівнює `1/2` для метрики, навіть якщо значення математично однакове.

## 2. Протокол валідації

Із `train.csv` стратифіковано за `skill` виділено 300 задач; використовувалися `seed=42` і зафіксований список `splits/val_ids.csv`. Решта 1226 train прикладів доступна для навчання та демонстрацій, але не для оцінювання. Такий протокол дає корисний локальний сигнал: для `m2_cot_mamay` отримано 0.8367 validation accuracy проти 0.83426 public і 0.83754 private Kaggle LB. Це близький збіг на одному конкретному запуску, а не гарантія однакового ранжування для будь-якої моделі.

Усі baseline і ensemble порівнювались на тих самих 300 ID та з тією самою `normalize()` функцією; це робить різницю між prompting-стратегіями інтерпретованою. Split формується лише з train-частини competition data, а test використовується тільки для submission. Для SFT teacher також бачить лише train-part після віднімання validation IDs. Така дисципліна особливо важлива тут: демонстрації CoT містять правильні відповіді й без ізоляції могли б прямо розкрити оцінювані приклади.

## 3. Інфраструктура та подолані проблеми

Обчислення виконувались на Kaggle з двома NVIDIA T4 по 16 GB. Для Gemma 3 `bf16` не використовувався, а прямий `fp16` у vLLM спричиняв overflow. Інші спроби також не підійшли: vLLM `fp32` зупинявся через Triton shared-memory вимогу 80 KB за доступних 64 KB; vLLM `fp16` був заблокований через Gemma 3; Hugging Face `fp32` завершувався CUDA OOM. Робочим шляхом став Unsloth з сумісним завантаженням моделі. Важкі експерименти розподілялись між двома GPU, а inference автоматично зменшував batch удвічі після CUDA OOM, аж до успішного повтору або одиничного прикладу.

## 4. Prompting-експерименти

Порівняно zero-shot, CoT, three-shot CoT і PoT для Gemma та MamayLM. Короткі покрокові інструкції CoT дали найбільший приріст над zero-shot: Gemma зріс з 0.6833 до 0.8867, MamayLM — з 0.7167 до 0.8367. Додавання трьох демонстрацій погіршило результат до 0.8200 і 0.8267 відповідно; для багатьох простих обчислень приклади відволікали від стислого прямого розв’язання. PoT залишився конкурентним: 0.8733 для Gemma та 0.8800 для MamayLM. Код виконався у 97.3% і 96.7% випадків відповідно, а програмний та мовний підходи мали частково різні помилки.

## 5. Self-Consistency та ансамблювання

Self-Consistency для PoT з `n=5`, `T=0.7` дала 0.8767 проти 0.8733 для greedy Gemma PoT: приріст невеликий відносно п’ятикратної вартості генерації. Кращий компроміс дав majority vote трьох різнорідних систем — `m3_pot_gemma`, `m3_pot_mamay`, `m2_cot_mamay`: 0.9033 validation, 0.88576 public і 0.88728 private LB. Окреме виправлення float-артефактів у `answer.py` округлює десяткові записи з більш ніж шістьма цифрами після крапки до шести перед нормалізацією. Це підняло ансамбль до 0.9233 validation та 0.91198/0.91135 public/private LB. Ваги та відбір систем підбирались на `val`, тому оцінка може бути оптимістичною.

## 6. Fine-Tuning (LoRA SFT дистиляція)

Teacher — `Qwen/Qwen3-4B-Instruct-2507`, `n=4`, `T=0.7`, `enable_thinking=False`. Генерація обмежена лише 1226 train-прикладами; кожне рішення зберігається тільки тоді, коли витягнута відповідь збігається з gold, і для задачі залишається найкоротше правильне рішення. Validation рядки не використовуються ані для teacher data, ані для SFT. На `google/gemma-3-4b-it` і MamayLM застосовується LoRA `r=16`, `alpha=16`, усі цільові attention/MLP linear projections, два epochs, `lr=2e-4`, `seed=42`. Результати M6 доповнюються після завершення kernel: teacher solved share `99.4%`, збережено `1219` рішень; Gemma validation `0.9667`, MamayLM `0.9767`. [Картка adapter-а](https://huggingface.co/Bodiya/gemma-3-4b-it-ukr-math-lora).

## 7. Аналіз помилок

Для `m2_cot_gemma` з accuracy 0.8867 чотири з 34 помилок (11.8%) збіглись зі значеннями у `typical_errors`; один приклад — пошук НСД замість НСК. У `ens_pot2_cot_fix2` з 0.9233 це чотири з 23 помилок (17.4%), переважно відкидання цифр замість округлення вгору. Ще одна помилка (4.3%) — правильне значення у неканонічному форматі: `0.926` замість `463/500`. Найскладніші для ансамблю навички — округлення `N-ROUND` (0.500), ділення з остачею `N-DIVREM` і маса `U-MASS` (по 0.636), мішані дроби `F-MIXED` (0.714), НСК `N-LCM` (0.750). Ці оцінки базуються на невеликих групах по 7–12 прикладів.

## 8. Фінальна система та відтворюваність

Для Kaggle відібрано `submission_ens_pot2_cot_fix.csv` (float-normalized ensemble) та `submission_ens_pot2_cot.csv` (початковий варіант). Kernels для побудови двох test-потоків відтворюються командами нижче; локальна команда ансамблю використовує збережені val/test CSV та sample_submission для правильного порядку ID. Вихідні скрипти, YAML-конфіги, validation predictions і метрики зберігаються в репозиторії. Для нового запуску слід використовувати ту саму версію `splits/val_ids.csv`, оскільки зміна split змінює і навчальну частину, і порівнюваність результатів.

Для перевірки локально потрібні Python залежності з `requirements.txt`; inference на Kaggle встановлює Unsloth окремо та запускає GPU jobs незалежними процесами, щоб звільняти пам’ять між моделями. `m3` jobs виконують prompt-baselines паралельними GPU queues, `sub1` і `sub2` будують test predictions для різних систем, а `ensemble.py` узгоджує голоси та відновлює sample submission порядок. Файли `results/val_preds/` містять компактні відтворювані validation виходи без сирого тексту генерації.

```bash
kaggle kernels push -p kaggle/sub1
kaggle kernels push -p kaggle/sub2
python code/scripts/ensemble.py --name pot2_cot_fix \
  --exps m3_pot_gemma m3_pot_mamay m2_cot_mamay \
  --val-dir outputs/val_fix2 \
  --test-dir outputs/sub1 outputs/sub2 \
  --sample outputs/sub1/submission_m2_cot_mamay.csv
```

## 9. Обмеження та висновки

Validation має лише 300 прикладів, тому результат має орієнтовний шум близько ±2–3 процентних пунктів; одна відповідь змінює accuracy на 0.33 пункту, а оцінки навичок із 7–12 прикладами ще шумніші. Відбір моделей і налаштування ансамблю спиралися на цей самий `val`, отже leaderboard — важлива незалежна перевірка, але він теж може мати інший розподіл. LoRA-результати не слід інтерпретувати до завершення M6 та заповнення placeholders. Практичний висновок базових запусків: короткий CoT і різноманітний ансамбль дають кращий баланс якості та вартості, а точна нормалізація відповіді є частиною моделі оцінювання, не косметичною постобробкою.

## 10. Посилання

- Sumyk & Kosovan (2026), [Ukrainian School Math SLM — UCU AI 2026 HW4](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026).
- Моделі: [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it), [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- Інструменти: [Unsloth](https://github.com/unslothai/unsloth), [vLLM](https://github.com/vllm-project/vllm), [наш LoRA adapter](https://huggingface.co/Bodiya/gemma-3-4b-it-ukr-math-lora).
- Під час розробки використовувались AI coding assistants: Claude, Gemini та GitHub Copilot.

## Додаток (Appendix)

### Порівняння експериментів

| Експеримент | Модель / стратегія | Val accuracy | Public LB | Private LB |
|---|---|---:|---:|---:|
| `m3_zero_shot_gemma` | Gemma / zero-shot | 0.6833 | — | — |
| `m3_zero_shot_mamay` | MamayLM / zero-shot | 0.7167 | — | — |
| `m2_cot_gemma` | Gemma / CoT | 0.8867 | — | — |
| `m2_cot_mamay` | MamayLM / CoT | 0.8367 | 0.83426 | 0.83754 |
| `m3_fewshot_cot_gemma` | Gemma / 3-shot CoT | 0.8200 | — | — |
| `m3_fewshot_cot_mamay` | MamayLM / 3-shot CoT | 0.8267 | — | — |
| `m3_pot_gemma` | Gemma / PoT | 0.8733 | — | — |
| `m3_pot_mamay` | MamayLM / PoT | 0.8800 | — | — |
| `m4_sc5_pot_gemma` | Gemma / PoT SC, `n=5` | 0.8767 | — | — |
| `ens_pot2_cot` | 3-system majority vote | 0.9033 | 0.88576 | 0.88728 |
| `ens_pot2_cot_fix2` | Majority vote + float fix | 0.9233 | 0.91198 | 0.91135 |
| `m6_sft_cot_gemma` | Gemma / LoRA SFT | 0.9667 | — | — |
| `m6_sft_cot_mamay` | MamayLM / LoRA SFT | 0.9767 | — | — |

### Per-skill accuracy: `ens_pot2_cot_fix2`

| Навичка | n | Accuracy |
|---|---:|---:|
| `AVG` | 12 | 1.000 |
| `D-ADD` | 11 | 1.000 |
| `D-MUL10` | 12 | 0.917 |
| `D-SUB` | 12 | 1.000 |
| `EQ-ADD-SUB` | 12 | 1.000 |
| `EQ-MUL` | 11 | 1.000 |
| `F-MIXED` | 7 | 0.714 |
| `F-REDUCE` | 11 | 0.818 |
| `G-AREA` | 3 | 1.000 |
| `G-PERIM` | 3 | 1.000 |
| `G-VOL` | 8 | 1.000 |
| `MOTION` | 12 | 1.000 |
| `N-ADD-MULTI` | 12 | 1.000 |
| `N-DIV-MULTI` | 11 | 1.000 |
| `N-DIVREM` | 11 | 0.636 |
| `N-DIVTEST` | 12 | 1.000 |
| `N-GCD` | 10 | 1.000 |
| `N-LCM` | 8 | 0.750 |
| `N-MUL-MULTI` | 12 | 1.000 |
| `N-ORDER` | 12 | 1.000 |
| `N-POWER` | 8 | 1.000 |
| `N-ROUND` | 12 | 0.500 |
| `N-SUB-MULTI` | 12 | 1.000 |
| `P-PCT` | 11 | 0.909 |
| `U-LEN` | 11 | 0.909 |
| `U-MASS` | 11 | 0.636 |
| `U-TIME` | 10 | 1.000 |
| `WORD-1` | 11 | 1.000 |
| `WORD-2` | 12 | 1.000 |

### Heatmap

![Validation accuracy per skill and experiment](assets/per_skill_heatmap.png)