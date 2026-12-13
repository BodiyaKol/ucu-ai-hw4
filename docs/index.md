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

Модель розв’язує українські текстові задачі з математики для 5 класу та повертає числову відповідь. Набір містить 1526 train і 3561 test задач із 29 навичок та поширюється за CC BY 4.0. Основна метрика, exact-match accuracy, порівнює канонічний запис відповіді: ціле число (`1220`), десятковий дріб (`3.5`) або нескоротний звичайний дріб (`9/10`). Для оцінювання записи `0.5` і `1/2` різні, хоча їхні значення однакові.

## 2. Протокол валідації

Для валідації з `train.csv` відібрано 300 задач зі стратифікацією за `skill`. Список ID збережено у `splits/val_ids.csv`, а `seed=42` фіксує відтворюваність вибірки. Після цього для навчання лишилося 1226 train прикладів. На `m2_cot_mamay` validation accuracy становила 0.8367; Kaggle LB дав 0.83426 public і 0.83754 private. Ці результати близькі в цьому запуску, але це не гарантує такого самого ранжування для інших моделей.

Усі baseline та ensemble оцінювалися на тих самих 300 ID через `normalize()`. Так можна порівнювати prompting-стратегії без відмінностей у split чи форматуванні відповідей. Валідаційні ID вилучаються з train-частини до SFT; test використовується лише для submission. Це запобігає витоку відповідей через CoT приклади.

## 3. Інфраструктура та подолані проблеми

Запуски виконувалися на двох Kaggle NVIDIA T4 по 16 GB. `bf16` не використовувався; Gemma 3 переповнювалася у `fp16` через vLLM. Інші варіанти теж не підійшли: vLLM `fp32` вимагав від Triton 80 KB shared memory за доступних 64 KB, vLLM `fp16` був заблокований для Gemma 3, а Hugging Face `fp32` завершувався CUDA OOM. Для інференсу та навчання використали Unsloth. GPU jobs запускалися паралельно, а при CUDA OOM inference зменшував batch удвічі й повторював спробу.

## 4. Prompting-експерименти

Для Gemma та MamayLM порівняли zero-shot, CoT, three-shot CoT і PoT. CoT підняв Gemma з 0.6833 до 0.8867, а MamayLM з 0.7167 до 0.8367. Три приклади знизили accuracy до 0.8200 і 0.8267 відповідно; на простих задачах вони відволікали від прямого обчислення. PoT дав 0.8733 для Gemma та 0.8800 для MamayLM. Код успішно виконався у 97.3% і 96.7% запусків. PoT і CoT також помилялися на різних типах задач.

## 5. Self-Consistency та ансамблювання

Для PoT Self-Consistency з `n=5`, `T=0.7` дала 0.8767; greedy Gemma PoT мала 0.8733. Такий приріст невеликий порівняно з п’ятикратною вартістю генерації. Majority vote систем `m3_pot_gemma`, `m3_pot_mamay` і `m2_cot_mamay` досяг 0.9033 validation, 0.88576 public і 0.88728 private LB. У `answer.py` довгі десяткові артефакти округлюються до шести знаків перед нормалізацією. Після цього ensemble отримав 0.9233 validation, 0.91198 public і 0.91135 private LB. Відбір систем і ваг налаштовували на `val`, тому ці результати можуть бути завищені.

## 6. Fine-Tuning (LoRA SFT дистиляція)

Для генерації використали `Qwen/Qwen3-4B-Instruct-2507` з `n=4`, `T=0.7` і `enable_thinking=False`. Генерація охопила 1226 train-прикладів. Рішення залишалися в наборі, лише якщо витягнута відповідь збігалася з gold; для кожної задачі зберігали найкоротшу правильну відповідь. Validation не потрапляв ні в teacher data, ні в SFT. Обидві моделі, `google/gemma-3-4b-it` і MamayLM, навчалися з LoRA `r=16`, `alpha=16`, на цільових attention/MLP linear projections, два epochs, `lr=2e-4`, `seed=42`. Teacher розв’язав `99.4%` задач, у датасеті лишилося `1219` рішень. Validation accuracy: Gemma `0.9667`, MamayLM `0.9767`. [Картка adapter-а](https://huggingface.co/Bodiya/gemma-3-4b-it-ukr-math-lora).

## 7. Аналіз помилок

У `m2_cot_gemma` з accuracy 0.8867 чотири з 34 помилок (11.8%) збіглися зі значеннями з `typical_errors`. Один приклад: модель знайшла НСД замість НСК. В `ens_pot2_cot_fix2` з accuracy 0.9233 таких помилок було чотири з 23 (17.4%); часто модель відкидала цифри замість округлення вгору. Ще одна помилка (4.3%) мала правильне значення, але неканонічний запис: `0.926` замість `463/500`. Найнижча accuracy ансамблю була на `N-ROUND` (0.500), `N-DIVREM` і `U-MASS` (по 0.636), `F-MIXED` (0.714) та `N-LCM` (0.750). У кожній з цих груп лише 7-12 прикладів.

## 8. Фінальна система та відтворюваність

Для Kaggle підготовлено `submission_ens_pot2_cot_fix.csv` (float-normalized ensemble) і `submission_ens_pot2_cot.csv` (початковий варіант). Команди нижче запускають kernels і збирають ансамбль із збережених val/test CSV. `sample_submission` задає порядок ID у фінальному файлі. Скрипти, YAML-конфіги, validation predictions і метрики зберігаються в репозиторії. Для повторного порівняння використовуйте той самий `splits/val_ids.csv`; новий split змінить навчальні дані й оцінку.

Для локальних запусків встановіть залежності з `requirements.txt`. Kaggle runner окремо встановлює Unsloth і запускає кожну модель окремим процесом, щоб звільняти GPU пам’ять між jobs. `m3` паралельно запускає prompt baselines, `sub1` і `sub2` генерують test predictions, а `ensemble.py` голосує за відповідь і сортує рядки за ID з `sample_submission`. У `results/val_preds/` збережені компактні validation CSV без сирого тексту генерації.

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

У validation лише 300 прикладів, тому очікуваний шум становить близько ±2-3 процентних пунктів. Одна відповідь змінює accuracy на 0.33 пункту; оцінки навичок із 7-12 прикладами менш стабільні. Моделі й ваги ансамблю відбиралися на цьому самому `val`, тому leaderboard є окремою перевіркою, хоча його розподіл може відрізнятися. Результати LoRA наведені в основній таблиці та Appendix. У базових експериментах короткий CoT і різнорідний ансамбль дали найкращий баланс якості й вартості. Нормалізація відповіді безпосередньо впливає на оцінку.

## 10. Посилання

- Sumyk & Kosovan (2026), [Ukrainian School Math SLM: UCU AI 2026 HW4](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026).
- Моделі: [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it), [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- Інструменти: [Unsloth](https://github.com/unslothai/unsloth), [vLLM](https://github.com/vllm-project/vllm), [наш LoRA adapter](https://huggingface.co/Bodiya/gemma-3-4b-it-ukr-math-lora).
- Під час розробки використовувались AI coding assistants: Claude, Gemini та GitHub Copilot.

## Додаток (Appendix)

### Порівняння експериментів

| Експеримент | Модель / стратегія | Val accuracy | Public LB | Private LB |
|---|---|---:|---:|---:|
| `m3_zero_shot_gemma` | Gemma / zero-shot | 0.6833 | - | - |
| `m3_zero_shot_mamay` | MamayLM / zero-shot | 0.7167 | - | - |
| `m2_cot_gemma` | Gemma / CoT | 0.8867 | - | - |
| `m2_cot_mamay` | MamayLM / CoT | 0.8367 | 0.83426 | 0.83754 |
| `m3_fewshot_cot_gemma` | Gemma / 3-shot CoT | 0.8200 | - | - |
| `m3_fewshot_cot_mamay` | MamayLM / 3-shot CoT | 0.8267 | - | - |
| `m3_pot_gemma` | Gemma / PoT | 0.8733 | - | - |
| `m3_pot_mamay` | MamayLM / PoT | 0.8800 | - | - |
| `m4_sc5_pot_gemma` | Gemma / PoT SC, `n=5` | 0.8767 | - | - |
| `ens_pot2_cot` | 3-system majority vote | 0.9033 | 0.88576 | 0.88728 |
| `ens_pot2_cot_fix2` | Majority vote + float fix | 0.9233 | 0.91198 | 0.91135 |
| `m6_sft_cot_gemma` | Gemma / LoRA SFT | 0.9667 | - | - |
| `m6_sft_cot_mamay` | MamayLM / LoRA SFT | 0.9767 | - | - |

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