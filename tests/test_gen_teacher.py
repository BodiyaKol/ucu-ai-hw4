import json
from pathlib import Path

import pandas as pd

from gen_teacher import load_teacher_rows, select_teacher_records, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def test_teacher_generation_uses_only_train_split_and_shards():
    full_train = load_teacher_rows(FIXTURES, FIXTURES / "protocol.yaml")
    first = load_teacher_rows(FIXTURES, FIXTURES / "protocol.yaml", shard=(0, 2))
    second = load_teacher_rows(FIXTURES, FIXTURES / "protocol.yaml", shard=(1, 2))
    validation_ids = {"12e3", "a04", "b04"}

    assert len(full_train) == 9
    assert not validation_ids.intersection(full_train["id"])
    assert set(first["id"]).isdisjoint(second["id"])
    assert set(first["id"]) | set(second["id"]) == set(full_train["id"])


def test_teacher_filter_keeps_correct_shortest_answer_per_problem():
    rows = pd.DataFrame([
        {"id": "a", "skill": "N-ADD", "statement": "Add 20 and 22", "answer": "42"},
        {"id": "b", "skill": "N-ADD", "statement": "Add 1 and 2", "answer": "3"},
    ])
    generations = [
        ["Відповідь: 41", "Кроки: довге пояснення. Відповідь: 42", "Відповідь: 42"],
        ["Відповідь: 4"],
    ]

    records = select_teacher_records(rows, generations)

    assert len(records) == 1
    assert records[0]["id"] == "a"
    assert records[0]["messages"][1]["content"] == "Відповідь: 42"
    assert records[0]["messages"][0]["content"].endswith("Задача: Add 20 and 22")


def test_answerless_generation_is_not_a_zero_answer():
    rows = pd.DataFrame([
        {"id": "zero", "skill": "N-ADD", "statement": "Zero", "answer": "0"},
    ])

    assert select_teacher_records(rows, [["Немає фінальної відповіді"]]) == []


def test_teacher_jsonl_schema_and_shard_merge(tmp_path):
    from importlib.util import module_from_spec, spec_from_file_location

    runner_path = ROOT / "kaggle" / "infer" / "run.py"
    spec = spec_from_file_location("kaggle_infer_runner_for_tests", runner_path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    teacher_cmd = runner.job_cmd({
        "script": "gen_teacher.py", "config": "teacher_qwen3", "shard": "0/2",
    }, "/kaggle/input/math")
    train_cmd = runner.job_cmd({"script": "train_sft.py", "config": "sft_gemma"}, "/unused")
    assert "--shard" in teacher_cmd and "0/2" in teacher_cmd
    assert "--data-dir" in teacher_cmd and "--data-dir" not in train_cmd

    records = select_teacher_records(
        pd.DataFrame([{"id": "x", "skill": "s", "statement": "1+1", "answer": "2"}]),
        [["Відповідь: 2"]],
    )
    first, second, merged = tmp_path / "part0.jsonl", tmp_path / "part1.jsonl", tmp_path / "all.jsonl"
    write_jsonl(records, first)
    write_jsonl([], second)

    assert runner.merge_jsonl([first, second], merged) == 1
    loaded = [json.loads(line) for line in merged.read_text(encoding="utf-8").splitlines()]
    assert loaded == records
    assert list(loaded[0]) == ["id", "skill", "messages"]
    assert [message["role"] for message in loaded[0]["messages"]] == ["user", "assistant"]