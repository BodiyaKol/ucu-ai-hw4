import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

import gen_teacher
from gen_teacher import load_teacher_rows, select_teacher_records, write_jsonl
from run_infer import make_conversations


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


def test_make_conversations_only_requires_train_df_for_fewshot():
    rows = pd.DataFrame([{"id": "x", "skill": "s", "statement": "1 + 1"}])
    assert make_conversations(rows, {"strategy": "cot"})[0][0]["role"] == "user"
    with pytest.raises(ValueError, match="fewshot_cot"):
        make_conversations(rows, {"strategy": "fewshot_cot"})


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


def test_gen_teacher_cli_mock_end_to_end(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "teacher.yaml"
    config_path.write_text(yaml.safe_dump({
        "teacher_model": "mock-teacher", "backend": "mock", "strategy": "cot",
        "n": 1, "temperature": 0.0, "max_tokens": 32, "batch_size": 2,
        "limit": 4, "seed": 42,
    }), encoding="utf-8")
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump({
        "seed": 42,
        "data_dir": str(FIXTURES),
        "split_path": str(FIXTURES / "val_ids.csv"),
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "gen_teacher.py", "--config", str(config_path), "--data-dir", str(FIXTURES),
        "--protocol", str(protocol_path), "--backend", "mock",
    ])
    monkeypatch.setattr(gen_teacher, "generate_mock", lambda cfg, conversations: (
        [["Відповідь: 42"] for _ in conversations], 0.0))

    gen_teacher.main()

    output = tmp_path / "outputs" / "teacher_cot.jsonl"
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["id"] == "a01"
    assert [message["role"] for message in records[0]["messages"]] == ["user", "assistant"]
    assert "problems=4 solved=1/4" in capsys.readouterr().out