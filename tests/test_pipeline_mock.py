import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import run_infer
from src.data import read_csv

FIX = Path(__file__).parent / "fixtures"
BASE_CFG = {"model": "mock", "backend": "unsloth", "max_model_len": 2048, "max_tokens": 64,
            "batch_size": 4, "temperature": 0.0, "n": 1, "seed": 42}


def run_mock(tmp_path, monkeypatch, name, split="val", **cfg):
    protocol = yaml.safe_load((FIX / "protocol.yaml").read_text(encoding="utf-8"))
    protocol["split_path"] = str(FIX / "val_ids.csv")
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    cfg_path = tmp_path / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump({**BASE_CFG, **cfg}), encoding="utf-8")

    monkeypatch.chdir(tmp_path)  # results/metrics is written relative to cwd
    monkeypatch.setattr(sys, "argv", [
        "run_infer.py", "--config", str(cfg_path), "--split", split, "--data-dir", str(FIX),
        "--protocol", str(protocol_path), "--out-dir", str(tmp_path / "outputs"),
        "--backend", "mock",
    ])
    run_infer.main()


def read_metrics(tmp_path, name):
    return json.loads((tmp_path / "results" / "metrics" / f"{name}_val.json").read_text(encoding="utf-8"))


def test_mock_cot_val(tmp_path, monkeypatch):
    run_mock(tmp_path, monkeypatch, "mock_cot", strategy="cot")
    out = read_csv(tmp_path / "outputs" / "mock_cot_val.csv")
    assert len(out) == 3 and set(out["pred"]) == {"5"}
    metrics = read_metrics(tmp_path, "mock_cot")
    assert metrics["n"] == 3
    assert metrics["accuracy"] == pytest.approx(1 / 3)  # only fixture row 12e3 has answer 5


def test_mock_pot_val(tmp_path, monkeypatch):
    run_mock(tmp_path, monkeypatch, "mock_pot", strategy="pot")
    out = read_csv(tmp_path / "outputs" / "mock_pot_val.csv")
    assert set(out["code_ok"]) == {"True"} and set(out["pred"]) == {"5"}
    assert (tmp_path / "results" / "metrics" / "mock_pot_val.json").exists()


def test_mock_self_consistency_n3(tmp_path, monkeypatch):
    run_mock(tmp_path, monkeypatch, "mock_sc3", strategy="pot", n=3, temperature=0.7)
    out = read_csv(tmp_path / "outputs" / "mock_sc3_val.csv")
    assert set(out["preds_all"]) == {"5|5|5"}
    assert read_metrics(tmp_path, "mock_sc3")["n"] == 3


def test_mock_fewshot_test_submission(tmp_path, monkeypatch):
    run_mock(tmp_path, monkeypatch, "mock_fs", split="test", strategy="fewshot_cot", fewshot_k=2)
    sub = read_csv(tmp_path / "outputs" / "submission_mock_fs.csv")
    assert sub["id"].tolist() == ["t01", "t02", "t03", "t04"]
    assert set(sub["answer"]) == {"5"}


def test_unsloth_uses_adapter_path_when_configured():
    assert run_infer.unsloth_model_source({
        "model": "google/gemma-3-4b-it", "adapter_path": "outputs/lora_gemma",
    }) == "outputs/lora_gemma"
    assert run_infer.unsloth_model_source({"model": "base-model"}) == "base-model"


@pytest.mark.parametrize("message", [
    "CUDA out of memory",
    "Unsloth: restoring base weights after a LoRA-folded generate() failed",
])
def test_generate_with_oom_retry_halves_batch_without_torch(message, monkeypatch):
    attempts = []
    empty_cache_calls = []
    failed = False

    def fake_generate_once(model, tokenizer, batch, gen_kwargs, device, n):
        nonlocal failed
        attempts.append(len(batch))
        if len(batch) == 4 and not failed:
            failed = True
            raise RuntimeError(message)
        return [[item] for item in batch]

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(
        OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
        empty_cache=lambda: empty_cache_calls.append(True),
    ))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(run_infer, "generate_once", fake_generate_once)

    output = run_infer.generate_with_oom_retry(
        None, None, ["a", "b", "c", "d"], {}, "cuda", n=1)

    assert attempts == [4, 2, 2]
    assert empty_cache_calls == [True]
    assert output == [["a"], ["b"], ["c"], ["d"]]
