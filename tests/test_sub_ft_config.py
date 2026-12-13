import importlib.util
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    path = ROOT / "kaggle" / "infer" / "run.py"
    spec = importlib.util.spec_from_file_location("sub_ft_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sub_ft_uses_two_gpu_queues_and_ensembles_three_test_runs():
    with (ROOT / "code/configs/jobs/sub_ft.yaml").open(encoding="utf-8") as file:
        jobs = yaml.safe_load(file)
    assert jobs["gpu0"] == [{"config": "m6_sft_cot_mamay", "split": "test"}]
    assert jobs["gpu1"] == [
        {"config": "m6_sft_cot_gemma", "split": "test"},
        {"config": "m3_pot_mamay", "split": "test"},
    ]
    assert jobs["ensemble"]["name"] == "ft2_pot"
    assert jobs["ensemble"]["exps"] == [
        "m6_sft_cot_mamay", "m6_sft_cot_gemma", "m3_pot_mamay"]

    command = load_runner().ensemble_cmd(jobs["ensemble"], "/kaggle/input/math")
    assert command[command.index("--name") + 1] == "ft2_pot"
    assert command[command.index("--exps") + 1:command.index("--test-dir")] == jobs["ensemble"]["exps"]
    assert command[command.index("--out-dir") + 1] == "outputs"