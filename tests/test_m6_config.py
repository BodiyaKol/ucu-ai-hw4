from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_m6_jobs_and_training_configs():
    jobs = load_yaml(ROOT / "code/configs/jobs/m6_all.yaml")
    teacher = load_yaml(ROOT / "code/configs/ft/teacher_qwen3.yaml")
    gemma = load_yaml(ROOT / "code/configs/ft/sft_gemma.yaml")
    mamay = load_yaml(ROOT / "code/configs/ft/sft_mamay.yaml")
    infer_gemma = load_yaml(ROOT / "code/configs/infer/m6_sft_cot_gemma.yaml")
    infer_mamay = load_yaml(ROOT / "code/configs/infer/m6_sft_cot_mamay.yaml")

    assert jobs["phase1"]["gpu0"][0]["shard"] == "0/2"
    assert jobs["phase1"]["gpu1"][0]["shard"] == "1/2"
    assert jobs["merge_jsonl"]["output"] == "outputs/teacher_cot.jsonl"
    assert jobs["phase2"]["gpu0"][0]["config"] == "sft_gemma"
    assert jobs["phase2"]["gpu1"][0]["config"] == "sft_mamay"
    assert jobs["push_hf"]["repo_id"] == "BodiyaKol/gemma-3-4b-it-ukr-math-lora"
    assert teacher["teacher_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert teacher["backend"] == "unsloth" and teacher["strategy"] == "cot"
    assert teacher["n"] == 4 and teacher["temperature"] == 0.7 and teacher["top_p"] == 0.95
    assert teacher["max_tokens"] == 512 and teacher["batch_size"] == 16
    assert teacher["limit"] is None and teacher["seed"] == 42
    assert gemma["base_model"] == "google/gemma-3-4b-it"
    assert mamay["base_model"] == "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
    assert gemma["r"] == 16 and gemma["lora_alpha"] == 16
    assert gemma["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"]
    assert infer_gemma["adapter_path"] == "BodiyaKol/gemma-3-4b-it-ukr-math-lora"
    assert infer_mamay["adapter_path"] == "BodiyaKol/mamaylm-gemma-3-4b-ukr-math-lora"
    assert infer_gemma["batch_size"] == 16
    assert infer_mamay["batch_size"] == 16