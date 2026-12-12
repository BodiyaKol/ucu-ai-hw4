# Experiments

| date | exp_id | model | strategy | config | seed | val_acc | notes |
|------|--------|-------|----------|--------|------|---------|-------|
| 2026-12-12 | m2_vllm_fp32 | MamayLM-Gemma-3-4B-IT | cot | vLLM fp32, TP=2 | 42 | - | Triton OutOfResources at startup: shared memory 80KB > 64KB on T4 (head_dim 256) |
| 2026-12-12 | m2_vllm_fp16 | MamayLM-Gemma-3-4B-IT | cot | vLLM fp16 | 42 | - | blocked by vLLM for gemma3 (fp16 overflow) |
| 2026-12-12 | m2_hf_fp32 | MamayLM-Gemma-3-4B-IT | cot | HF transformers fp32, device_map auto, batch 32 | 42 | - | CUDA OOM |
