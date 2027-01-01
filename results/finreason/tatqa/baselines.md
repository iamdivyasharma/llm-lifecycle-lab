# FinQA results (hardened verifier v2; same prompt for every model)

## Greedy accuracy

| Model | Worked examples | Split | Questions | Accuracy | Answer taken from the executed program | Plain FinQA rule | Program line given | Output tokens/s | Top failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-8B-AWQ | 3 | tatqa-dev | 718 | 61.4% | 67.4% | nan% | 99% | 326 | wrong value |
| Qwen/Qwen3-4B-Instruct-2507 | 3 | tatqa-dev | 718 | 48.6% | 51.0% | nan% | 98% | 466 | wrong value |
| fine-tuned: sft-qwen3-4b | 0 | tatqa-dev | 718 | 42.3% | 43.9% | nan% | 100% | 428 | program error: subtract takes 2 arguments, got 4 |
| Qwen/Qwen3-1.7B | 3 | tatqa-dev | 718 | 34.3% | 52.8% | nan% | 99% | 750 | wrong value |
| Qwen3-1.7B + SFT + GRPO | 0 | tatqa-dev | 718 | 30.4% | 37.5% | nan% | 100% | 977 | program error: subtract takes 2 arguments, got 4 |
| fine-tuned: sft-qlora-qwen3-1.7b | 0 | tatqa-dev | 718 | 25.3% | 33.7% | nan% | 100% | 994 | program error: subtract takes 2 arguments, got 4 |
| Qwen3-1.7B + SFT | 0 | tatqa-dev | 718 | 24.4% | 30.5% | nan% | 100% | 790 | program error: subtract takes 2 arguments, got 4 |
| fine-tuned: sft-full-qwen3-1.7b | 0 | tatqa-dev | 718 | 24.1% | 31.5% | nan% | 100% | 948 | program error: subtract takes 2 arguments, got 4 |
