# FinQA results (hardened verifier v2; same prompt for every model)

## Greedy accuracy

| Model | Worked examples | Split | Questions | Accuracy | Answer taken from the executed program | Plain FinQA rule | Program line given | Output tokens/s | Top failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fine-tuned: sft-qwen3-4b | 0 | test | 1,147 | 73.8% | 75.3% | 74.0% | 100% | 151 | wrong value |
| fine-tuned: sft-full-qwen3-1.7b | 0 | test | 1,147 | 58.2% | 71.1% | 70.0% | 100% | 351 | wrong value |
| Qwen3-1.7B + SFT seed 2 | 0 | test | 1,147 | 57.4% | 69.1% | 68.2% | 100% | 376 | wrong value |
| fine-tuned: sft-lora-qwen3-1.7b | 0 | test | 1,147 | 57.1% | 69.5% | 68.4% | 100% | 381 | wrong value |
| Qwen/Qwen3-8B-AWQ | 3 | test | 1,147 | 57.0% | 61.1% | 53.4% | 99% | 24 | wrong value |
| Qwen3-1.7B + SFT seed 1 | 0 | test | 1,147 | 56.8% | 68.8% | 67.7% | 100% | 370 | wrong value |
| Qwen3-1.7B + SFT + GRPO | 0 | test | 1,147 | 56.8% | 69.7% | 68.8% | 100% | 376 | wrong value |
| Qwen3-1.7B + our LoRA SFT | 0 | test | 1,147 | 56.0% | 69.0% | 68.0% | 100% | 2,235 | wrong value |
| fine-tuned: sft-qlora-qwen3-1.7b | 0 | test | 1,147 | 53.5% | 66.3% | 65.0% | 100% | 364 | wrong value |
| Qwen/Qwen3-4B-Instruct-2507 | 3 | test | 1,147 | 46.8% | 49.0% | 32.8% | 95% | 33 | wrong value |
| hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 | 3 | test | 1,147 | 40.5% | 45.6% | 34.4% | 100% | 30 | wrong value |
| Qwen/Qwen2.5-7B-Instruct-AWQ | 3 | test | 1,147 | 36.8% | 45.6% | 25.5% | 97% | 36 | wrong value |
| Qwen/Qwen3-1.7B | 3 | test | 1,147 | 26.3% | 36.6% | 35.9% | 99% | 48 | wrong value |
| Qwen/Qwen2.5-1.5B-Instruct | 3 | test | 1,147 | 9.5% | 14.4% | 13.9% | 99% | 123 | wrong value |
| Qwen/Qwen3-0.6B | 3 | test | 1,147 | 2.0% | 3.8% | 3.6% | 100% | 64 | wrong value |

## Student pilot (sampled, numeric questions)

| Model | Worked examples | Temperature | Split | Questions | Samples | Mean sample accuracy | pass@8 | Questions with a learning signal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fine-tuned: sft-qwen3-4b | 0 | 1.0 | dev | 300 | 8 | 62.2% | 81.9% | 46.0% |
| Qwen3-1.7B + our LoRA SFT | 0 | 1.0 | dev | 300 | 8 | 47.7% | 71.1% | 44.6% |
| Qwen3-1.7B + SFT + GRPO | 0 | 1.0 | dev | 300 | 8 | 58.9% | 70.8% | 20.8% |
| Qwen/Qwen3-1.7B | 3 | 1.0 | dev | 300 | 8 | 31.6% | 38.9% | 13.8% |
| Qwen/Qwen3-1.7B | 3 | 0.8 | dev | 300 | 8 | 31.6% | 36.2% | 9.7% |
| Qwen/Qwen2.5-1.5B-Instruct | 3 | 0.8 | dev | 300 | 8 | 9.1% | 27.2% | 26.8% |
| Qwen/Qwen3-0.6B | 3 | 0.8 | dev | 300 | 8 | 2.2% | 6.7% | 6.4% |

A question gives GRPO a learning signal only when some but not all of its samples are correct.
