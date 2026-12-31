# FinQA results (hardened verifier v2; same prompt and 3 worked examples for every model)

## Greedy accuracy

| Model | Split | Questions | Accuracy | Answer taken from the executed program | Plain FinQA rule | Program line given | Output tokens/s | Top failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-8B-AWQ | test | 1,147 | 57.0% | 61.1% | 53.4% | 99% | 24 | wrong value |
| Qwen/Qwen3-4B-Instruct-2507 | test | 1,147 | 46.8% | 49.0% | 32.8% | 95% | 33 | wrong value |
| hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 | test | 1,147 | 40.5% | 45.6% | 34.4% | 100% | 30 | wrong value |
| Qwen/Qwen3-1.7B | test | 1,147 | 26.3% | 36.6% | 35.9% | 99% | 48 | wrong value |
| Qwen/Qwen2.5-1.5B-Instruct | test | 1,147 | 9.5% | 14.4% | 13.9% | 99% | 123 | wrong value |

## Student pilot (sampled, numeric questions)

| Model | Split | Questions | Samples | Mean sample accuracy | pass@8 | Questions with a learning signal |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-1.7B | dev | 300 | 8 | 31.6% | 36.2% | 9.7% |
| Qwen/Qwen2.5-1.5B-Instruct | dev | 300 | 8 | 9.1% | 27.2% | 26.8% |

A question gives GRPO a learning signal only when some but not all of its samples are correct.
