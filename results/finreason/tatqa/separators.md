# TAT-QA with thousands separators stripped from the Program line (post-hoc)

Answer taken from the executed program, 718 arithmetic dev questions, greedy. The strict column is the score as evaluated; the second column applies only `strip_thousands` (73,260 -> 73260 inside the program). The fix came from error analysis of these same results, so it is reported beside the strict number, never instead of it.

| Run | Strict | Separators stripped | Answers changed |
| --- | --- | --- | --- |
| sft-qwen3-4b | 43.9% | 77.7% | 243 |
| grpo-qwen3-1.7b | 37.5% | 75.1% | 270 |
| sft-full-qwen3-1.7b | 31.5% | 73.4% | 301 |
| sft-qlora-qwen3-1.7b | 33.7% | 73.1% | 283 |
| sft-qwen3-1.7b | 30.5% | 72.3% | 300 |
| qwen3-8b-awq | 67.4% | 70.8% | 24 |
| qwen3-1.7b | 52.8% | 57.1% | 31 |
| qwen3-4b-instruct-2507 | 51.0% | 51.5% | 4 |

| Comparison (separators stripped) | Difference [95% CI] | Wins / losses | p |
| --- | --- | --- | --- |
| sft-qwen3-1.7b vs qwen3-1.7b | +15.2 [+11.6, +18.9] | 153 / 44 | 2.6e-15 |
| grpo-qwen3-1.7b vs sft-qwen3-1.7b | +2.8 [+0.8, +4.7] | 37 / 17 | 0.0091 |
| sft-qwen3-1.7b vs qwen3-8b-awq | +1.5 [-2.1, +5.2] | 91 / 80 | 0.44 |
| sft-qwen3-4b vs qwen3-4b-instruct-2507 | +26.2 [+21.9, +30.5] | 242 / 54 | 1.4e-29 |
| sft-qwen3-4b vs qwen3-8b-awq | +7.0 [+3.3, +10.7] | 116 / 66 | 0.00026 |
| sft-full-qwen3-1.7b vs sft-qwen3-1.7b | +1.1 [-1.3, +3.6] | 43 / 35 | 0.43 |
| sft-qlora-qwen3-1.7b vs sft-qwen3-1.7b | +0.8 [-1.7, +3.3] | 45 / 39 | 0.59 |
