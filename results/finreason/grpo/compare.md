# grpo-qwen3-1.7b vs baselines (paired, same 1,147 questions; 95% bootstrap CI; exact McNemar)

| Against | Metric | This run | Baseline | Difference [95% CI] | Wins / losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| sft-qwen3-1.7b | Accuracy | 56.8% | 56.0% | +0.8 [-0.6, +2.2] | 38 / 29 | 0.33 |
| sft-qwen3-1.7b | Answer taken from the executed program | 69.7% | 69.0% | +0.7 [-0.4, +1.9] | 29 / 21 | 0.32 |
| qwen3-1.7b | Accuracy | 56.8% | 26.3% | +30.4 [+27.3, +33.3] | 380 / 31 | 1.7e-77 |
| qwen3-1.7b | Answer taken from the executed program | 69.7% | 36.6% | +33.0 [+30.1, +36.0] | 403 / 24 | 6.9e-90 |
| qwen3-8b-awq | Accuracy | 56.8% | 57.0% | -0.3 [-3.3, +2.8] | 155 / 158 | 0.91 |
| qwen3-8b-awq | Answer taken from the executed program | 69.7% | 61.1% | +8.5 [+5.8, +11.2] | 178 / 80 | 9.8e-10 |
| qwen3-4b-instruct-2507 | Accuracy | 56.8% | 46.8% | +9.9 [+6.9, +12.9] | 219 / 105 | 2.3e-10 |
| qwen3-4b-instruct-2507 | Answer taken from the executed program | 69.7% | 49.0% | +20.7 [+17.6, +23.6] | 307 / 70 | 1.7e-36 |
