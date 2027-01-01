# sft-qwen3-4b vs baselines (paired, same 1,147 questions; 95% bootstrap CI; exact McNemar)

| Against | Metric | This run | Baseline | Difference [95% CI] | Wins / losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3-4b-instruct-2507 | Accuracy | 73.8% | 46.8% | +27.0 [+24.1, +30.0] | 343 / 33 | 3.7e-66 |
| qwen3-4b-instruct-2507 | Answer taken from the executed program | 75.3% | 49.0% | +26.3 [+23.4, +29.2] | 335 / 33 | 4.6e-64 |
| sft-qwen3-1.7b | Accuracy | 73.8% | 56.0% | +17.9 [+15.3, +20.6] | 245 / 40 | 4.2e-37 |
| sft-qwen3-1.7b | Answer taken from the executed program | 75.3% | 69.0% | +6.4 [+4.3, +8.5] | 116 / 43 | 6.2e-09 |
| qwen3-8b-awq | Accuracy | 73.8% | 57.0% | +16.8 [+14.1, +19.5] | 231 / 38 | 6.6e-35 |
| qwen3-8b-awq | Answer taken from the executed program | 75.3% | 61.1% | +14.2 [+11.8, +16.7] | 200 / 37 | 3e-28 |
