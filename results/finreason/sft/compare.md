# sft-qwen3-1.7b vs baselines (paired, same 1,147 questions; 95% bootstrap CI; exact McNemar)

| Against | Metric | This run | Baseline | Difference [95% CI] | Wins / losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3-1.7b | Accuracy | 56.0% | 26.3% | +29.6 [+26.7, +32.6] | 371 / 31 | 4.2e-75 |
| qwen3-1.7b | Answer taken from the executed program | 69.0% | 36.6% | +32.3 [+29.4, +35.3] | 397 / 26 | 2.2e-86 |
| qwen2.5-7b-instruct-awq | Accuracy | 56.0% | 36.8% | +19.2 [+16.2, +22.4] | 302 / 82 | 1.1e-30 |
| qwen2.5-7b-instruct-awq | Answer taken from the executed program | 69.0% | 45.6% | +23.4 [+20.5, +26.4] | 311 / 43 | 3e-51 |
| llama3.1-8b-instruct-awq | Accuracy | 56.0% | 40.5% | +15.4 [+12.2, +18.7] | 284 / 107 | 1.3e-19 |
| llama3.1-8b-instruct-awq | Answer taken from the executed program | 69.0% | 45.6% | +23.4 [+20.3, +26.2] | 312 / 44 | 6.8e-51 |
| qwen3-4b-instruct-2507 | Accuracy | 56.0% | 46.8% | +9.2 [+6.2, +12.1] | 212 / 107 | 4.2e-09 |
| qwen3-4b-instruct-2507 | Answer taken from the executed program | 69.0% | 49.0% | +20.0 [+16.9, +22.9] | 297 / 68 | 3e-35 |
| qwen3-8b-awq | Accuracy | 56.0% | 57.0% | -1.0 [-3.9, +2.0] | 148 / 160 | 0.53 |
| qwen3-8b-awq | Answer taken from the executed program | 69.0% | 61.1% | +7.8 [+5.2, +10.5] | 169 / 79 | 1.1e-08 |
