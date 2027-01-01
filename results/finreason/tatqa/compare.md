# sft-qwen3-1.7b vs baselines (paired, same 718 questions; 95% bootstrap CI; exact McNemar)

| Against | Metric | This run | Baseline | Difference [95% CI] | Wins / losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3-1.7b | Accuracy | 24.4% | 34.3% | -9.9 [-13.8, -5.8] | 76 / 147 | 2.3e-06 |
| qwen3-1.7b | Answer taken from the executed program | 30.5% | 52.8% | -22.3 [-26.3, -18.2] | 52 / 212 | 4.2e-24 |
| qwen3-8b-awq | Accuracy | 24.4% | 61.4% | -37.0 [-40.9, -33.0] | 32 / 298 | 3.2e-55 |
| qwen3-8b-awq | Answer taken from the executed program | 30.5% | 67.4% | -36.9 [-40.9, -32.9] | 30 / 295 | 7e-56 |
| qwen3-4b-instruct-2507 | Accuracy | 24.4% | 48.6% | -24.2 [-28.4, -19.9] | 55 / 229 | 2.1e-26 |
| qwen3-4b-instruct-2507 | Answer taken from the executed program | 30.5% | 51.0% | -20.5 [-25.1, -15.7] | 85 / 232 | 6.5e-17 |
| grpo-qwen3-1.7b | Accuracy | 24.4% | 30.4% | -6.0 [-8.1, -4.0] | 9 / 52 | 1.8e-08 |
| grpo-qwen3-1.7b | Answer taken from the executed program | 30.5% | 37.5% | -7.0 [-9.1, -5.0] | 6 / 56 | 3e-11 |
