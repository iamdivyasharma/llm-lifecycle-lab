# Full fine-tuning vs LoRA vs QLoRA (Qwen3-1.7B, same data, batches, loss and 1 epoch; test, greedy)

| Method | GPU | Trained weights | Peak GPU memory | Minutes | Tokens/s | File to ship | Strict | Answer from executed program |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lora | NVIDIA L4 | 17.4M (1.00%) | 6.5 GB | 71.5 | 1,608 | 70 MB | 57.1% | 69.5% |
| qlora | NVIDIA L4 | 17.4M (1.69%) | 6.2 GB | 41.5 | 1,250 | 70 MB | 53.5% (-3.6 [-5.5, -1.7], p = 0.00058) | 66.3% (-3.1 [-4.8, -1.5], p = 0.00026) |
| full | NVIDIA L4 | 1,720.6M (100.00%) | 22.9 GB | 69.9 | 1,644 | 3.44 GB | 58.2% (+1.0 [-1.0, +3.1], p = 0.38) | 71.1% (+1.6 [-0.1, +3.4], p = 0.092) |

Differences are against lora on the same 1,147 questions (95% bootstrap CI, exact McNemar). QLoRA trains against a 4-bit base and is merged into the 16-bit base for evaluation, the usual way it is deployed.
