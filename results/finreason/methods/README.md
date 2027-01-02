# Full fine-tuning vs LoRA vs QLoRA, and a 4B student

All runs: Qwen3 SFT on the 6,145 FinQA training questions (gold calculations), 1 epoch, same batches, loss and seed;
evaluated greedy on the 1,147 test questions with verifier v2. NVIDIA L4 (bf16). Table: [methods.md](methods.md).

| Method (Qwen3-1.7B) | Trained weights | Peak memory | Tokens/s | File to ship | Strict | Executed answer |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA r16 | 17.4M (1%) | 6.5 GB | 1,608 | 70 MB | 57.1% | 69.5% |
| QLoRA (4-bit NF4 base) | 17.4M | 6.2 GB | 1,250 | 70 MB | 53.5% (-3.6, p < 0.001) | 66.3% (-3.1, p < 0.001) |
| Full fine-tuning (8-bit AdamW) | 1,721M (100%) | 22.9 GB | 1,644 | 3.44 GB | 58.2% (+1.0, p = 0.38) | 71.1% (+1.6, p = 0.09) |

- **LoRA is the right choice at this scale.** Full fine-tuning is not significantly better, needs 3.5x the memory and
  ships a file 50x larger.
- **QLoRA costs accuracy and barely saves memory here**: -3.6 points, significant, for 0.3 GB. At 1.7B parameters the
  weights are a small part of training memory (activations dominate), so 4-bit storage has little to save, and the
  adapters learn against a quantised model but are deployed on the 16-bit one. QLoRA earns its place on models too
  large to fit in 16-bit, not here. It also trains 22% slower (de-quantising every layer).
- Minutes are not comparable for QLoRA: a disconnect resumed it from step 250, and the log counts only the second
  session. Tokens/s is the reliable speed measure. LoRA here (57.1%) agrees with the 3-seed spread (56.7 +- 0.7%).

## A larger student: Qwen3-4B-Instruct-2507, same LoRA SFT ([compare_4b.md](compare_4b.md))

| | Strict | Executed answer | pass@8 (dev, temp 1.0) |
| --- | --- | --- | --- |
| Qwen3-4B before (3 worked examples) | 46.8% | 49.0% | |
| **Qwen3-4B after SFT** | **73.8%** (+27.0) | **75.3%** (+26.3) | **81.9%** |
| Qwen3-1.7B after SFT | 56.0% | 69.0% | 71.1% |
| Qwen3-8B-AWQ (3 worked examples) | 57.0% | 61.1% | |

The 4B beats Qwen3-8B by 16.8 points strict (p < 1e-34) and raises the ceiling GRPO could not move: pass@8 71.1% ->
81.9%. It also does its own arithmetic far better: strict and executed differ by 1.5 points, against 13 for the 1.7B.
Cost: 155 minutes and 12.9 GB on an L4.
