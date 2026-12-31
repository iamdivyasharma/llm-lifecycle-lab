# Step 4a: LoRA SFT of Qwen3-1.7B on FinQA (gold calculations)

Training: 6,145 of 6,251 train questions (106 longer than 2,048 tokens dropped), 1 epoch, 454 optimizer steps,
LoRA r16 on all linear layers, lr 2e-4, loss on the answer tokens only. bf16 on a Colab GPU with bf16 support
(the T4 path, fp32 + fp16 autocast, is tested but this run did not use it): 17 minutes, 6.5 GB peak memory.
Evaluation: the same 1,147 test questions and verifier v2 as every baseline, greedy; the fine-tuned model gets no
worked examples, the baselines get 3. No test question comes from a report page used in training.

Full paired comparison: [compare.md](compare.md).

| | Accuracy | Answer taken from the executed program |
| --- | --- | --- |
| Qwen3-1.7B, before (3 worked examples) | 26.3% | 36.6% |
| **Qwen3-1.7B after SFT** | **56.0%** (+29.6, CI +26.7 to +32.6) | **69.0%** (+32.3, CI +29.4 to +35.3) |
| Qwen3-8B-AWQ (3 worked examples) | 57.0% (SFT -1.0, CI -3.9 to +2.0, p = 0.53: tied) | 61.1% (SFT +7.8, CI +5.2 to +10.5, p < 1e-8) |

What changed and what did not:
- The fine-tuned 1.7B ties Qwen3-8B on the strict metric and beats it by 7.8 points when the answer is taken from the
  executed program (a calculator tool). The 8B was prompted, not fine-tuned: this is "small model trained on the task"
  vs "large model off the shelf", the comparison a team deciding what to deploy makes.
- 149 of the 1,147 answers (13%) have a correct program but a wrong typed answer: the model does the arithmetic in its
  head and gets it wrong. Executing the program removes the error; this is why the two columns differ.
- Learning signal for RL (300 dev questions, 8 samples at temperature 1.0): the share of questions where some but not
  all samples are correct rose from 13.8% to 44.6%; pass@8 from 38.9% to 71.1%. GRPO (step 4b) starts from this model.
- Output tokens/s in baselines.md is not comparable for this row: different GPU, and no worked examples in the prompt.
