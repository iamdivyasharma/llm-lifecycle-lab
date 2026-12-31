# GRPO run card

- GPU: NVIDIA L4 (bf16); training minutes: 120.8; steps: 84; training questions: 6,105; peak training memory: 8.8 GB (vLLM's share of the GPU not included)
- Per step: 32 questions x 8 samples at temperature 1.0; lr 2e-05; LoRA rank 16; KL penalty 0.0
- Mean training reward, first 10 vs last 10 steps: 0.557 -> 0.675; learning signal 66% -> 28%
- Seconds per step: sampling 7.6, training 77.1
- Best dev step (chosen on dev only): 75 with 71.7% (answer from executed program), 60.7% strict; step 0 is the SFT model

| Dev check at step | Strict | Answer from executed program |
| --- | --- | --- |
| 0 | 57.3% | 69.7% |
| 25 | 58.0% | 69.7% |
| 50 | 60.0% | 71.0% |
| 75 | 60.7% | 71.7% |

## SFT across 3 seeds (test, greedy)

| Run | Strict | Answer from executed program |
| --- | --- | --- |
| sft-qwen3-1.7b | 56.0% | 69.0% |
| sft-seed1-qwen3-1.7b | 56.8% | 68.8% |
| sft-seed2-qwen3-1.7b | 57.4% | 69.1% |
| **mean +- sd** | **56.7 +- 0.7** | **69.0 +- 0.2** |

## Wall-clock time

| Phase | Minutes |
| --- | --- |
| grpo | 123.0 |
| eval_test_grpo | 3.3 |
| eval_pilot_grpo | 2.3 |
| sft_seed1 | 72.4 |
| eval_test_sft_seed1 | 3.2 |
| sft_seed2 | 72.1 |
| eval_test_sft_seed2 | 3.2 |
| **total** | **279.6** |

Estimated Colab compute units: 8.0 (at 1.71 units/hour)

![curves](curves.png)

![gradients](gradients.png)
