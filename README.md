# llm-lifecycle-lab

The LLM lifecycle end to end, on free GPUs (Kaggle / Colab T4s): from raw web text to a served model.
Every stage is measured; the models are small because the GPUs are free, but the methods and
measurements are the ones used at scale (see [llm-sizing](https://github.com/iamdivyasharma/llm-sizing)
for how the memory and compute scale up).

| # | Stage | What is built and measured | Status |
| --- | --- | --- | --- |
| 1 | Data curation | FineWeb-Edu sample: Gopher/C4-style quality rules, exact + MinHash near-dedup, 13-gram decontamination against GSM8K test; tokens kept per step | built, tested |
| 2 | Tokenizer | 16k byte-level BPE; compression vs GPT-2 and Qwen2.5 tokenizers | built, tested |
| 3 | Pre-training from scratch | Llama-style GPT (RMSNorm, RoPE, SwiGLU, tied embeddings) in plain PyTorch; three sizes; compute scaling-law fit | built, tested |
| 4 | Continued pre-training | Qwen2.5-0.5B base on math text; math gain vs general forgetting | next |
| 5 | SFT | GSM8K-format solutions, loss masking | next |
| 6 | Preference tuning (DPO) | Own correct vs incorrect samples | next |
| 7 | RL with verifiable rewards (GRPO) | Own implementation; reward hacking and length analysis | next |
| 8 | Evaluation | GSM8K accuracy, majority vote, forgetting, contamination | next |
| 9 | Efficiency and serving | Quantization (AWQ / 8-bit), vLLM throughput and latency, accuracy cost | next |
| K | Custom GPU kernel | Fused RMSNorm in Triton (forward + backward, fp32 math inside); benchmarked against PyTorch eager, `torch.compile` and Liger-Kernel as effective bandwidth vs GPU peak; end-to-end training step of the stage-3 GPT | done: 9.39x vs eager, 1.14x vs torch.compile, on par with Liger-Kernel; +12.8% end-to-end training throughput (T4) |

Results: _run me_ (`notebooks/kaggle_stage1-3_pretraining.ipynb` for stages 1-3).

## FinReason: a verifiable RL environment for financial-report reasoning (in progress)

`src/finreason/` turns [FinQA](https://github.com/czyssrs/FinQA) (8,281 expert-written questions over S&P 500
earnings reports, each with a gold calculation program) into a single-turn RL environment. The model must end with a
`Program:` line; the reward comes from **executing that program** and comparing the result with the gold answer
(official FinQA rule: equal after rounding to 5 decimals), never from the number the model writes.

- Executor (`program.py`) follows the official FinQA parsing rules: 10 operations, step references (`#0`),
  constants, table-row operations, percentages.
- Label audit ([`results/finreason/label_audit.md`](results/finreason/label_audit.md)): executing every gold program
  reproduces 8,279 of 8,281 gold answers exactly (dev and test: all of them). The 2 exceptions come from one table
  with two rows named "fourth quarter", which a row-name lookup cannot tell apart.
- Prompts: median about 1,100 tokens, 95th percentile about 1,700.
- Data is downloaded on first use and not stored in this repository.

### Red-teaming the grader

A grader that can be gamed teaches a policy to game it. `scripts/finqa_redteam.py` imitates a policy that already
knows the answer and tries to collect the reward without a real calculation, and also checks that correct answers
written differently still pass ([`results/finreason/redteam.md`](results/finreason/redteam.md), 1,147 test questions):

| Case | Kind | Rewarded by v1 (plain FinQA rule) | Rewarded by v2 (hardened) |
| --- | --- | --- | --- |
| Type the answer: `add(answer, 0)` | exploit | 100% | 0% |
| Cancel the report, then type the answer | exploit | 100% | 4.2% (all 47: the answer appears verbatim in the report or question) |
| Right program, junk or missing Answer line | exploit | 100% | 0-0.9% |
| Always "yes", from constants / from report numbers | exploit | 65% / 65% | 0% / 65% |
| Gold program | valid | 100% | 99.9% |
| Answer in percent units (FinQA stores fractions) | valid | 0% | 99.5% |
| Dollar sign on an operand | valid | 0% | 100% |
| Operands swapped, answer rounded to 2 decimals | valid | 100% | 99.9-100% |
| Literal `100` instead of `const_100`; nested calls such as `divide(subtract(a, b), b)` | valid | 100% | 100% |

v2 requires every number in the program to appear in the report or the question, at least one such number, a
result that moves with the report when constants are involved, an Answer line that agrees with the program, and at
most 20 steps; it accepts percent units by applying FinQA's rounding in either scale. The last row came from real model output: on the step-3 smoke run, Qwen2.5-7B
wrote correct calculations as `multiply(#0, 100)` and as nested calls, which the first v2 rejected; fixing both
raised its score on those 8 questions from 2 to 4 without reopening any exploit (a literal found in the report counts as
a report number, otherwise it may only be one of FinQA's constant values). Each exploit has a regression
test in `tests/test_finreason.py`. Two trade-offs are deliberate: a program made only of constants is rejected even
when correct (1 test question), because constants can spell any answer; and "always yes" on yes/no questions cannot
be caught without understanding the question, so RL training leaves those 1.7% of questions out
(`FinQAEnv(exclude_yes_no=True)`) and reports them separately.

Next: baselines and a student pilot, then SFT and GRPO on a small student, and a reward model trained on human
preferences.

## Custom kernel: fused RMSNorm

`src/lifecycle/kernels/rmsnorm.py` fuses RMSNorm into one forward and one backward kernel. RMSNorm is memory-bound: PyTorch eager runs it as several kernels, each reading and writing the whole tensor, so fusing it cuts memory traffic. The backward reduces the weight gradient without atomics (strided rows per program, partial sums, one final sum).

- Correctness: forward, input gradient and weight gradient match PyTorch autograd (`tests/test_kernels.py`, runs on GPU or with `TRITON_INTERPRET=1` on CPU); swapped into the GPT, loss is identical and gradients match to 2e-8.
- Benchmark (Kaggle T4, fp16, 8 shapes from 4,096 x 1,024 to 16,384 x 8,192; [`results/kernels/rmsnorm.md`](results/kernels/rmsnorm.md)):

| Forward + backward, geometric mean over 8 shapes | Result |
| --- | --- |
| vs PyTorch eager (the model's own RMSNorm) | 9.39x faster |
| vs `torch.compile` | 1.14x faster (1.34-1.39x at 4,096 tokens, 1.01-1.05x at 16,384) |
| vs Liger-Kernel's Triton RMSNorm | 0.99x (on par) |
| Effective bandwidth | 67-76% of the T4's 320 GB/s peak; eager reaches about 8% |
| Max abs error vs an fp32 reference | 2.0e-3 (eager: 3.6e-3 to 4.1e-3) |
| End to end: one training step of the size-L GPT, batch 16 | 246.8 to 218.8 ms, +12.8% tokens/s |

  Eager runs RMSNorm as several kernels, each reading and writing the whole tensor, plus fp32 casts; the fused kernel
  reads and writes once, which is why it sits near the bandwidth roof. `torch.compile` also fuses and nearly matches at
  large sizes, but trails at smaller token counts. Run: `python scripts/bench_rmsnorm.py` (notebook
  `notebooks/kaggle_triton_rmsnorm.ipynb`).

## Layout
```
src/lifecycle/   curate.py (stage 1), tokenizer.py (2), model.py + scaling.py (3)
src/rllab/       reward, data and GRPO math for stages 5-8
scripts/         prepare_data.py, pretrain.py, scaling_report.py
tests/           every stage tested on CPU (causal masking, RoPE, learning, scaling fit, filters, dedup, decontamination)
```
