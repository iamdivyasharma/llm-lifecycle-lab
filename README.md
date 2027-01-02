# llm-lifecycle-lab

Post-training and efficiency work on small open models, on NVIDIA A100, L4 and T4 GPUs.
The main project is **FinReason**; the repository also holds a custom Triton kernel and CPU-tested code for
pre-training a small GPT from scratch.

## FinReason: can a small model trained on the task beat a large one?

A company that needs financial-report question answering can prompt a large model or train a small one. FinReason
measures that choice end to end on [FinQA](https://github.com/czyssrs/FinQA) (8,281 expert-written questions over
S&P 500 earnings reports, each with a gold calculation): a grader that cannot be gamed, seven baselines from 0.6B to
8B, SFT, GRPO, full fine-tuning vs LoRA vs QLoRA, a larger student, and an out-of-distribution test on TAT-QA. Every
comparison is paired on the same questions with a 95% bootstrap interval and an exact McNemar test.

```mermaid
flowchart LR
    D["FinQA: 8,281 questions<br/>over earnings reports"] --> E["RL environment:<br/>model writes a program"]
    E --> V["Grader: runs the program,<br/>checks every number is in the report"]
    V --> B["7 baselines<br/>0.6B to 8B"]
    V --> S["LoRA SFT<br/>1.7B and 4B"]
    S --> G["GRPO<br/>reward = grader"]
    S --> M["Full vs LoRA<br/>vs QLoRA"]
    B & S & G & M --> T["FinQA test + TAT-QA<br/>out of distribution<br/>bootstrap CI + McNemar"]
```

| Result (FinQA test, 1,147 questions) | Strict | Answer from executed program |
| --- | --- | --- |
| Qwen3-1.7B, prompted with 3 worked examples | 26.3% | 36.6% |
| Qwen3-8B (AWQ), prompted with 3 worked examples | 57.0% | 61.1% |
| **Qwen3-1.7B after LoRA SFT** (3 seeds) | **56.7 ± 0.7%**: ties the 8B | **69.0 ± 0.2%**: +7.8 over the 8B |
| Qwen3-1.7B after SFT + GRPO | 56.8% | 69.7% (+0.7 over SFT, not significant; see section 7) |
| **Qwen3-4B after LoRA SFT** | **73.8%**: +16.8 over the 8B | **75.3%** |

![FinQA test accuracy: fine-tuned small models vs prompted larger ones](results/finreason/figures/finqa_models.png)

How to read the two columns: **Strict** counts an answer as right only if both the calculation the model writes and
the final number it types are right. **Answer from executed program** runs the model's calculation and uses that
result, as a system with a calculator tool would; it is higher when the model writes the right calculation but does
the arithmetic wrong. All test scores use the model's single most likely answer (greedy decoding).

Headline findings:
- A fine-tuned 1.7B matches a prompted 8B; a fine-tuned 4B beats it by 17 points. Training the 1.7B took 17 minutes
  on an A100 (72 on an L4), and the resulting model is about 5x smaller than the 8B it matches.
- LoRA matches full fine-tuning (+1.0 for full, not significant) at 1/3.5 of the memory and a 70 MB file instead of
  3.4 GB. QLoRA lost 3.6 points (p < 0.001) to save 0.3 GB: at this size it is the wrong tool.
- GRPO (reinforcement learning) made the model more consistent rather than teaching it new problems: each randomly
  sampled answer became 12 points more accurate, but the share of questions solved in any of 8 tries (pass@8) did not
  grow, so the single most likely answer barely changed. One sample after GRPO is as good as a vote over 8 before it.
- Out of distribution (TAT-QA, other companies' reports), fine-tuning first looked harmful (52.8% -> 30.5%). The cause
  was a format the training data never had: thousands separators, which the fine-tuned models copied into their
  programs. With them stripped, the fine-tuned 1.7B reaches 72.3% (+15.2 over its untuned self) and the 4B 77.7%
  (+7.0 over the 8B). Both numbers are reported.

### 1. Environment, data and verifier

`src/finreason/` turns FinQA into a single-turn RL environment. The model must end with a `Program:` line in FinQA's
calculation language; the reward comes from **executing that program** and comparing the result with the gold
answer (official rule: equal after rounding to 5 decimals), never from the number the model writes.
- Executor (`program.py`): FinQA's 10 operations, step references (`#0`), constants, table-row operations, nested calls.
- Label audit ([label_audit.md](results/finreason/label_audit.md)): executing every gold program reproduces 8,279 of
  8,281 gold answers (dev and test: all). The 2 exceptions come from one table with two rows named "fourth quarter".
- Splits: 6,251 train / 883 dev / 1,147 test. Dev questions are used for every choice made during the work (which
  student, which training step); the test set is used only for the final scores. Data is downloaded on first use and
  not stored here.

### 2. Red-teaming the grader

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

### 3. Baselines ([baselines.md](results/finreason/baselines.md))

Same prompt and 3 fixed worked examples from the training set for every model, greedy, verifier v2.

| Model | Strict | Answer from executed program |
| --- | --- | --- |
| Qwen3-8B-AWQ | 57.0% | 61.1% |
| Qwen3-4B-Instruct-2507 | 46.8% | 49.0% |
| Llama-3.1-8B-Instruct-AWQ | 40.5% | 45.6% |
| Qwen2.5-7B-Instruct-AWQ | 36.8% | 45.6% |
| Qwen3-1.7B (the student) | 26.3% | 36.6% |
| Qwen2.5-1.5B-Instruct | 9.5% | 14.4% |
| Qwen3-0.6B | 2.0% | 3.8% |

The student was chosen by a sampling pilot (300 dev questions, 8 samples): GRPO learns only from questions where some
samples are right and some wrong. Qwen3-0.6B solved 6.7% of questions in 8 tries, too few to learn from; Qwen3-1.7B
38.9%. With only 14% of questions giving a learning signal, SFT comes before RL.

### 4. SFT ([sft/](results/finreason/sft/), [compare.md](results/finreason/sft/compare.md))

LoRA (rank 16, every linear layer), 1 epoch on the 6,145 training questions that fit in 2,048 tokens, loss on the
answer tokens only, no worked examples at test time. Qwen3-1.7B: 26.3% -> 56.0% strict (+29.6, CI +26.7 to +32.6),
36.6% -> 69.0% executed. Against Qwen3-8B: -1.0 strict (p = 0.53, a tie), +7.8 executed (p = 1e-8). Three seeds:
56.7 ± 0.7% strict, 69.0 ± 0.2% executed. No test question comes from a report page used in training.

The first T4 run ran out of memory: a full causal-LM loss scores every position against the 151k-word vocabulary
(about 3.7 GB of logits per batch), although only the ~40 answer tokens carry labels. Projecting to the vocabulary
only at those positions gives the identical loss (checked against Hugging Face's) for a fraction of the memory.

### 5. Full fine-tuning vs LoRA vs QLoRA ([methods/](results/finreason/methods/))

| Qwen3-1.7B, same data, batches, loss and seed (L4) | Trained weights | Peak memory | Tokens/s | File to ship | Strict | Executed |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA r16 | 17.4M (1%) | 6.5 GB | 1,608 | 70 MB | 57.1% | 69.5% |
| QLoRA (4-bit NF4 base) | 17.4M | 6.2 GB | 1,250 | 70 MB | 53.5% (-3.6, p < 0.001) | 66.3% (-3.1, p < 0.001) |
| Full fine-tuning (fp32 master weights, 8-bit AdamW) | 1,721M | 22.9 GB | 1,644 | 3.44 GB | 58.2% (+1.0, p = 0.38) | 71.1% (+1.6, p = 0.09) |

At 1.7B parameters the weights are a small part of training memory, so QLoRA's 4-bit storage saves little, and its
adapters learn against a quantised model but are deployed on the 16-bit one. QLoRA is for models that do not fit in
16-bit; LoRA is the right default here.

![Full fine-tuning vs LoRA vs QLoRA: accuracy, memory and file size](results/finreason/figures/finetuning_methods.png)

### 6. A larger student

The same LoRA SFT on Qwen3-4B-Instruct-2507: 46.8% -> 73.8% strict, 49.0% -> 75.3% executed; +16.8 strict over
Qwen3-8B (p < 1e-34). Its pass@8 on dev is 81.9% against 71.1% for the fine-tuned 1.7B, and its typed answers agree
with its programs (1.5 points between the columns, against 13 for the 1.7B). 155 minutes and 12.9 GB on an L4.

### 7. GRPO ([grpo/](results/finreason/grpo/))

Own implementation (`src/finreason/grpo.py`, `scripts/finqa_grpo.py`): vLLM samples 8 completions for each of 32
questions per step with the current LoRA adapter hot-swapped in; the verifier scores them (1 = right, 0.75 = right
program but wrong typed answer, 0 = anything else); advantage = reward minus the group mean (no division by the
group's standard deviation, following Dr. GRPO); token-level loss; one on-policy update per batch; yes/no questions
excluded. The best step is chosen on 300 dev questions only. 84 steps, 123 minutes on an L4.

| | SFT | SFT + GRPO |
| --- | --- | --- |
| Test, greedy, executed / strict | 69.0% / 56.0% | 69.7% / 56.8% (+0.7, +0.8; not significant) |
| Dev, one sample at temperature 1.0 | 58.5% | **70.7%** (+12.2, CI +9.8 to +14.7) |
| Dev, pass@8 | 77.5% | 75.8% |
| Dev, majority vote of 8 | 68.8% | 70.5% |
| TAT-QA, greedy, separators stripped | 72.3% | 75.1% (+2.8, p = 0.009) |

![GRPO raised per-sample accuracy but not pass@8](results/finreason/figures/grpo_sharpening.png)

GRPO concentrated probability on answers the SFT model could already reach (pass@8 flat), the pattern reported by
Yue et al. (2025) for RL with verifiable rewards. Greedy decoding already picked those answers, so it barely moved;
sampling became far more reliable, removing the need for majority voting. Monitoring ([curves](results/finreason/grpo/curves.png),
[gradients](results/finreason/grpo/gradients.png)): reward 0.56 -> 0.68; the share of questions with a learning signal
fell 66% -> 28% as groups became unanimous; KL to the SFT model stayed under 0.03 per token bar one spike; completion
length flat at ~30 tokens (no length hacking). Training took 77 s per step against 7.6 s of sampling because each of
the 8 completions re-encodes its ~1,400-token prompt; sharing that prefix across the group is the obvious speed-up.
Raising the ceiling needs a stronger student (section 6), not more RL.

![GRPO training curves: reward, learning signal, gradient norm, length, KL, dev accuracy](results/finreason/grpo/curves.png)

### 8. Out of distribution: TAT-QA ([tatqa/](results/finreason/tatqa/))

718 arithmetic questions from TAT-QA's dev set (Zhu et al. 2021, CC BY 4.0): other companies' reports, other
annotators. Scored with the same grounding rules, adapted to TAT-QA's 2-decimal answers and percent units.

| Answer from executed program | Strict scoring | Thousands separators stripped |
| --- | --- | --- |
| Qwen3-1.7B, untuned | 52.8% | 57.1% |
| Qwen3-1.7B SFT | 30.5% | 72.3% (+15.2 vs untuned; ties Qwen3-8B) |
| Qwen3-1.7B SFT + GRPO | 37.5% | 75.1% |
| Qwen3-4B SFT | 43.9% | 77.7% (+7.0 vs Qwen3-8B, p < 0.001) |
| Qwen3-8B-AWQ, untuned | 67.4% | 70.8% |

![TAT-QA: strict scoring vs thousands separators stripped](results/finreason/figures/tatqa_transfer.png)

53% of the fine-tuned 1.7B's programs were malformed, e.g. `subtract(73,260, 57,768)`: TAT-QA writes thousands
separators, FinQA never does, and the program language reads each comma as a new argument. The reasoning transferred;
a surface convention missing from the training data did not. The stripped scores are post-hoc (the fix came from this
error analysis), so both are reported; the remedy belongs in training (numbers in several formats) or in a
normalisation step before execution.

### What I would do next
- Add number-format variety to the SFT data and re-test TAT-QA without any post-hoc fix.
- GRPO on the 4B student, which solves more questions in 8 tries than it answers right reliably, the gap GRPO closed
  for the 1.7B.
- Share the prompt's forward pass across each GRPO group to cut training time per step.

### Reproduce
Notebooks: `finreason_baselines_t4`, `finreason_sft`, `finreason_grpo`, `finreason_more`
(each with a smoke mode; results land in Google Drive and resume after a disconnect). Scripts: `finqa_eval.py`,
`finqa_sft.py` (`--method lora|qlora|full`), `finqa_grpo.py`, `tatqa_eval.py`, `finqa_compare.py` (paired tests).
Output tokens/s in the result tables depends on the GPU (T4 for the baselines, A100/L4 for the rest),
so compare speed only within one GPU.

## Custom kernel: fused RMSNorm in Triton

`src/lifecycle/kernels/rmsnorm.py` fuses RMSNorm into one forward and one backward kernel. RMSNorm is memory-bound: PyTorch eager runs it as several kernels, each reading and writing the whole tensor, so fusing it cuts memory traffic. The backward reduces the weight gradient without atomics (strided rows per program, partial sums, one final sum).

- Correctness: forward, input gradient and weight gradient match PyTorch autograd (`tests/test_kernels.py`, runs on GPU or with `TRITON_INTERPRET=1` on CPU); swapped into the GPT, loss is identical and gradients match to 2e-8.
- Benchmark (NVIDIA T4, fp16, 8 shapes from 4,096 x 1,024 to 16,384 x 8,192; [`results/kernels/rmsnorm.md`](results/kernels/rmsnorm.md)):

| Forward + backward, geometric mean over 8 shapes | Result |
| --- | --- |
| vs PyTorch eager (the model's own RMSNorm) | 9.39x faster |
| vs `torch.compile` | 1.14x faster (1.34-1.39x at 4,096 tokens, 1.01-1.05x at 16,384) |
| vs Liger-Kernel's Triton RMSNorm | 0.99x (on par) |
| Effective bandwidth | 67-76% of the T4's 320 GB/s peak; eager reaches about 8% |
| Max abs error vs an fp32 reference | 2.0e-3 (eager: 3.6e-3 to 4.1e-3) |
| End to end: one training step of the size-L GPT, batch 16 | 246.8 to 218.8 ms, +12.8% tokens/s |

![Effective bandwidth of RMSNorm implementations on a T4](results/kernels/rmsnorm_bandwidth.png)

  Eager runs RMSNorm as several kernels, each reading and writing the whole tensor, plus fp32 casts; the fused kernel
  reads and writes once, which is why it sits near the bandwidth roof. `torch.compile` also fuses and nearly matches at
  large sizes, but trails at smaller token counts. Run: `python scripts/bench_rmsnorm.py` (notebook
  `notebooks/triton_rmsnorm.ipynb`).

## Pre-training code (built and tested on CPU, not run at scale)
`src/lifecycle/`: data curation (quality rules, MinHash near-dedup, 13-gram decontamination), a 16k byte-level BPE
tokenizer, and a Llama-style GPT (RMSNorm, RoPE, SwiGLU) with a compute scaling-law fit; the kernel above was
benchmarked inside this GPT's training step.

## Layout
```
src/finreason/   program.py (executor), finqa.py, tatqa.py, verifier.py, env.py, evaluate.py, sft.py, grpo.py
src/lifecycle/   curate.py, tokenizer.py, model.py, scaling.py, kernels/rmsnorm.py
scripts/         finqa_* and tatqa_* (audit, red-team, eval, SFT, GRPO, reports, paired comparisons), bench_rmsnorm.py
notebooks/       GPU runners with smoke modes
tests/           CPU tests: executor, verifier exploits, rewards, SFT masking, GRPO update direction, TAT-QA scoring, kernels
```
