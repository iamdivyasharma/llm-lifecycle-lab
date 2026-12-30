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
| K | Custom GPU kernel | Fused RMSNorm in Triton (forward + backward, fp32 math inside); benchmarked against PyTorch eager, `torch.compile` and Liger-Kernel as effective bandwidth vs GPU peak; end-to-end training step of the stage-3 GPT | built, correctness tested (Triton CPU interpreter); GPU benchmark not run yet |

Results: _run me_ (`notebooks/kaggle_stage1-3_pretraining.ipynb` for stages 1-3).

## Custom kernel: fused RMSNorm

`src/lifecycle/kernels/rmsnorm.py` fuses RMSNorm into one forward and one backward kernel. RMSNorm is memory-bound: PyTorch eager runs it as several kernels, each reading and writing the whole tensor, so fusing it cuts memory traffic. The backward reduces the weight gradient without atomics (strided rows per program, partial sums, one final sum).

- Correctness: forward, input gradient and weight gradient match PyTorch autograd (`tests/test_kernels.py`, runs on GPU or with `TRITON_INTERPRET=1` on CPU); swapped into the GPT, loss is identical and gradients match to 2e-8.
- Benchmark: `python scripts/bench_rmsnorm.py` (notebook `notebooks/kaggle_triton_rmsnorm.ipynb`). Results go to `results/kernels/rmsnorm.md`. Not run yet.

## Layout
```
src/lifecycle/   curate.py (stage 1), tokenizer.py (2), model.py + scaling.py (3)
src/rllab/       reward, data and GRPO math for stages 5-8
scripts/         prepare_data.py, pretrain.py, scaling_report.py
tests/           every stage tested on CPU (causal masking, RoPE, learning, scaling fit, filters, dedup, decontamination)
```
