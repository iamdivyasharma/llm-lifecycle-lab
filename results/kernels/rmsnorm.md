# Fused RMSNorm in Triton vs PyTorch (Tesla T4, float16, triton 3.6.0, torch 2.11.0+cu130)

Effective bandwidth = bytes an ideal fused kernel moves (forward: read x, write y; forward+backward: also read x, dy and write dx) / median time. Peak for this GPU: 320 GB/s.

| Tokens x hidden | Implementation | Forward ms | Fwd+bwd ms | Fwd+bwd GB/s (% of peak) | Speedup vs eager (fwd+bwd) | Speedup vs torch.compile | Max abs error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4,096 x 1,024 | eager | 0.655 | 1.778 | 24 (7%) | 1.00x | 0.15x | 3.7e-03 |
| 4,096 x 1,024 | torch.compile | 0.078 | 0.265 | 158 (49%) | 6.71x | 1.00x | 2.0e-03 |
| 4,096 x 1,024 | triton (ours) | 0.076 | 0.196 | 214 (67%) | 9.07x | 1.35x | 2.0e-03 |
| 4,096 x 1,024 | liger-kernel | 0.077 | 0.198 | 212 (66%) | 8.97x | 1.34x | 2.0e-03 |
| 4,096 x 2,048 | eager | 0.989 | 3.449 | 24 (8%) | 1.00x | 0.11x | 3.6e-03 |
| 4,096 x 2,048 | torch.compile | 0.145 | 0.382 | 220 (69%) | 9.02x | 1.00x | 1.9e-03 |
| 4,096 x 2,048 | triton (ours) | 0.146 | 0.375 | 223 (70%) | 9.19x | 1.02x | 1.9e-03 |
| 4,096 x 2,048 | liger-kernel | 0.146 | 0.363 | 231 (72%) | 9.50x | 1.05x | 1.9e-03 |
| 4,096 x 4,096 | eager | 1.952 | 6.803 | 25 (8%) | 1.00x | 0.14x | 3.6e-03 |
| 4,096 x 4,096 | torch.compile | 0.282 | 0.980 | 171 (53%) | 6.94x | 1.00x | 2.0e-03 |
| 4,096 x 4,096 | triton (ours) | 0.284 | 0.731 | 230 (72%) | 9.31x | 1.34x | 2.0e-03 |
| 4,096 x 4,096 | liger-kernel | 0.294 | 0.715 | 235 (73%) | 9.52x | 1.37x | 2.0e-03 |
| 4,096 x 8,192 | eager | 3.868 | 13.488 | 25 (8%) | 1.00x | 0.15x | 3.9e-03 |
| 4,096 x 8,192 | torch.compile | 0.577 | 2.035 | 165 (52%) | 6.63x | 1.00x | 2.0e-03 |
| 4,096 x 8,192 | triton (ours) | 0.578 | 1.463 | 229 (72%) | 9.22x | 1.39x | 2.0e-03 |
| 4,096 x 8,192 | liger-kernel | 0.578 | 1.420 | 236 (74%) | 9.50x | 1.43x | 2.0e-03 |
| 16,384 x 1,024 | eager | 1.953 | 6.805 | 25 (8%) | 1.00x | 0.11x | 3.6e-03 |
| 16,384 x 1,024 | torch.compile | 0.295 | 0.753 | 223 (70%) | 9.04x | 1.00x | 2.0e-03 |
| 16,384 x 1,024 | triton (ours) | 0.290 | 0.719 | 233 (73%) | 9.47x | 1.05x | 2.0e-03 |
| 16,384 x 1,024 | liger-kernel | 0.291 | 0.747 | 224 (70%) | 9.10x | 1.01x | 2.0e-03 |
| 16,384 x 2,048 | eager | 3.884 | 13.513 | 25 (8%) | 1.00x | 0.11x | 3.9e-03 |
| 16,384 x 2,048 | torch.compile | 0.560 | 1.435 | 234 (73%) | 9.42x | 1.00x | 2.0e-03 |
| 16,384 x 2,048 | triton (ours) | 0.572 | 1.415 | 237 (74%) | 9.55x | 1.01x | 2.0e-03 |
| 16,384 x 2,048 | liger-kernel | 0.572 | 1.382 | 243 (76%) | 9.78x | 1.04x | 2.0e-03 |
| 16,384 x 4,096 | eager | 7.745 | 26.917 | 25 (8%) | 1.00x | 0.11x | 4.0e-03 |
| 16,384 x 4,096 | torch.compile | 1.103 | 2.834 | 237 (74%) | 9.50x | 1.00x | 2.0e-03 |
| 16,384 x 4,096 | triton (ours) | 1.106 | 2.775 | 242 (76%) | 9.70x | 1.02x | 2.0e-03 |
| 16,384 x 4,096 | liger-kernel | 1.154 | 2.760 | 243 (76%) | 9.75x | 1.03x | 2.0e-03 |
| 16,384 x 8,192 | eager | 15.475 | 53.654 | 25 (8%) | 1.00x | 0.11x | 4.1e-03 |
| 16,384 x 8,192 | torch.compile | 2.273 | 5.687 | 236 (74%) | 9.43x | 1.00x | 2.0e-03 |
| 16,384 x 8,192 | triton (ours) | 2.279 | 5.592 | 240 (75%) | 9.59x | 1.02x | 2.0e-03 |
| 16,384 x 8,192 | liger-kernel | 2.272 | 5.534 | 243 (76%) | 9.69x | 1.03x | 2.0e-03 |

Geometric-mean speedup of ours (forward+backward): 9.39x vs eager, 1.14x vs torch.compile, 0.99x vs Liger-Kernel.

## End to end: one training step of our GPT (size L, batch 16, median of 40 steps)

| Norm | Step ms | Tokens/s |
| --- | --- | --- |
| eager RMSNorm | 246.8 | 33,197 |
| triton RMSNorm | 218.8 | 37,446 |

End-to-end speedup: 1.128x (norms are a small share of a transformer step, so the gain is bounded).
