# Out-of-distribution test: TAT-QA

TAT-QA (Zhu et al., ACL 2021, CC BY 4.0): 718 arithmetic dev questions from other companies' annual reports, other
annotators and question style; never trained on. Same prompt; base models get 3 FinQA worked examples, fine-tuned
models none. Scored with verifier v2's grounding plus TAT-QA's conventions (2-decimal gold, percent units).
Tables: [baselines.md](baselines.md) (strict), [separators.md](separators.md), [compare.md](compare.md).

**As first scored, fine-tuning looked harmful**: the fine-tuned 1.7B fell from 52.8% to 30.5% (answer from the
executed program). Error analysis showed why: 53% of its programs were rejected as malformed, e.g.
`subtract(73,260, 57,768)`. TAT-QA tables write thousands separators and FinQA's never do, so the fine-tuned models
copy them, and the program language reads each comma as a new argument. The untuned models, prompted with worked
examples, mostly drop the commas.

With the separators removed from the Program line and nothing else changed (`strip_thousands`, tested):

| Answer from executed program | Strict scoring | Separators stripped |
| --- | --- | --- |
| Qwen3-1.7B, untuned | 52.8% | 57.1% |
| **Qwen3-1.7B SFT** | 30.5% | **72.3%** (+15.2 vs untuned, p < 1e-14; ties Qwen3-8B, +1.5, p = 0.44) |
| Qwen3-1.7B SFT + GRPO | 37.5% | 75.1% (+2.8 vs SFT, p = 0.009) |
| Qwen3-4B, untuned | 51.0% | 51.5% |
| **Qwen3-4B SFT** | 43.9% | **77.7%** (+26.2 vs untuned; +7.0 vs Qwen3-8B, p < 0.001) |
| Qwen3-8B-AWQ, untuned | 67.4% | 70.8% |

What this means:
- The reasoning transfers: the fine-tuned models solve new companies' questions better than their untuned versions
  and than the 8B. What did not transfer was a surface convention absent from the training data.
- This is the narrowing fine-tuning causes, and it is why an out-of-distribution test belongs in every evaluation:
  the FinQA test set alone could never have shown it.
- The stripped numbers are post-hoc (the fix came from looking at these results), so both are reported. The fix
  itself is generic, not tuned to the data. The proper remedy is in training: add numbers written with separators
  (and other formats) to the SFT data, or normalise numbers before the program runs, as a production system would.
- GRPO also helps here: +2.8 points out of distribution, where greedy FinQA test showed no significant gain.
