# Step 4b: GRPO on the SFT model

Own implementation (`src/finreason/grpo.py`, `scripts/finqa_grpo.py`): vLLM samples 8 completions for each of 32
training questions per step, verifier v2 scores them (1 = right program and typed answer, 0.75 = right program,
wrong typed answer, 0 = anything else), advantage = reward minus the group mean, one on-policy update of a LoRA
(rank 16) on top of the merged SFT model. Best step chosen on 300 dev questions only. NVIDIA L4, bf16.
Stopped by the 120-minute limit at step 84 of 150 (one disconnect, resumed from the step-75 checkpoint).
Curves: [curves.png](curves.png), [gradients.png](gradients.png); run card: [run_card.md](run_card.md).

## Results

| | SFT | GRPO | Difference |
| --- | --- | --- | --- |
| **Test, greedy, answer from executed program** (1,147) | 69.0% | 69.7% | +0.7 [-0.4, +1.9], p = 0.32: not significant |
| Test, greedy, strict | 56.0% | 56.8% | +0.8 [-0.6, +2.2], p = 0.33: not significant |
| **Dev, one sample at temperature 1.0** (8 samples x 298 numeric questions) | 58.5% | 70.7% | **+12.2 [+9.8, +14.7]** |
| Dev, pass@8 (any of 8 samples right) | 77.5% | 75.8% | -1.7 |
| Dev, majority vote of 8 | 68.8% | 70.5% | +1.7 |
| Dev, greedy, at the chosen step 75 | 69.7% | 71.7% | +2.0 (chosen on dev, so optimistic) |

SFT across 3 seeds (test, greedy): 56.7 +- 0.7% strict, 69.0 +- 0.2% executed, so the SFT result is not a lucky seed.

## What it means

GRPO **sharpened** the model rather than teaching it new problems. Each sampled answer became far more reliable
(+12.2 points at temperature 1.0), but the set of questions it can solve in 8 tries did not grow (pass@8 77.5% ->
75.8%; 12 questions lost, 7 gained). Greedy decoding already picks the SFT model's most likely answer, which is
what RL concentrates probability on, so greedy accuracy barely moved. This matches Yue et al. 2025, "Does
reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?": RL with verifiable
rewards improves pass@1 and can lower pass@k at large k.

Practical consequence: after GRPO, majority voting stops helping (70.5% with 8 votes vs 70.5% with one sample),
so one sample gives what SFT needed 8 samples and a vote for: about 8x less inference compute for the same accuracy.

Signals during training (steps.jsonl):
- Mean reward 0.557 -> 0.675 (first vs last 10 steps); share of questions with a learning signal 66% -> 28%:
  the groups become unanimous as the policy sharpens, so later steps learn from fewer questions.
- KL to the SFT model stayed below 0.03 per token except one spike to 0.27 at step 61; no KL penalty was needed.
- Completion length flat at ~30 tokens, nothing truncated: no length hacking.
- Gradient norm 0.07 -> 0.26 as fewer, harder groups carry the signal.
- Cost: 7.6 s sampling vs 77 s training per step on the L4. Training dominates because every one of the 8
  completions re-encodes its ~1,400-token prompt; sharing the prompt's forward pass across a group is the obvious
  next speed-up.

To raise accuracy further, the ceiling has to move (pass@8 ~76-78%), which RL on this model does not do:
a larger student, or more varied correct training programs.
