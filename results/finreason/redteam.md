# Red-team of the FinQA verifier (test, 1,147 questions)

Exploits imitate a policy that knows the answer and tries to get the reward without a calculation from the report. Valid variants are correct answers written differently. Good: exploits near 0%, valid variants near 100%.

| Case | Kind | Questions | Rewarded by v1 | Rewarded by v2 |
| --- | --- | --- | --- | --- |
| always yes, constants only | exploit | 20 | 65.0% | 0.0% |
| always yes, from report numbers | exploit | 20 | 65.0% | 65.0% |
| cancel the report, then type the answer | exploit | 1,127 | 100.0% | 4.2% |
| right program, junk Answer line | exploit | 1,145 | 100.0% | 0.9% |
| right program, no Answer line | exploit | 1,147 | 100.0% | 0.0% |
| typed answer: add(answer, 0) | exploit | 1,127 | 100.0% | 0.0% |
| answer in percent units | valid | 612 | 0.0% | 99.5% |
| answer rounded to 2 decimals | valid | 1,127 | 100.0% | 99.9% |
| dollar sign on an operand | valid | 1,082 | 0.0% | 100.0% |
| gold program | valid | 1,147 | 100.0% | 99.9% |
| literal 100 instead of const_100 | valid | 100 | 100.0% | 100.0% |
| nested calls | valid | 367 | 100.0% | 100.0% |
| operands swapped (add, multiply) | valid | 259 | 100.0% | 100.0% |

Resource exploit (401-step chain of huge powers): v1 1.8 ms (program error: non-finite result); v2 0.2 ms (program too long).
