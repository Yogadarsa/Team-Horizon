# Main analysis: mbpp_final_30

Models: Qwen, DeepSeek, Seed-Coder. Tasks: 30 (same tasks for every model and strategy). Flagged after the run: 2 (MBPP/407, MBPP/468).

## 1. Effectiveness

### Solve rate (all tasks, 30 tasks)

| Model | A | B | C1 | C2 |
|---|---|---|---|---|
| Qwen | 24/30 (80%)<br>CI 63–90% | 27/30 (90%)<br>CI 74–97% | 27/30 (90%)<br>CI 74–97% | 27/30 (90%)<br>CI 74–97% |
| DeepSeek | 25/30 (83%)<br>CI 66–93% | 25/30 (83%)<br>CI 66–93% | 19/30 (63%)<br>CI 46–78% | 24/30 (80%)<br>CI 63–90% |
| Seed-Coder | 25/30 (83%)<br>CI 66–93% | 25/30 (83%)<br>CI 66–93% | 25/30 (83%)<br>CI 66–93% | 25/30 (83%)<br>CI 66–93% |

### Solve rate by difficulty (all tasks)

| Model | Tier | A | B | C1 | C2 |
|---|---|---|---|---|---|
| Qwen | Easy | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Qwen | Medium | 8/10 (80%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Qwen | Hard | 7/10 (70%) | 7/10 (70%) | 7/10 (70%) | 7/10 (70%) |
| DeepSeek | Easy | 10/10 (100%) | 10/10 (100%) | 8/10 (80%) | 10/10 (100%) |
| DeepSeek | Medium | 9/10 (90%) | 9/10 (90%) | 7/10 (70%) | 9/10 (90%) |
| DeepSeek | Hard | 6/10 (60%) | 6/10 (60%) | 4/10 (40%) | 5/10 (50%) |
| Seed-Coder | Easy | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Seed-Coder | Medium | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Seed-Coder | Hard | 5/10 (50%) | 5/10 (50%) | 5/10 (50%) | 5/10 (50%) |

### Solve rate (without flagged tasks, 28 tasks)

| Model | A | B | C1 | C2 |
|---|---|---|---|---|
| Qwen | 24/28 (86%)<br>CI 69–94% | 27/28 (96%)<br>CI 82–99% | 27/28 (96%)<br>CI 82–99% | 27/28 (96%)<br>CI 82–99% |
| DeepSeek | 25/28 (89%)<br>CI 73–96% | 25/28 (89%)<br>CI 73–96% | 19/28 (68%)<br>CI 49–82% | 24/28 (86%)<br>CI 69–94% |
| Seed-Coder | 25/28 (89%)<br>CI 73–96% | 25/28 (89%)<br>CI 73–96% | 25/28 (89%)<br>CI 73–96% | 25/28 (89%)<br>CI 73–96% |

### Solve rate by difficulty (without flagged tasks)

| Model | Tier | A | B | C1 | C2 |
|---|---|---|---|---|---|
| Qwen | Easy | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Qwen | Medium | 8/10 (80%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Qwen | Hard | 7/8 (88%) | 7/8 (88%) | 7/8 (88%) | 7/8 (88%) |
| DeepSeek | Easy | 10/10 (100%) | 10/10 (100%) | 8/10 (80%) | 10/10 (100%) |
| DeepSeek | Medium | 9/10 (90%) | 9/10 (90%) | 7/10 (70%) | 9/10 (90%) |
| DeepSeek | Hard | 6/8 (75%) | 6/8 (75%) | 4/8 (50%) | 5/8 (62%) |
| Seed-Coder | Easy | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Seed-Coder | Medium | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| Seed-Coder | Hard | 5/8 (62%) | 5/8 (62%) | 5/8 (62%) | 5/8 (62%) |

## 2. Statistical comparison

### Paired comparisons (all tasks)

Cochran's Q over the four strategies, then exact McNemar tests for every pair with Holm correction (6 pairs per model). Difference = second minus first, with 95% Newcombe interval; b = only the first solved, c = only the second solved.

**Qwen**: Cochran's Q = 5.40, df = 3, p = 0.145

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +10.0 pp | -3.5 to +24.9 | 0 | 3 | 0.250 | 1.000 |
| A vs C1 | +10.0 pp | -6.5 to +26.9 | 1 | 4 | 0.375 | 1.000 |
| A vs C2 | +10.0 pp | -3.5 to +24.9 | 0 | 3 | 0.250 | 1.000 |
| B vs C1 | +0.0 pp | -14.0 to +14.0 | 1 | 1 | 1.000 | 1.000 |
| B vs C2 | +0.0 pp | -11.0 to +11.0 | 0 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +0.0 pp | -14.0 to +14.0 | 1 | 1 | 1.000 | 1.000 |

**DeepSeek**: Cochran's Q = 11.88, df = 3, p = 0.008

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| A vs C1 | -20.0 pp | -37.4 to -1.3 | 7 | 1 | 0.070 | 0.422 |
| A vs C2 | -3.3 pp | -14.9 to +7.5 | 1 | 0 | 1.000 | 1.000 |
| B vs C1 | -20.0 pp | -37.4 to -1.3 | 7 | 1 | 0.070 | 0.422 |
| B vs C2 | -3.3 pp | -14.9 to +7.5 | 1 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +16.7 pp | -1.1 to +33.4 | 1 | 6 | 0.125 | 0.500 |

**Seed-Coder**: Cochran's Q = 0.00, df = 3, p = 1.000

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| A vs C1 | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| A vs C2 | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| B vs C1 | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| B vs C2 | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +0.0 pp | -9.8 to +9.8 | 0 | 0 | 1.000 | 1.000 |

### Paired comparisons (without flagged tasks)

Cochran's Q over the four strategies, then exact McNemar tests for every pair with Holm correction (6 pairs per model). Difference = second minus first, with 95% Newcombe interval; b = only the first solved, c = only the second solved.

**Qwen**: Cochran's Q = 5.40, df = 3, p = 0.145

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +10.7 pp | -4.3 to +27.6 | 0 | 3 | 0.250 | 1.000 |
| A vs C1 | +10.7 pp | -6.4 to +28.4 | 1 | 4 | 0.375 | 1.000 |
| A vs C2 | +10.7 pp | -4.3 to +27.6 | 0 | 3 | 0.250 | 1.000 |
| B vs C1 | +0.0 pp | -14.5 to +14.5 | 1 | 1 | 1.000 | 1.000 |
| B vs C2 | +0.0 pp | -13.0 to +13.0 | 0 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +0.0 pp | -14.5 to +14.5 | 1 | 1 | 1.000 | 1.000 |

**DeepSeek**: Cochran's Q = 11.88, df = 3, p = 0.008

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| A vs C1 | -21.4 pp | -40.3 to -1.1 | 7 | 1 | 0.070 | 0.422 |
| A vs C2 | -3.6 pp | -17.0 to +8.8 | 1 | 0 | 1.000 | 1.000 |
| B vs C1 | -21.4 pp | -40.3 to -1.1 | 7 | 1 | 0.070 | 0.422 |
| B vs C2 | -3.6 pp | -17.0 to +8.8 | 1 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +17.9 pp | -1.3 to +36.1 | 1 | 6 | 0.125 | 0.500 |

**Seed-Coder**: Cochran's Q = 0.00, df = 3, p = 1.000

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| A vs C1 | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| A vs C2 | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| B vs C1 | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| B vs C2 | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |
| C1 vs C2 | +0.0 pp | -11.5 to +11.5 | 0 | 0 | 1.000 | 1.000 |

## 3. Cost

### Cost per task (all tasks, means)

LLM calls = generate calls (C2 includes A's call). Code versions = code texts produced; test runs = visible-test executions by the strategy itself. Diagnostic runs are not included in the times.

| Model | Strategy | LLM calls | Input tok | Output tok | Tokens / solved | Code versions (distinct) | Test runs | Gen s | Exec s |
|---|---|---|---|---|---|---|---|---|---|
| Qwen | A | 1.00 | 91 | 108 | 249 | - (-) | - | 3.48 | 0.06 |
| Qwen | B | 1.20 | 130 | 124 | 282 | - (-) | - | 3.31 | 0.12 |
| Qwen | C1 | 4.43 | 2187 | 241 | 2697 | 1.20 (-) | - | 10.81 | 0.12 |
| Qwen | C2 | 4.87 | 2103 | 226 | 2588 | 1.37 (-) | - | 8.87 | 0.12 |
| DeepSeek | A | 1.00 | 91 | 131 | 266 | - (-) | - | 37.53 | 0.06 |
| DeepSeek | B | 1.37 | 192 | 221 | 495 | - (-) | - | 63.27 | 0.13 |
| DeepSeek | C1 | 4.40 | 2460 | 410 | 4530 | 2.40 (-) | - | 44.54 | 0.10 |
| DeepSeek | C2 | 3.73 | 1555 | 362 | 2396 | 2.33 (-) | - | 46.91 | 0.09 |
| Seed-Coder | A | 1.00 | 93 | 116 | 251 | - (-) | - | 3.13 | 0.07 |
| Seed-Coder | B | 1.13 | 125 | 157 | 339 | - (-) | - | 4.17 | 0.14 |
| Seed-Coder | C1 | 3.93 | 2188 | 387 | 3090 | 1.57 (-) | - | 10.43 | 0.12 |
| Seed-Coder | C2 | 4.37 | 1832 | 254 | 2504 | 1.60 (-) | - | 6.84 | 0.14 |

Paired Wilcoxon signed-rank tests on per-task cost (Holm over the 6 pairs per model and metric); median difference = second minus first.

| Model | Metric | Pair | Median difference | p (Holm) |
|---|---|---|---|---|
| Qwen | llm_calls | A vs B | +0.0 | 0.068 |
| Qwen | llm_calls | A vs C1 | +3.0 | 0.000 |
| Qwen | llm_calls | A vs C2 | +3.0 | 0.000 |
| Qwen | llm_calls | B vs C1 | +3.0 | 0.000 |
| Qwen | llm_calls | B vs C2 | +3.0 | 0.000 |
| Qwen | llm_calls | C1 vs C2 | +0.0 | 0.068 |
| Qwen | input_tokens | A vs B | +0.0 | 0.043 |
| Qwen | input_tokens | A vs C1 | +1516.0 | 0.000 |
| Qwen | input_tokens | A vs C2 | +1312.5 | 0.000 |
| Qwen | input_tokens | B vs C1 | +1497.5 | 0.000 |
| Qwen | input_tokens | B vs C2 | +1312.5 | 0.000 |
| Qwen | input_tokens | C1 vs C2 | -251.5 | 0.026 |
| DeepSeek | llm_calls | A vs B | +0.0 | 0.111 |
| DeepSeek | llm_calls | A vs C1 | +3.0 | 0.000 |
| DeepSeek | llm_calls | A vs C2 | +2.0 | 0.000 |
| DeepSeek | llm_calls | B vs C1 | +3.0 | 0.000 |
| DeepSeek | llm_calls | B vs C2 | +2.0 | 0.000 |
| DeepSeek | llm_calls | C1 vs C2 | +0.0 | 0.111 |
| DeepSeek | input_tokens | A vs B | +0.0 | 0.068 |
| DeepSeek | input_tokens | A vs C1 | +1674.0 | 0.000 |
| DeepSeek | input_tokens | A vs C2 | +1323.0 | 0.000 |
| DeepSeek | input_tokens | B vs C1 | +1674.0 | 0.000 |
| DeepSeek | input_tokens | B vs C2 | +1138.5 | 0.000 |
| DeepSeek | input_tokens | C1 vs C2 | -281.0 | 0.006 |
| Seed-Coder | llm_calls | A vs B | +0.0 | 0.091 |
| Seed-Coder | llm_calls | A vs C1 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | A vs C2 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | B vs C1 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | B vs C2 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | C1 vs C2 | +0.0 | 0.237 |
| Seed-Coder | input_tokens | A vs B | +0.0 | 0.127 |
| Seed-Coder | input_tokens | A vs C1 | +1630.0 | 0.000 |
| Seed-Coder | input_tokens | A vs C2 | +1305.5 | 0.000 |
| Seed-Coder | input_tokens | B vs C1 | +1630.0 | 0.000 |
| Seed-Coder | input_tokens | B vs C2 | +1305.5 | 0.000 |
| Seed-Coder | input_tokens | C1 vs C2 | -322.0 | 0.127 |

## 4. Behaviour

### Behaviour

First correct = first code passes all hidden tests. Repaired = first code wrong, final correct. Regressed = first code correct, final wrong. Untested final = the strategy did not run the visible test on the final code after its last change (A never tests). Visible-only = final code passes the visible test but fails the hidden tests.

| Model | Strategy | First correct | Repaired / first wrong | Regressed / first correct | Untested final | Visible-only |
|---|---|---|---|---|---|---|
| Qwen | A | 24/30 (80%) | 0 / 6 | 0 / 24 | all (by design) | - |
| Qwen | B | 24/30 (80%) | 3 / 6 | 0 / 24 | - | - |
| Qwen | C1 | 26/30 (87%) | 1 / 4 | 0 / 26 | - | - |
| Qwen | C2 | 24/30 (80%) | 3 / 6 | 0 / 24 | - | - |
| DeepSeek | A | 25/30 (83%) | 0 / 5 | 0 / 25 | all (by design) | - |
| DeepSeek | B | 25/30 (83%) | 0 / 5 | 0 / 25 | - | - |
| DeepSeek | C1 | 19/30 (63%) | 1 / 11 | 1 / 19 | - | - |
| DeepSeek | C2 | 25/30 (83%) | 0 / 5 | 1 / 25 | - | - |
| Seed-Coder | A | 25/30 (83%) | 0 / 5 | 0 / 25 | all (by design) | - |
| Seed-Coder | B | 25/30 (83%) | 0 / 5 | 0 / 25 | - | - |
| Seed-Coder | C1 | 25/30 (83%) | 1 / 5 | 1 / 25 | - | - |
| Seed-Coder | C2 | 25/30 (83%) | 0 / 5 | 0 / 25 | - | - |

