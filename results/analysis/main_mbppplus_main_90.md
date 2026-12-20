# Main analysis: mbppplus_main_90

Models: Qwen, DeepSeek, Seed-Coder. Tasks: 90 (same tasks for every model and strategy). Flagged after the run: 11 (MBPP/109, MBPP/294, MBPP/311, MBPP/391, MBPP/398, MBPP/427, MBPP/448, MBPP/597, MBPP/755, MBPP/771, MBPP/792).

## 1. Effectiveness

### Solve rate (all tasks, 90 tasks)

| Model | A | B | C1 | C2 |
|---|---|---|---|---|
| Qwen | 64/90 (71%)<br>CI 61–79% | 67/90 (74%)<br>CI 65–82% | 68/90 (76%)<br>CI 66–83% | 69/90 (77%)<br>CI 67–84% |
| DeepSeek | 59/90 (66%)<br>CI 55–75% | 60/90 (67%)<br>CI 56–76% | 50/90 (56%)<br>CI 45–65% | 59/90 (66%)<br>CI 55–75% |
| Seed-Coder | 65/90 (72%)<br>CI 62–80% | 66/90 (73%)<br>CI 63–81% | 68/90 (76%)<br>CI 66–83% | 68/90 (76%)<br>CI 66–83% |

### Solve rate by difficulty (all tasks)

| Model | Tier | A | B | C1 | C2 |
|---|---|---|---|---|---|
| Qwen | Easy | 25/30 (83%) | 25/30 (83%) | 26/30 (87%) | 25/30 (83%) |
| Qwen | Medium | 22/30 (73%) | 23/30 (77%) | 22/30 (73%) | 23/30 (77%) |
| Qwen | Hard | 17/30 (57%) | 19/30 (63%) | 20/30 (67%) | 21/30 (70%) |
| DeepSeek | Easy | 21/30 (70%) | 21/30 (70%) | 20/30 (67%) | 21/30 (70%) |
| DeepSeek | Medium | 25/30 (83%) | 25/30 (83%) | 21/30 (70%) | 24/30 (80%) |
| DeepSeek | Hard | 13/30 (43%) | 14/30 (47%) | 9/30 (30%) | 14/30 (47%) |
| Seed-Coder | Easy | 23/30 (77%) | 23/30 (77%) | 25/30 (83%) | 24/30 (80%) |
| Seed-Coder | Medium | 22/30 (73%) | 22/30 (73%) | 22/30 (73%) | 23/30 (77%) |
| Seed-Coder | Hard | 20/30 (67%) | 21/30 (70%) | 21/30 (70%) | 21/30 (70%) |

### Solve rate (without flagged tasks, 79 tasks)

| Model | A | B | C1 | C2 |
|---|---|---|---|---|
| Qwen | 62/79 (78%)<br>CI 68–86% | 65/79 (82%)<br>CI 72–89% | 68/79 (86%)<br>CI 77–92% | 67/79 (85%)<br>CI 75–91% |
| DeepSeek | 57/79 (72%)<br>CI 61–81% | 58/79 (73%)<br>CI 63–82% | 50/79 (63%)<br>CI 52–73% | 57/79 (72%)<br>CI 61–81% |
| Seed-Coder | 64/79 (81%)<br>CI 71–88% | 65/79 (82%)<br>CI 72–89% | 66/79 (84%)<br>CI 74–90% | 67/79 (85%)<br>CI 75–91% |

### Solve rate by difficulty (without flagged tasks)

| Model | Tier | A | B | C1 | C2 |
|---|---|---|---|---|---|
| Qwen | Easy | 25/28 (89%) | 25/28 (89%) | 26/28 (93%) | 25/28 (89%) |
| Qwen | Medium | 21/26 (81%) | 22/26 (85%) | 22/26 (85%) | 22/26 (85%) |
| Qwen | Hard | 16/25 (64%) | 18/25 (72%) | 20/25 (80%) | 20/25 (80%) |
| DeepSeek | Easy | 21/28 (75%) | 21/28 (75%) | 20/28 (71%) | 21/28 (75%) |
| DeepSeek | Medium | 23/26 (88%) | 23/26 (88%) | 21/26 (81%) | 22/26 (85%) |
| DeepSeek | Hard | 13/25 (52%) | 14/25 (56%) | 9/25 (36%) | 14/25 (56%) |
| Seed-Coder | Easy | 23/28 (82%) | 23/28 (82%) | 25/28 (89%) | 24/28 (86%) |
| Seed-Coder | Medium | 22/26 (85%) | 22/26 (85%) | 21/26 (81%) | 23/26 (88%) |
| Seed-Coder | Hard | 19/25 (76%) | 20/25 (80%) | 20/25 (80%) | 20/25 (80%) |

## 2. Statistical comparison

### Paired comparisons (all tasks)

Cochran's Q over the four strategies, then exact McNemar tests for every pair with Holm correction (6 pairs per model). Difference = second minus first, with 95% Newcombe interval; b = only the first solved, c = only the second solved.

**Qwen**: Cochran's Q = 4.42, df = 3, p = 0.219

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +3.3 pp | -1.2 to +8.0 | 0 | 3 | 0.250 | 1.000 |
| A vs C1 | +4.4 pp | -3.4 to +12.3 | 4 | 8 | 0.388 | 1.000 |
| A vs C2 | +5.6 pp | +0.2 to +11.1 | 0 | 5 | 0.062 | 0.375 |
| B vs C1 | +1.1 pp | -5.9 to +8.2 | 4 | 5 | 1.000 | 1.000 |
| B vs C2 | +2.2 pp | -1.9 to +6.5 | 0 | 2 | 0.500 | 1.000 |
| C1 vs C2 | +1.1 pp | -5.3 to +7.5 | 3 | 4 | 1.000 | 1.000 |

**DeepSeek**: Cochran's Q = 11.00, df = 3, p = 0.012

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +1.1 pp | -2.2 to +4.4 | 0 | 1 | 1.000 | 1.000 |
| A vs C1 | -10.0 pp | -19.2 to -0.5 | 14 | 5 | 0.064 | 0.254 |
| A vs C2 | +0.0 pp | -6.5 to +6.5 | 4 | 4 | 1.000 | 1.000 |
| B vs C1 | -11.1 pp | -20.0 to -1.9 | 14 | 4 | 0.031 | 0.185 |
| B vs C2 | -1.1 pp | -8.0 to +5.8 | 5 | 4 | 1.000 | 1.000 |
| C1 vs C2 | +10.0 pp | +1.0 to +18.7 | 4 | 13 | 0.049 | 0.245 |

**Seed-Coder**: Cochran's Q = 2.79, df = 3, p = 0.425

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +1.1 pp | -2.4 to +4.7 | 0 | 1 | 1.000 | 1.000 |
| A vs C1 | +3.3 pp | -3.6 to +10.4 | 3 | 6 | 0.508 | 1.000 |
| A vs C2 | +3.3 pp | -1.2 to +8.1 | 0 | 3 | 0.250 | 1.000 |
| B vs C1 | +2.2 pp | -4.4 to +8.9 | 3 | 5 | 0.727 | 1.000 |
| B vs C2 | +2.2 pp | -1.9 to +6.5 | 0 | 2 | 0.500 | 1.000 |
| C1 vs C2 | +0.0 pp | -6.0 to +6.0 | 3 | 3 | 1.000 | 1.000 |

### Paired comparisons (without flagged tasks)

Cochran's Q over the four strategies, then exact McNemar tests for every pair with Holm correction (6 pairs per model). Difference = second minus first, with 95% Newcombe interval; b = only the first solved, c = only the second solved.

**Qwen**: Cochran's Q = 7.88, df = 3, p = 0.049

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +3.8 pp | -1.5 to +9.6 | 0 | 3 | 0.250 | 1.000 |
| A vs C1 | +7.6 pp | -0.6 to +16.2 | 2 | 8 | 0.109 | 0.547 |
| A vs C2 | +6.3 pp | +0.2 to +13.1 | 0 | 5 | 0.062 | 0.375 |
| B vs C1 | +3.8 pp | -3.5 to +11.5 | 2 | 5 | 0.453 | 1.000 |
| B vs C2 | +2.5 pp | -2.4 to +8.0 | 0 | 2 | 0.500 | 1.000 |
| C1 vs C2 | -1.3 pp | -8.1 to +5.4 | 3 | 2 | 1.000 | 1.000 |

**DeepSeek**: Cochran's Q = 7.45, df = 3, p = 0.059

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +1.3 pp | -2.7 to +5.3 | 0 | 1 | 1.000 | 1.000 |
| A vs C1 | -8.9 pp | -19.0 to +1.5 | 12 | 5 | 0.143 | 0.592 |
| A vs C2 | +0.0 pp | -7.6 to +7.6 | 4 | 4 | 1.000 | 1.000 |
| B vs C1 | -10.1 pp | -19.9 to -0.1 | 12 | 4 | 0.077 | 0.461 |
| B vs C2 | -1.3 pp | -9.2 to +6.7 | 5 | 4 | 1.000 | 1.000 |
| C1 vs C2 | +8.9 pp | -0.9 to +18.4 | 4 | 11 | 0.118 | 0.592 |

**Seed-Coder**: Cochran's Q = 2.31, df = 3, p = 0.511

| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|
| A vs B | +1.3 pp | -3.1 to +5.9 | 0 | 1 | 1.000 | 1.000 |
| A vs C1 | +2.5 pp | -5.2 to +10.5 | 3 | 5 | 0.727 | 1.000 |
| A vs C2 | +3.8 pp | -1.6 to +9.7 | 0 | 3 | 0.250 | 1.000 |
| B vs C1 | +1.3 pp | -6.2 to +8.8 | 3 | 4 | 1.000 | 1.000 |
| B vs C2 | +2.5 pp | -2.4 to +8.0 | 0 | 2 | 0.500 | 1.000 |
| C1 vs C2 | +1.3 pp | -5.4 to +8.1 | 2 | 3 | 1.000 | 1.000 |

## 3. Cost

### Cost per task (all tasks, means)

LLM calls = generate calls (C2 includes A's call). Code versions = code texts produced; test runs = visible-test executions by the strategy itself. Diagnostic runs are not included in the times. Tokens / solved = all input and output tokens of all runs (failed runs included) divided by the number of solved tasks; x A = the same, relative to A for the same model.

| Model | Strategy | LLM calls | Input tok | Output tok | Tokens / solved | x A | Code versions (distinct) | Test runs | Gen s | Exec s |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen | A | 1.00 | 93 | 97 | 267 | 1.0 | 1.00 (1.00) | 0.00 | 2.41 | 0.21 |
| Qwen | B | 1.34 | 164 | 127 | 391 | 1.5 | 1.34 (1.19) | 1.34 | 3.13 | 0.29 |
| Qwen | C1 | 5.07 | 2846 | 272 | 4126 | 15.5 | 1.43 (1.22) | 1.34 | 7.01 | 0.19 |
| Qwen | C2 | 5.29 | 2675 | 250 | 3815 | 14.3 | 1.48 (1.33) | 1.40 | 6.23 | 0.30 |
| DeepSeek | A | 1.00 | 93 | 96 | 288 | 1.0 | 1.00 (1.00) | 0.00 | 10.51 | 0.09 |
| DeepSeek | B | 1.46 | 192 | 157 | 524 | 1.8 | 1.46 (1.06) | 1.40 | 17.31 | 0.18 |
| DeepSeek | C1 | 4.20 | 2202 | 314 | 4529 | 15.7 | 2.30 (1.21) | 0.89 | 34.78 | 0.13 |
| DeepSeek | C2 | 4.44 | 2142 | 339 | 3785 | 13.1 | 2.69 (1.56) | 0.83 | 37.43 | 0.14 |
| Seed-Coder | A | 1.00 | 95 | 104 | 275 | 1.0 | 1.00 (1.00) | 0.00 | 2.74 | 0.09 |
| Seed-Coder | B | 1.19 | 133 | 128 | 356 | 1.3 | 1.19 (1.04) | 1.19 | 3.34 | 0.16 |
| Seed-Coder | C1 | 3.80 | 2042 | 297 | 3096 | 11.3 | 1.42 (1.16) | 0.82 | 8.01 | 0.14 |
| Seed-Coder | C2 | 4.39 | 1852 | 232 | 2758 | 10.0 | 1.67 (1.20) | 1.29 | 6.19 | 0.17 |

Paired Wilcoxon signed-rank tests on per-task cost (Holm over the 6 pairs per model and metric); median difference = second minus first.

| Model | Metric | Pair | Median difference | p (Holm) |
|---|---|---|---|---|
| Qwen | llm_calls | A vs B | +0.0 | 0.001 |
| Qwen | llm_calls | A vs C1 | +3.0 | 0.000 |
| Qwen | llm_calls | A vs C2 | +3.0 | 0.000 |
| Qwen | llm_calls | B vs C1 | +3.0 | 0.000 |
| Qwen | llm_calls | B vs C2 | +3.0 | 0.000 |
| Qwen | llm_calls | C1 vs C2 | +0.0 | 0.479 |
| Qwen | input_tokens | A vs B | +0.0 | 0.001 |
| Qwen | input_tokens | A vs C1 | +1526.5 | 0.000 |
| Qwen | input_tokens | A vs C2 | +1234.0 | 0.000 |
| Qwen | input_tokens | B vs C1 | +1522.5 | 0.000 |
| Qwen | input_tokens | B vs C2 | +1234.0 | 0.000 |
| Qwen | input_tokens | C1 vs C2 | -288.0 | 0.000 |
| DeepSeek | llm_calls | A vs B | +0.0 | 0.000 |
| DeepSeek | llm_calls | A vs C1 | +3.0 | 0.000 |
| DeepSeek | llm_calls | A vs C2 | +3.0 | 0.000 |
| DeepSeek | llm_calls | B vs C1 | +2.5 | 0.000 |
| DeepSeek | llm_calls | B vs C2 | +2.0 | 0.000 |
| DeepSeek | llm_calls | C1 vs C2 | +0.0 | 0.248 |
| DeepSeek | input_tokens | A vs B | +0.0 | 0.000 |
| DeepSeek | input_tokens | A vs C1 | +1512.0 | 0.000 |
| DeepSeek | input_tokens | A vs C2 | +1357.0 | 0.000 |
| DeepSeek | input_tokens | B vs C1 | +1443.0 | 0.000 |
| DeepSeek | input_tokens | B vs C2 | +1270.0 | 0.000 |
| DeepSeek | input_tokens | C1 vs C2 | -238.5 | 0.328 |
| Seed-Coder | llm_calls | A vs B | +0.0 | 0.001 |
| Seed-Coder | llm_calls | A vs C1 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | A vs C2 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | B vs C1 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | B vs C2 | +3.0 | 0.000 |
| Seed-Coder | llm_calls | C1 vs C2 | +0.0 | 0.000 |
| Seed-Coder | input_tokens | A vs B | +0.0 | 0.004 |
| Seed-Coder | input_tokens | A vs C1 | +1533.0 | 0.000 |
| Seed-Coder | input_tokens | A vs C2 | +1291.0 | 0.000 |
| Seed-Coder | input_tokens | B vs C1 | +1528.0 | 0.000 |
| Seed-Coder | input_tokens | B vs C2 | +1291.0 | 0.000 |
| Seed-Coder | input_tokens | C1 vs C2 | -208.5 | 0.538 |

## 4. Behaviour

### Behaviour

First correct = first code passes all hidden tests. Repaired = first code wrong, final correct. Regressed = first code correct, final wrong. Untested final = no visible test after the last write_code action (as logged; saving the same code again counts as a change). Final code never tested = the exact final code was never run on the visible test at any step (agent only). A never tests. Visible-only = final code passes the visible test but fails the hidden tests.

| Model | Strategy | First correct | Repaired / first wrong | Regressed / first correct | Untested final | Final code never tested | Visible-only |
|---|---|---|---|---|---|---|---|
| Qwen | A | 64/90 (71%) | 0 / 26 | 0 / 64 | all (by design) | - | 12 |
| Qwen | B | 64/90 (71%) | 3 / 26 | 0 / 64 | 0 | - | 16 |
| Qwen | C1 | 66/90 (73%) | 2 / 24 | 0 / 66 | 7 | 0 | 13 |
| Qwen | C2 | 64/90 (71%) | 5 / 26 | 0 / 64 | 4 | 0 | 14 |
| DeepSeek | A | 59/90 (66%) | 0 / 31 | 0 / 59 | all (by design) | - | 11 |
| DeepSeek | B | 59/90 (66%) | 1 / 31 | 0 / 59 | 2 | - | 11 |
| DeepSeek | C1 | 52/90 (58%) | 0 / 38 | 2 / 52 | 49 | 35 | 12 |
| DeepSeek | C2 | 59/90 (66%) | 4 / 31 | 4 / 59 | 48 | 37 | 13 |
| Seed-Coder | A | 65/90 (72%) | 0 / 25 | 0 / 65 | all (by design) | - | 13 |
| Seed-Coder | B | 65/90 (72%) | 1 / 25 | 0 / 65 | 0 | - | 13 |
| Seed-Coder | C1 | 66/90 (73%) | 2 / 24 | 0 / 66 | 40 | 32 | 11 |
| Seed-Coder | C2 | 65/90 (72%) | 3 / 25 | 0 / 65 | 22 | 0 | 13 |

How the regressed runs ended (stop reason): max_versions_reached 3, repeated_code 3.

