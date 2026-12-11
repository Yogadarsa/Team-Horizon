# Dataset

## Main experiment (protocol v1.0)

| File | Content |
|---|---|
| `mbppplus_main_90.jsonl` | 90 MBPP+ v0.2.0 tasks, 30 Easy / 30 Medium / 30 Hard. `test_list[0]` = visible test (from the MBPP+ prompt), `hidden_tests` = final evaluation program (all base + plus inputs) |
| `mbppplus_dev_6.jsonl` | 6 further MBPP+ tasks (2 per tier) for the integration check; not part of the results |
| `mbppplus_selection.csv` | every MBPP+ task: AST nodes, tier, number of test inputs, exclusion reason, draw order, selected (main/dev) |
| `mbppplus_selection.json` | MBPP+ version and SHA-256, evalplus version, seed, cut-points, counts, agreement with the pilot labels |
| `mbppplus_review.csv` | the 10 drawn tasks replaced in the manual review before the run, with criterion and evidence |
| `mbppplus_main_90_posthoc_flags.csv` | tasks found problematic after the run (empty until then); results are reported with and without them |

Built by `src/select_mbppplus.py` (see `docs/PROTOCOL.md`, section 3).

## Pilot (MBPP, sanitized)

| File | Content |
|---|---|
| `mbpp_final_30.jsonl` | 30 pilot tasks, 10 per difficulty level (manual labels) |
| `mbpp_initial_10.jsonl` | the first 10 tasks; all are also in `final_30` |
| `mbpp_difficulty_log.csv`, `mbpp_task_review.csv` | how the pilot tasks were chosen and labelled |

The pilot tasks are excluded from the main experiment.
