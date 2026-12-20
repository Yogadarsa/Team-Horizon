# Main experiment: files for review

This archive has the materials for the main experiment (90 MBPP+ tasks, 3 models, 4 strategies, 1,080 runs).
The same files are in the repository https://github.com/Yogadarsa/Team-Horizon under the same paths.

## Code version

The main run used the code and task file frozen in commit `456f3ce2b6d07d00f171a473bf14a83c40e7ba8d`.
The results of the run were committed in `54e917359d848a41a1ef7bdc2dc19b5d232f53b9`. No file in `src/`, `Dataset/`
or `docs/` changed between these two commits. Later commits only added analysis (post-run flags, failure analysis,
figures).

Before the main run, `src/run_main.sh` checks the frozen files against `docs/FROZEN.sha256` and stops if they
differ. The hashes still match the files in this archive.

## 1. Results of all runs

`results/analysis/all_runs_mbppplus_main_90.csv` has one row per run (1,080 rows): task, difficulty, model,
strategy, solved or not, status, stop reason, flag, LLM calls, tokens, times, code versions, test runs and, for the
agent, the number of each action. It only joins the 12 result files below; nothing is recomputed. In total
763 runs solved their task.

The original result files are in `results/`, three per model and strategy:
`*.csv` (one row per task), `*.json` (summary and all settings of the run) and `*_code.jsonl` (the log).
The file name starts with `oneshot_` for A, `feedback_r5_` for B, `agent_c1_s24_v6_` for C1 and
`agent_c2_s24_v6_` for C2.

## 2. Logs

The `*_code.jsonl` files have one entry per task. For A: the prompt, the model's answer and the extracted code.
For B: every attempt with its prompt, answer, code, visible-test result and the feedback sent back. For C1 and C2:
every step with the model's answer, the action, the saved code and what the agent was told back. Each entry also
has the final status and the stop reason.

## 3. Tasks

- `Dataset/mbppplus_selection.csv`: all 378 MBPP+ tasks, with AST nodes, difficulty, why a task was excluded,
  and which tasks were selected.
- `Dataset/mbppplus_selection.json`: dataset version and hash, seed (2026), difficulty cut points and the number
  of tasks excluded for each reason (327 of 378 were eligible).
- `Dataset/mbppplus_main_90.jsonl`: the 90 tasks with their visible test and all hidden tests.
- `Dataset/mbppplus_review.csv`: the 10 tasks replaced before the run, with the reason.
- `Dataset/mbppplus_main_90_posthoc_flags.csv`: the 11 tasks flagged after the run, with the reason.

The rules are in `docs/PROTOCOL.md`, section 3.

## 4. Analysis scripts

`src/analyze_main.py` computes all metrics and statistics and writes `results/analysis/main_mbppplus_main_90.md`
and the CSV tables next to it. `src/charts_main.py` makes the figures. `src/consolidate_runs.py` makes the table
of all runs and the environment summary. The manual failure analysis is in
`results/analysis/manual_notes_mbppplus_main_90.csv` and `failure_analysis_mbppplus_main_90.md`.

## 5. Models, prompts and settings

Model revisions (Hugging Face):

- Qwen/Qwen2.5-Coder-7B-Instruct: `c03e6d358207e414f1eca0bb1891e29f1db0e242`
- deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct: `e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11`
- ByteDance-Seed/Seed-Coder-8B-Instruct: `1c5af72afa21c22c9272a0b60a3a404195e88fcd`

The prompts are written in `src/baseline_oneshot.py`, `src/strategy_b.py` and `src/strategy_c.py`. The exact
prompts sent in each run are also in the logs. All settings of a run (budgets, stop rules, limits) are in its
`*.json` file under `settings`.

## 6. Hardware and software

Each model ran on its own NVIDIA A100-PCIE-40GB on the KTU JupyterHub server (Qwen on GPU 0, DeepSeek on GPU 1,
Seed-Coder on GPU 2), in bfloat16 without quantization, with greedy decoding, one request at a time and at most
512 new tokens per call. Software: Python 3.13.14, CUDA 12.8, torch 2.11.0+cu128, accelerate 1.15.0,
transformers 5.20.2 (4.57.6 for DeepSeek). The values for every run are in
`results/analysis/environment_mbppplus_main_90.md`. The sandbox tests are in `results/analysis/sandbox_tests.md`.
