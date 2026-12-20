# Final Experimental Protocol v1.0

Team Horizon, KTU. Supervisor: Prof. Armantas Ostreika.
Version 1.0, 11 December 2026. This protocol is fixed before the main experiment. The task file and the strategy
code it refers to are frozen by their SHA-256 hashes in `docs/FROZEN.sha256`; `src/run_main.sh` refuses to start
the main run if any of them has changed. Any later change gets a new protocol version and is reported.

Technical details of the implementation (prompts, code extraction, every log field) are in `docs/METHODS.md`.
This document says what the experiment tests, on which data, under which budgets, and how it is analysed.

## 1. Research questions

The study asks whether more autonomy in LLM code generation gives better results, and at what computational cost.
It compares four strategies on the same tasks with the same models:

* **A**, one-shot: the model writes the code once.
* **B**, feedback loop: after each attempt the program runs the visible test; on failure the error goes back to
  the model, which can repair up to 5 times. The loop and its stop rules are fixed in code.
* **C1**, agent: the model decides at every step which tool to use (write, read, check syntax, run the visible
  test, submit) and when to stop, within fixed limits. It writes its own first code.
* **C2**, agent starting from A's code: the same agent, but its first code version is exactly A's answer. C2 vs B
  isolates who controls the repair process (fixed rules vs the model); C1 vs C2 isolates the effect of the agent
  writing its own first code.

Research questions:

* **RQ1 (effectiveness).** Do B, C1 and C2 solve more tasks than A, and does C1 or C2 solve more than B? Is the
  answer the same for every model and difficulty tier?
* **RQ2 (cost).** How many LLM calls, tokens, code versions, test runs and how much time does each strategy use,
  and how does the solve rate relate to that cost?
* **RQ3 (behaviour).** How do the repair steps and the agent's decisions change the code: how often is a wrong first
  solution repaired, how often is a correct one broken, how often is the final code submitted without testing,
  and how often does code pass the visible test but fail the hidden tests?
* **RQ4 (model dependence).** Do the effects in RQ1–RQ3 differ between the three models?

Expectations from the pilot (30 MBPP tasks), stated before the main run: B solves at least as many tasks as A at a
small extra cost; C1 and C2 do not solve more tasks than B but cost several times more LLM calls and tokens; the
effect of the agent depends on the model. These are expectations, not claims; the main run tests them.

## 2. Experimental design

Full factorial, paired design: 3 models × 4 strategies × 90 tasks = **1,080 runs**. Every strategy is run once per
task and model with greedy decoding, so a run is deterministic and pass@1 is the outcome. All comparisons are
paired on the task (the same 90 tasks for every model and strategy).

Pilot and main data are kept apart: the 30 pilot tasks (`Dataset/mbpp_final_30.jsonl`; the 10 initial tasks are a
subset) were used to develop and tune the prompts, limits and code, and are excluded from the main task set.

## 3. Dataset and task selection

**Source.** MBPP+ v0.2.0 from EvalPlus (Liu et al., 2023), file `MbppPlus-v0.2.0.jsonl` (378 tasks), downloaded
through the `evalplus` package 0.3.1, SHA-256
`b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad`. MBPP+ keeps the MBPP task descriptions and
adds on average about 35 times more test inputs, with expected outputs from a corrected reference solution.

**Selection** (`src/select_mbppplus.py`; every task and the reason it was kept or excluded is in
`Dataset/mbppplus_selection.csv`):

| Step | Rule | Tasks left |
|---|---|---|
| 0 | MBPP+ v0.2.0 | 378 |
| 1 | Exclude the 28 pilot tasks that are in MBPP+ (MBPP/407 and 408 are not in MBPP+) | 350 |
| 2 | Exclude tasks that EvalPlus grades with a special rule (set comparison, "not None", custom oracle), so that every task uses the same comparison rule | 338 |
| 3 | Exclude tasks whose visible test does not call the task's function, whose inputs or outputs cannot be written back exactly as Python values, or whose reference solution fails or needs more than 2 s for all inputs | 328 |
| 4 | The reference solution must pass the visible test and the full hidden test program inside our sandbox with the experiment's limits | 327 eligible |

**Difficulty.** Measured by the size of the reference solution: the number of nodes in its abstract syntax tree
(AST). The tiers are thirds of the 327 eligible tasks: **Easy ≤ 21 nodes, Medium 22–32, Hard ≥ 33** (pool sizes
123 / 97 / 107). We checked the rule on the 28 pilot tasks, which have our earlier manual labels and are not in
the pool: Spearman ρ = 0.85 between node count and manual label; the rule gives the same tier for 20 of 28 tasks
and is never two tiers off. The tier is fixed by the rule; nobody changes it by hand.

**Drawing.** Within each tier the tasks are shuffled with a fixed seed (2026) and the first 30 are taken: **90 main
tasks, 30 per tier** (`Dataset/mbppplus_main_90.jsonl`). The next 2 per tier form a separate **development set of
6 tasks** (`Dataset/mbppplus_dev_6.jsonl`) for the integration check (section 10). Neither set overlaps the pilot.

**Manual review before the run.** The pilot showed that some benchmark tasks are flawed (MBPP/407 and 468: the
tests contradict the task text). Before the run all drawn tasks were read, and for suspicious ones a natural,
correct solution was written and run against the hidden tests. A task is flawed if a reasonable solution that
follows the task text and the visible test is rejected by the hidden tests because:

* **(A)** the reference solution contradicts the task text;
* **(B)** the tests depend on a choice that neither the task text nor the visible test states;
* **(C)** hidden inputs are outside what the task describes;
* **(D)** the expected values are inexact (for example float arithmetic for an integer result).

Ten drawn tasks were flawed and were replaced by the next task of the same tier in the same random order:
MBPP/267, 287, 415, 430, 576, 589, 622, 739, 785, 806. Reasons and evidence are in `Dataset/mbppplus_review.csv`.
Tasks found flawed **after** the run are not replaced or removed; they are listed in
`Dataset/mbppplus_main_90_posthoc_flags.csv` with the criterion, and every result is reported with and without them.

*Added after the run (outcome of the rule above, the rule itself is unchanged):* 11 tasks were flagged. Eight were
solved by no model and no strategy (MBPP/109, 311, 771, 792: criterion B; MBPP/398, 427, 448, 597: criterion C).
A second review of all 90 tasks, using the same criteria, added three more (MBPP/294 and 755: criterion B;
MBPP/391: criterion C). Together with the ten tasks replaced before the run, 21 of the 100 drawn tasks had tests
that contradict or go beyond their description.

Final set: reference solutions have 10–21 AST nodes (Easy, median 17), 22–32 (Medium, median 28) and 33–258
(Hard, median 48); each task has 39–131 hidden test inputs (median 108).
*Note added after the run:* MBPP+ keeps the original MBPP inputs, so in 89 of the 90 tasks one hidden input is the
input of the visible test; without it and repeated inputs, 35–129 distinct new inputs remain per task.

## 4. Tests: visible, diagnostic, hidden

| Test | What it is | Who sees or uses it |
|---|---|---|
| **Visible test** | The one `assert` in the MBPP+ prompt. It is part of the task prompt. | Shown to the model in every strategy. B runs it after every attempt; C runs it when the agent chooses `run_tests`. Its error message is the only feedback. |
| **Hidden tests** | All MBPP+ inputs (base + plus) with the expected outputs, compared as EvalPlus does: exact equality; for floats, closeness with rtol 1e-7 and atol ≥ 1e-6. | Used once, after the strategy has finished, on the final code. This decides `solved`. |
| **Diagnostic runs** | (1) The first code on the hidden tests, to measure repairs and regressions. (2) The final code on the visible test, for A (which never tests). | Recorded only. Never shown to the model, never used in any decision of the strategy, timed separately. |

Integrity of the separation:

* No hidden-test result reaches the model or any control decision. In the code the diagnostic results are written
  only to the result row, after or beside the strategy's own steps; the self-tests check that the hidden tests are
  never in a prompt.
* Generated code cannot read the task files: the sandbox blocks reading the project folder (sandbox test SEC-12).
* The hidden-test program was checked against EvalPlus's own checker on all 168 distinct codes from the pilot:
  the verdicts agree on 168 of 168 (`src/check_mbppplus_harness.py`).

## 5. Models and generation settings

| | Qwen | DeepSeek | Seed-Coder |
|---|---|---|---|
| Model | Qwen2.5-Coder-7B-Instruct | DeepSeek-Coder-V2-Lite-Instruct | Seed-Coder-8B-Instruct |
| Type | dense, 7B | mixture of experts, 16B (2.4B active) | dense, 8B |
| Revision | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | `e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11` | `1c5af72afa21c22c9272a0b60a3a404195e88fcd` |
| Environment | transformers 5.20.2 | transformers 4.57.6 (`--no-remote-code`) | transformers 5.20.2 (`--no-remote-code`) |

The same for all models: bfloat16 without quantization, greedy decoding, at most 512 new tokens per call, the
model's own chat template, one NVIDIA A100 40 GB on the KTU JupyterHub server. The prompts are the ones of the
pilot (`docs/METHODS.md` section 3) and are not changed. Library versions, GPU and model revision are saved with
every run.

## 6. Strategies, budgets and stop rules

| | A | B | C1 / C2 |
|---|---|---|---|
| Who decides the next step | nobody (one call) | fixed program | the model (agent) |
| Max LLM calls | 1 | 6 (1 + 5 repairs) | 24 agent steps, 1 call each (C2: A's call is step 1) |
| Max code versions | 1 | 6 | 6 saved versions |
| Visible-test runs | 0 | after every attempt (max 6) | when the agent chooses `run_tests` (max 24) |
| Feedback | none | compiler error with line, or "expected X, got Y" | the same messages, as the result of the chosen tool |
| Stop rules | after the call | visible test passes; 5 repairs used; same code with the same error as before | agent submits; it tries to save a 7th version; 24 steps used; the same code saved 3 times in a row |
| Invalid replies | - | - | no valid action: a format message is the observation and the step counts; code without an action line is taken as `write_code`; only the first action of a reply is run; code sent with another action is not saved and the agent is told so |

Equal code-version limits do not mean equal computational budgets: an agent may use up to 24 LLM calls where B
uses at most 6, and every agent call also re-reads the whole conversation. That is why cost is measured separately
(section 7) and not assumed equal.

Execution limits for every run of generated code (feedback, final and diagnostic runs): 10 s wall time, CPU limit,
1024 MB memory, 10 MB per file and per output stream, inside the sandbox (section 8).

As the supervisor asked, the agent architecture is **not** changed to prevent the behaviours seen in the pilot
(breaking correct code, submitting without testing, fitting the visible test). They are measured (RQ3).

## 7. Metrics and resource accounting

**Effectiveness.** Solved = the final code passes all hidden tests (pass@1, greedy). Reported per model, strategy
and tier. Also: pass rate of the first code (diagnostic).

**Resource accounting.** Each quantity is counted separately; one is not used as a proxy for another.

| Term | Definition | A | B | C |
|---|---|---|---|---|
| LLM call | one generation request to the model | 1 | 1 per attempt | 1 per step |
| Agent step | one agent decision (one LLM call and the tool it chose) | - | - | = LLM calls |
| Repair iteration | an LLM call made because the previous code failed the visible test | 0 | LLM calls − 1 | not defined: an extra agent call is not necessarily a repair |
| Code version | a code text produced and kept by the strategy | 1 | answers with code | saved versions |
| Distinct code version | different code texts among them | | | |
| Code revision | code versions − 1 | | | |
| Test run | execution of the visible test on the code, done by the strategy | 0 | per compiled attempt | per `run_tests` on compiled code |
| Input / output tokens | summed over all calls; input includes the whole conversation each time | | | |
| Generation time | wall time of all LLM calls | | | |
| Execution time | feedback runs + the final hidden-test run | | | |
| Diagnostic time | diagnostic runs; **not** part of execution or total time | | | |

Derived cost metrics: tokens per solved task (all tokens / solved tasks), calls per solved task.

In the pilot the first diagnostic run of B and C was not timed. From v1.0 it is timed and saved in its own column
(`diagnostic_exec_time_s`); it is excluded from the strategies' cost because it is not part of any strategy.
Execution time is therefore counted the same way for all strategies: the strategy's own test runs plus the final
evaluation. Generation time depends on the server load and the model implementation (DeepSeek is much slower), so
time is reported but tokens and calls are the main cost measures.

**Behaviour (RQ3).** Recorded per run:

* repaired: first code fails the hidden tests, final code passes;
* regressed: first code passes the hidden tests, final code fails;
* untested final submission: the strategy did not run the visible test on the final code after its last change
  (A never tests; B always tests unless the last answer had no code or did not compile); *note added after the run:*
  for the agent the paper reports whether the exact final code was tested at any step, because saving identical
  code again counts as a change in the logged flag;
* visible-only: final code passes the visible test but fails the hidden tests;
* agent actions: counts per tool, action sequences, format errors, stop reasons.

## 8. Execution environment and sandbox validation

Generated code runs in a new Python process with three layers: Linux namespaces (no network, own process tree;
`net+pid` on the KTU server), a Python audit hook (reads only in the run's own folder and Python's folders, writes
only in its own folder, the project folder and private config never readable, no processes, sockets or `ctypes`),
and resource limits (time, CPU, memory, file and output size). Details: `docs/METHODS.md` section 5.

All 15 security tests (SEC-01 to SEC-15) pass on the KTU server, run with dummy files, low limits (2 s, 256 MB,
1 MB) and a local listener only. The full table is in `results/analysis/sandbox_tests.md` and in `docs/METHODS.md`.
Four tests failed before the last sandbox changes and were fixed (SEC-03, SEC-06, SEC-10, SEC-11). After the
changes all 420 saved pilot solutions and all 322 feedback checks gave the same result as in the original runs.

**Remaining limitation.** The KTU server does not allow mount namespaces, so the file-system rules are enforced by
the Python audit hook, not by the kernel. Code that escapes the Python level (for example through a compiled
extension) could in principle read files the hook blocks. The risk is low for model-written solutions to small
tasks, the network and process isolation are enforced by the kernel, and no run in the pilot tried such access.
No further sandbox work is planned at this stage.

## 9. Statistical analysis

Fixed before the run and implemented in `src/analyze_main.py` (already tested on the pilot data).

1. Solve rate per model × strategy and per tier with 95% Wilson intervals.
2. Per model: Cochran's Q test over the four strategies (paired binary outcomes).
3. Per model: exact McNemar tests for all 6 strategy pairs, Holm correction within the model. Effect size: the
   paired difference in solve rate with its 95% Newcombe interval, plus the discordant counts (tasks solved only by
   the first or only by the second strategy).
4. Cost: per-task LLM calls and input tokens compared with paired Wilcoxon signed-rank tests (Holm), reported with
   the median paired difference. Means and tokens per solved task are reported for every strategy.
5. Behaviour metrics (section 7) as counts and rates, per model and strategy.
6. Everything with and without the tasks flagged after the run.

Significance level 0.05 after correction. With 90 paired tasks, small differences can stay non-significant;
the intervals are reported so that "no significant difference" is not read as "no difference".

**Interpretation rules.** A strategy is not called the overall winner unless it is better on every metric that
matters for the question. Effectiveness and cost are reported side by side; for example, in the pilot B solved
the most tasks at low cost, but A had the lowest tokens per solved task. Results apply to these models, MBPP+-style
tasks and these budgets; they are not generalised to larger models or multi-file tasks.

## 10. Procedure

1. Selection and review of the tasks (done, section 3).
2. Integration check of MBPP+ (done offline: section 4; scripted end-to-end check of A, B, C1, C2 on the 6 dev
   tasks passes).
3. Development run: all 3 models × 4 strategies on the 6 dev tasks (`PHASE=dev bash src/run_main.sh`). Check that
   every run finishes, the logs are complete and the new fields are filled. Dev results are not part of the study.
4. Freeze: commit the code and data, write `docs/FROZEN.sha256`, tag the commit `protocol-v1.0`.
5. Main run: `PHASE=main bash src/run_main.sh` (1,080 runs; one model per GPU; `RESUME=--resume` after an
   interruption, finished tasks are kept).
6. Checks: extraction verification, re-check of all final results in the sandbox, then `src/analyze_main.py` and
   the manual failure analysis.

## 11. Threats to validity (short)

* Internal: greedy decoding makes runs repeatable but gives one sample per task; prompt wording can change the
  agent's behaviour (seen in the pilot), which is why prompts are frozen; the difficulty rule is a proxy.
* External: three small open models, single-function Python tasks, one visible test as feedback.
* Construct: the hidden tests define "correct"; flawed tasks are handled as in section 3.
* Conclusion: 90 paired tasks per model; multiple comparisons are corrected (Holm).

## 12. Files

| File | Content |
|---|---|
| `Dataset/mbppplus_main_90.jsonl`, `mbppplus_dev_6.jsonl` | the task files (prompt, visible test, hidden test program) |
| `Dataset/mbppplus_selection.csv`, `.json` | every MBPP+ task with its exclusion reason, AST nodes, tier and draw order; versions and counts |
| `Dataset/mbppplus_review.csv` | the 10 tasks replaced in the manual review, with criterion and evidence |
| `src/select_mbppplus.py` | builds the task files (`--check` rebuilds and compares) |
| `src/check_mbppplus_harness.py` | our hidden-test program vs EvalPlus's checker |
| `src/run_main.sh` | dev and main runs |
| `src/analyze_main.py` | the analysis of section 9 |
| `docs/FROZEN.sha256` | hashes of the frozen files |
