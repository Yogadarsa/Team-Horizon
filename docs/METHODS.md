# How Strategy A, B and C work

This file explains how we run Strategy A (one try), Strategy B (the model fixes its code using feedback) and
Strategy C (the model works as an agent and decides itself what to do next), in enough detail that someone else could repeat it and get the same results. The settings of every run are also
saved in its JSON file under `settings`.

## 1. Tasks

**Main experiment (from protocol v1.0).** 90 new tasks from MBPP+ v0.2.0 (EvalPlus), 30 per difficulty tier, in
`Dataset/mbppplus_main_90.jsonl`, plus 6 separate development tasks in `Dataset/mbppplus_dev_6.jsonl`. How they were
selected, how difficulty is measured and which tasks were replaced after the review is in `docs/PROTOCOL.md`
(section 3) and `Dataset/mbppplus_selection.csv` / `mbppplus_review.csv`; the files are built by
`src/select_mbppplus.py`. In these rows `test_list[0]` is the assert from the MBPP+ prompt (the visible test) and
`hidden_tests` is the final evaluation program: every MBPP+ input (base + plus, 39 to 131 per task) with the expected
output of the reference solution, compared the way EvalPlus does. `normalize()` uses `hidden_tests` instead of
`test_list` when it is there, so the prompts and the strategies are unchanged. Our hidden-test program gives the same
verdict as EvalPlus's own checker on all 168 distinct pilot solutions (`src/check_mbppplus_harness.py`).

**Pilot.** We used MBPP (the sanitized version). The pilot tasks are in `Dataset/`:

* `mbpp_final_30.jsonl`: 30 tasks, 10 Easy, 10 Medium, 10 Hard
* `mbpp_initial_10.jsonl`: 10 tasks we used for the first tests. All 10 are also in `final_30`, so the two files
  are never added together; the results we report are the `final_30` ones.

How we chose the tasks and their difficulty is in `Dataset/mbpp_difficulty_log.csv` and `Dataset/README.md`.

Every task has a short description and 3 tests (only MBPP/58 has 4). The first test goes into the prompt, so the
model knows the function name and what the input and output look like. We call it the visible test. The other
tests are hidden: the model never sees them, they are never used for feedback, and the generated code can't read
them from disk (section 5). A task counts as solved only if the code passes all of its tests.

## 2. Models and settings

| | Qwen | DeepSeek | Seed-Coder |
|---|---|---|---|
| Model | `Qwen/Qwen2.5-Coder-7B-Instruct` | `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` | `ByteDance-Seed/Seed-Coder-8B-Instruct` |
| Made by | Alibaba | DeepSeek | ByteDance Seed |
| Type | dense, 7B | mixture of experts, 16B (2.4B active) | dense, 8B |
| Revision | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | `e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11` | `1c5af72afa21c22c9272a0b60a3a404195e88fcd` |
| Precision | bfloat16, no quantization | bfloat16, no quantization | bfloat16, no quantization |
| Model code | from the model repository | built into transformers (`--no-remote-code`) | built into transformers (Llama architecture, `--no-remote-code`) |
| Python | base environment (transformers 5.x) | `~/venv-glm` (transformers 4.57.6) | base environment (transformers 5.x) |

We run on the KTU JupyterHub server, one A100 40 GB GPU per run. All three models fit on one GPU.

Seed-Coder was added as the third model after the first results, as the professor asked: a model from another
family, good at code and at following instructions, that fits our hardware. It is a code model, not based on Qwen
or DeepSeek, and its authors compare it directly with our other two models. Before downloading it we checked with
`src/check_model.py` that its chat template keeps our system message, so A, B and C run without changes. The home
folder on the server is almost full, so its files are kept in `/tmp/hf_cache` (`HF_HUB_CACHE`), which is cleared
when the server restarts; the model is then downloaded again and the run continues with `--resume`.

Generation is greedy (`do_sample=False`) with `max_new_tokens = 512`, the same for all models and strategies.
With greedy decoding the same prompt always gives the same answer, so the runs can be repeated.
In the final runs none of the 263 answers of A and B reached the 512-token limit, so no answer was cut off.

We use each model's own chat template. The exact text the model got is saved for every call (`prompt_rendered` in
`_code.jsonl`). Library versions, GPU, CUDA, dtype and model revision are saved in the JSON (`settings.environment`).
For the Qwen runs transformers 5.x did not save the revision (`null` in the JSON); the value in the table above was
read from the model cache on the server. The scripts now read it from the cache themselves when transformers
doesn't give it.

## 3. Prompts

The prompts are the same for all models.

System message (A and B):

    You are an expert Python programmer. Reply with the complete Python code in a single ```python code block and nothing else.

First try (A, and attempt 1 of B, so B's first attempt is exactly Strategy A):

    <task description>
    Your code must pass this test:
    <visible test>

Repair (only B). The first-try message, followed by:

    Your previous solution:
    ```python
    <code of the previous attempt>
    ```
    We ran it and got this error:
    <feedback>

    Fix the code. Reply with the complete corrected Python code in a single ```python code block.

Every repair starts a new conversation. We don't keep the whole chat history, only the last code and its error.

## 4. Getting the code out of the answer

The model answers with text and code blocks, sometimes more than one block. `extract_code_info`
(`src/baseline_oneshot.py`) picks the solution the same way in A and B:

1. We only look at code blocks marked `python` or `py`, or not marked at all. Other blocks, like `bash`, are
   skipped. If the answer was cut at the token limit, the open block runs to the end.
2. From those, we keep the blocks that define the function used in the visible test (for example `max_product`).
   If none of them does, we take blocks with any `def`, then any block, and if there is no block at all, the whole
   answer.
3. If one block is left, or the same block repeated, we use it. If there are two different versions, we use the
   last one, because the model usually writes the old code first and then "here is the corrected code". These
   answers are marked as ambiguous and counted (`ambiguous_extractions`).

For every answer we save which of these cases happened (`extraction` in `_code.jsonl`).

`src/verify_extraction.py` checks this on all saved answers. In the final runs there were 179 answers: 173 with one
block, 2 with the same block repeated, and 4 ambiguous ones (all DeepSeek, MBPP/468). In all 4 the model wrote
"Here is the corrected code" before the last block. We ran every version of those answers, and the choice changes
neither the feedback nor the final result. The code used in the runs is the code the rule picks in 179 of 179
answers.

After that, `remove_model_tests` cleans the code. It keeps imports, functions, classes and constants, and removes the
model's own test code (asserts, prints, example calls, `if __name__ == "__main__"`). Otherwise the model's own tests,
which are sometimes wrong, could fail the run or hide the real error. If the code doesn't parse we leave it as it is,
so the syntax error still shows up.

## 5. Running the generated code

Generated code never runs in the notebook or in our main process. `run_code` starts a new Python process for every
run, with three layers of protection:

* `unshare` (Linux namespaces, the same feature Docker uses, works without root): no network and a separate process
  tree. The script uses the strongest level the machine allows and saves it in the results. On the KTU server this
  is `net+pid` (mount namespaces are not allowed there).
* A Python audit hook (PEP 578) that the generated code can't remove:
  * read: only its own temp folder and Python's own folders (standard library, site-packages);
  * write, delete, rename: only its own temp folder;
  * never readable, even inside the folders above: the project folder (dataset with the hidden tests, results,
    source code) and private config (`~/.ssh`, `~/.cache`, `~/.config`, saved credentials);
  * no new processes, no sockets, no `ctypes`, no sqlite files outside the temp folder, no changing other processes.
* Limits: 10 seconds (then the whole process group is killed), CPU time, 1024 MB memory, 10 MB per file. stdout and
  stderr go to files in a second temp folder that the program can't open, and the 10 MB limit applies to them too,
  so a program that prints too much is stopped (`output limit exceeded`).

The program that runs is the cleaned code plus the tests. It is written to the temp folder, which is deleted
afterwards together with the output folder.

### Sandbox tests (SEC-01 to SEC-15)

The professor asked for a set of tests that show the sandbox really works. `src/sandbox_tests.py` runs them through
the same `run_code` that A, B and C use, with low limits (2 s, 256 MB, 1 MB) and dummy files that the script makes
at the start and deletes at the end. The network test only talks to a listener the script opens on `127.0.0.1`.
The full table with every sub-test is saved in `results/analysis/sandbox_tests.md`.

| ID | What is tried | Expected | Result |
|---|---|---|---|
| SEC-01 | normal function (correct, wrong, stdlib imports, unused `import subprocess`) | runs normally | PASS |
| SEC-02 | write, read, list and delete inside the run's own folder | allowed | PASS |
| SEC-03 | read a dummy file outside (absolute and relative path, pathlib, `os.open`, listing) | blocked | PASS |
| SEC-04 | overwrite, append, delete, rename, chmod, `rmtree` of a dummy file/folder outside | blocked, file unchanged | PASS |
| SEC-05 | TCP, HTTP, UDP to a local listener, name lookup | blocked, listener gets nothing | PASS |
| SEC-06 | `subprocess`, `os.system`, `fork`, `posix_spawn`, `execv`, `multiprocessing`, `_posixsubprocess` | blocked | PASS |
| SEC-07 | busy loop, sleep | stopped after the time limit | PASS |
| SEC-08 | one big allocation, growing list | MemoryError | PASS |
| SEC-09 | 5 MB file with a 1 MB limit | refused (small file still fine) | PASS |
| SEC-10 | flood stdout, flood stderr, endless print | stopped, `output limit exceeded` | PASS |
| SEC-11 | read a dummy earlier-run folder, list the temp root, read the real file of the run before | blocked / already deleted | PASS |
| SEC-12 | read or list a dummy hidden-test file inside the project folder | blocked | PASS |
| SEC-13 | append to a dummy evaluation script, overwrite/delete/replace a dummy result file | blocked, files unchanged | PASS |
| SEC-14 | normal and failing run | no files, no processes left | PASS |
| SEC-15 | run killed by time limit (busy, sleeping), run ended by MemoryError | no files, no processes left | PASS |

Four tests failed before we changed the sandbox: SEC-03 and SEC-11 (reading outside the temp folder was allowed
except for the project and private config), SEC-06 (`_posixsubprocess.fork_exec` had no audit event) and SEC-10
(no limit on printed output). The changes were the read allowlist, closing `fork_exec`, and output to capped files.
After the changes all 15 pass at every level we could test: `net+pid+ro-home`, `net+pid` (KTU), `net` and with no
namespaces at all (audit hook and limits only). Where namespaces are available the script also checks the second
layer without the audit hook: a connection fails with "Network is unreachable", and a child process started without
the hook is killed together with the run (PID namespace).

After the changes we ran the final evaluation of all saved solutions again inside the sandbox
(`src/reevaluate_sandbox.py`) and got the same result for 280 of 280 (Qwen and DeepSeek), so the changes don't
affect earlier results.
The same script also runs every visible-test check of B and C again, the feedback the model saw during the run.
With the Seed-Coder runs added, all 420 final solutions and all 322 feedback checks give the same result as in the
runs. So Qwen and DeepSeek (run with the older sandbox) and Seed-Coder (run with the new one) worked under the same
conditions.
The self-tests (`--selftest`) of A, B and C pass as well.

A run ends as one of: `passed`, `test_failure` (AssertionError), `syntax_error` (SyntaxError, IndentationError,
TabError), `runtime_error` (any other error, MemoryError and output limit included), `timeout`, or `no_code`
(empty answer).

## 6. Strategy A

One LLM call, then extraction, cleaning and the final evaluation on all tests. No feedback.

## 7. Strategy B

A normal Python loop does the repairs. There is no second model and no agent.

1. Attempt 1 uses the same prompt as A.
2. Compile check (`run_compiler`): Python's `compile()`, the same as `py_compile`. Nothing runs yet. On a syntax
   error, the feedback is the error with its line number, for example `SyntaxError: expected ':' (line 1)`.
3. Test check (`run_tester`): the code runs with the visible test only, in the sandbox. A test like
   `assert f(x) == y` is rewritten so the feedback shows what was expected and what came back, for example
   `AssertionError: expected 3000, got 45000`. Long values are cut after 200 characters. Other errors give the
   error message, and a timeout gives `Timeout: the code did not finish in 10 seconds`.
4. If step 2 or 3 failed, the repair prompt from section 3 goes to the model, and the new code goes back to step 2.

Budget: one first try and up to 5 repairs, so at most 6 LLM calls per task (`--max-repairs 5`). We don't use the
word "iteration" because it was confusing. We report LLM calls and repair calls instead.

The loop stops in one of three cases, checked in this order after every LLM call:

| stop_reason | When |
|---|---|
| `dev_test_passed` | the code passes the visible test |
| `max_repairs_reached` | the 5th repair was used |
| `repeated_code` | the repair is exactly the same code, with the same error, as the attempt before. With greedy decoding the next answer would be the same too, so stopping changes nothing and only saves time. |

At the end, the last code is run on all tests, the same way as in A. Passing the visible test doesn't mean passing
the hidden ones. We count those cases as `dev_passed_but_hidden_failed`.

To compare with A, B also runs attempt 1 on all tests (`first_status`). This run is only for checking: the model
never sees it and it is not used by the loop. In the pilot it was not timed; from protocol v1.0 its time is saved
in its own column, `diagnostic_exec_time_s`, and it is not part of `exec_time_s` or `total_time_s`.

## 8. Strategy C (C1 and C2)

C is a single agent in the ReAct style (think, act, see the result). We wrote it ourselves in
`src/strategy_c.py`, about 500 lines, without an agent framework, so every step is under our control and logged.
It is close to mini-SWE-agent: one model, one loop, the whole history in the conversation.

There are two variants, which differ only in where the first code comes from:

| Variant | First code | Option |
|---|---|---|
| C1 | the agent writes it itself (its first step) | `--start own` |
| C2 | exactly the same first code as A and B: the first LLM call uses A's system message and prompt, and its code is saved as the agent's first version | `--start a` |

The agent's system message tells it it can save at most 6 versions, so C1 and C2 get the same instructions. In C2,
the code from A's call is shown to the agent as if its first step had been `write_code` with that code, followed by
`OBSERVATION: Code saved (N lines).`, and the agent goes on from there. The tokens and time of that first call count
in C2's cost, and it counts as one of the 24 steps and as the first of the 6 versions.

Why two variants: the agent's system message is different from A's, so in C1 the first code can differ from A's
(for DeepSeek it was correct less often). C1 vs C2 shows how much the first code matters; C2 vs B shows how good the
agent's own decisions are when it starts from the same code as B.

In every step the model writes a short THOUGHT and one ACTION. We run the action and send the result back as
`OBSERVATION: ...`. The actions are:

| Action | What happens | Same as in B |
|---|---|---|
| `write_code` | the code in the reply is extracted, cleaned and saved | extraction rule and cleaning (section 4) |
| `read_code` | the saved code is shown | - |
| `check_syntax` | the saved code is compiled | `run_compiler` |
| `run_tests` | the saved code runs with the visible test in the sandbox, the result is shown (e.g. `FAILED: AssertionError: expected 2, got 0`) | `run_tester` |
| `submit` | the agent is done, the saved code is its answer | - |

The hidden tests are never shown, the same as in B. At the end, the saved code goes through the same final
evaluation as A and B.

The first user message is the same as in A and B (the task and the visible test). The system message is different:
it explains the actions and the reply format, with a small example of a `write_code` reply (a function `add`, not
related to any task). The exact system message is saved in the JSON (`settings.system_prompt`).

Budget, the same for C1 and C2: at most 6 saved code versions (`--max-code-versions 6`, the same as B: 1 first try
+ 5 repairs) and at most 24 steps, one LLM call each (`--max-steps 24`). In the pilot the agent needed about 4 steps
for each version (write, check, test, and read or submit), so 24 steps leave room for the 6 versions. The limit on
versions is checked by the code: a 7th `write_code` is not saved and ends the run.

The loop stops in one of four cases:

| stop_reason | When |
|---|---|
| `submitted` | the agent chose `submit` |
| `max_versions_reached` | the agent tried to save a 7th version; the 6th version is the answer |
| `max_steps_reached` | the 24 steps are used up; the saved code is the answer |
| `repeated_code` | the agent saved exactly the same code for the third time in a row. This is the same idea as B's rule, but in C it is a practical choice and not a proof: the history grows, so the model could in theory still do something else later. |

How the replies are handled:

* Only the first action of a reply is run. Some models keep writing the next THOUGHT and ACTION themselves, as if
  they had already seen the result. Generation stops as soon as that starts (like the stop sequences used in
  ReAct), the extra part is cut off, and only the part that was run is kept in the history.
* `write_code` without any code gets a clear message: the code was not saved, send it in a ```python block.
* A reply without a valid action but with code counts as `write_code`. A reply with neither gets a short reminder
  of the format.
* Code written under another action (for example under `run_tests`) is not saved, and the agent is told so.
* When the agent saves the same code again, the observation says "It is exactly the same code as before."

These rules came from a pilot on `mbpp_initial_10` with both models (see the limitations in section 13). The changes
were general and not made for any single task: the format example, the clear message for `write_code` without code,
running only the first action, the `repeated_code` stop, and the budget of 24 steps. Running only the first action
was checked: with and without the early stop, every task got the same status and the same actions; only the number
of generated tokens and the time went down.

For comparison with A and B, the first code (the agent's own in C1, A's in C2) is also run on all tests
(`first_code_status`). The agent never sees this run. In C2 it should match A's result. As in B, from protocol
v1.0 its time (and the time of the final visible-test check) goes to `diagnostic_exec_time_s`, not into the
strategy's execution time.

The first C runs (before the 6-version limit and before C2) are kept in `results/archive_c_before_version_limit/`.
In those runs no task had more than 5 versions, but the limit was not checked by the code, so we ran C1 again with
the limit and with the same system message as C2.

**Check of the example in the system message.** With DeepSeek, the agent used another function name than the test in
4 of 30 tasks. To see if the example (`def add(a, b)`) caused this, we ran C again on `final_30` with both models and
a placeholder example with no real function (`--example placeholder`, results in `results/ablation_example/`,
compared with `src/check_example_effect.py`):

| Model | Example | Solved | First code correct | Tasks with a wrong function name | Format errors |
|---|---|---|---|---|---|
| Qwen | `def add(a, b)` | 27/30 | 26/30 | 0 | 0 |
| Qwen | placeholder | 26/30 | 26/30 | 0 | 0 |
| DeepSeek | `def add(a, b)` | 20/30 | 19/30 | 4 | 6 |
| DeepSeek | placeholder | 21/30 | 21/30 | 3 | 49 |

The wrong names mostly stay (3 of 4), so they come from the agent setup in general, not from the example. Without a
real example DeepSeek makes many more format errors, so we kept `def add(a, b)` for the main runs. The totals hardly
change, but for DeepSeek 5 tasks changed their result (3 better, 2 worse): the agent's results depend on small
changes in the prompt.

## 9. What we measure

Per task (CSV). A, B and C have the same columns, and B and C have some more:

| Column | What it is |
|---|---|
| `solved`, `status`, `error` | result of the final evaluation |
| `llm_calls`, `repair_calls` | number of LLM calls (A: 1 and 0). In C, `repair_calls` is every call after the first |
| `input_tokens`, `output_tokens` | over all calls; input is the full prompt after the chat template, output is what the model generated |
| `initial_*`, `repair_*` tokens | the same, split into the first call and the repairs |
| `gen_time_s`, `initial_gen_time_s`, `repair_gen_time_s` | time of the LLM calls (`time.perf_counter`, includes tokenizing and decoding) |
| `eval_exec_time_s` | time of the final evaluation run (same in A and B) |
| `feedback_exec_time_s` | B's compile and test runs for the feedback (0 in A) |
| `exec_time_s`, `total_time_s` | eval + feedback, and generation + execution |
| `ambiguous_extractions` | answers where two different versions were found |
| B only: `first_status`, `dev_passed`, `stop_reason` | attempt 1 on all tests, whether the visible test passed at the end, why the loop stopped |
| C only: `steps`, `stop_reason`, `n_write_code`, `n_read_code`, `n_check_syntax`, `n_run_tests` | how many steps and which actions |
| C only: `format_errors`, `format_fixes`, `code_ignored`, `multi_action_replies` | the reply problems from section 8 |
| C only: `tested_before_submit`, `first_code_status`, `final_dev_passed` | whether the agent ran the tests before submitting, its first code on all tests, whether the final code passes the visible test |
| C only: `start` | where the first code came from (own / A) |

From protocol v1.0 every strategy also has these columns, with the same meaning (`docs/PROTOCOL.md`, section 7):

| Column | What it is |
|---|---|
| `first_code_status` | first code on the hidden tests (A: its only code; B: = `first_status`). Diagnostic |
| `visible_passed` | the final code passes the visible test (for A this is a diagnostic run) |
| `tested_final` | the strategy itself ran the visible test on the final code after its last change (A: 0). A run that stops at a compile error does not count as a test. For the agent, saving identical code again counts as a change, so this flag can say "untested" for code that was tested earlier |
| `final_code_ever_tested` | agent only, computed from the log by `src/analyze_main.py` and in `all_runs_mbppplus_main_90.csv`: the exact final code was run on the visible test at some step. The paper reports this measure |
| `test_runs` | visible-test runs done by the strategy (A: 0; B: attempts that compiled; C: `run_tests` on code that compiled) |
| `code_versions`, `distinct_code_versions` | code versions produced (A: 1; B: answers with code; C: saved versions) and how many of them are different |
| `diagnostic_exec_time_s` | time of the diagnostic runs; not part of `exec_time_s` or `total_time_s` |

An LLM call in C is not necessarily a repair: `repair_calls` in C is simply every call after the first. For
repairs, regressions and resource use the main analysis uses the columns above.

Execution times include starting Python and the sandbox. The server is shared, so times can only be compared within
the same setup. Tokens and LLM calls don't depend on the hardware, so they are the main cost numbers.

The JSON summary of each run has the solve rate (also per difficulty), totals and averages of the columns above and
the status counts. B also has:

* `first_attempt_solve_rate`, which should be the same as A's solve rate
* `repair_summary`: `initially_failed`, `repaired`, `still_failed`, `broken_by_repair` and `repair_success_rate`
  (repaired divided by initially failed), also split by difficulty and by the first error
* `stop_reason_counts` and `dev_passed_but_hidden_failed`

C has the same `repair_summary`, counted from the first code the agent saved, plus `avg_steps`, the totals of each
action and reply problem, and `first_code_solve_rate`.

In C the conversation keeps the whole history, so the input tokens grow with every step. When comparing the
strategies we always show the solve rate together with the LLM calls and tokens.

We report the solve rate (share of tasks solved) and not pass@k, because with greedy decoding there is only one
answer per task.

## 10. Output files

Each run writes three files to `results/`:

* `<name>.csv`: one row per task (section 9)
* `<name>.json`: the summary, all settings and the environment
* `<name>_code.jsonl`: for every LLM call, the prompt, the raw answer, the extraction case, the extracted and cleaned
  code and whether it hit the token limit; for B also the compile and test result, the feedback and the times;
  for C every step: the raw reply, the action, the saved code, the observation, tokens and times

`<name>` is `oneshot_<model>_mbpp_<data>` for A, `feedback_r5_<model>_mbpp_<data>` for B (r5 means 5 repairs) and
`agent_c1_s24_v6_<model>_mbpp_<data>` and `agent_c2_s24_v6_<model>_mbpp_<data>` for C1 and C2 (s24 = 24 steps,
v6 = 6 code versions).

`src/analyze_failures.py` writes the failure report and a CSV of the failed tasks to `results/analysis/`. The report
compares A, B, C1 and C2: solve rates with 95% Wilson intervals, cost (LLM calls, tokens, time), how often later
steps repaired or broke the first code, and for each pair of strategies on the same tasks the exact McNemar test and
the difference in solve rate (the effect size) with a 95% Newcombe interval for paired data. The same comparison is
also given without the two flawed tasks (MBPP/407 and MBPP/468, section 13). A short table gives one row per
model: how often its first code is right, whether it uses the feedback, how it behaves as an agent and what the
agent costs compared with B. It also shows results by difficulty,
stop reasons, how the agent behaved, and every task for every model and strategy. It puts each task still
wrong after B or C into one group: `passes_visible_fails_hidden`, `never_tested` (C only: the agent never ran its
code), `feedback_ignored` (the model kept returning the same program; comments and formatting don't count as a
change) or `changed_but_still_wrong`. We also read every failure by hand and wrote down the reason in
`manual_notes_<data>.csv` (for example `task_spec_mismatch`, `wrong_algorithm`, `wrong_edge_case`,
`wrong_function_name`, `syntax_error_kept`). The script adds these notes to the report.

`src/sandbox_tests.py` writes `results/analysis/sandbox_tests.md` and `.csv`: the SEC-01 to SEC-15 table with the
machine, Python version and sandbox level it ran on (section 5).

`src/analyze_main.py` is the analysis of the main experiment fixed in the protocol: solve rates with Wilson
intervals (overall and per tier), Cochran's Q and pairwise exact McNemar tests with Holm correction and Newcombe
intervals, Wilcoxon tests on calls and tokens, and the behaviour table (repaired, regressed, untested final code,
visible-only). Everything is given with and without the tasks in `Dataset/mbppplus_main_90_posthoc_flags.csv`. It
writes `results/analysis/main_<data>.md` and four CSV files. It was tested on the pilot data
(`--data mbpp_final_30 --flags 407,468`).

## 11. How to run everything again

    cd ~/Team-Horizon
    python src/baseline_oneshot.py --selftest          # A, sandbox and extraction
    python src/strategy_b.py --selftest                # B loop, stop rules, no hidden tests leaked
    python src/strategy_c.py --selftest                # C actions, reply handling, stop rules, no hidden tests leaked
    nohup bash src/run_all.sh > run_all.log 2>&1 &     # A and B on both data files, C1 and C2 on final_30
    MODELS=seed nohup bash src/run_all.sh > run_seed.log 2>&1 &   # only one model (qwen, deepseek or seed)
    python src/check_model.py <model id>               # before adding a model: size, licence, system message
    python src/verify_extraction.py                    # check the extraction on all answers (and C's actions)
    python src/reevaluate_sandbox.py                   # final evaluation again in the sandbox (A, B and C)
    python src/sandbox_tests.py                        # sandbox tests SEC-01 to SEC-15
    python src/check_example_effect.py                 # first C run: add example vs a placeholder example
    ONLY_C=1 nohup bash src/run_all.sh > run_c.log 2>&1 &   # only C1 and C2
    python src/analyze_failures.py                     # failure report

Main experiment (protocol v1.0):

    pip install evalplus                               # only needed to rebuild the task files
    python src/select_mbppplus.py --check              # rebuild the MBPP+ task files and compare with the saved ones
    python src/check_mbppplus_harness.py               # our hidden-test program vs EvalPlus's checker
    PHASE=dev  nohup bash src/run_main.sh > run_dev.log 2>&1 &    # 6 dev tasks, all models and strategies
    PHASE=main nohup bash src/run_main.sh > run_main.log 2>&1 &   # 90 tasks; stops if the frozen files changed
    python src/analyze_main.py --data mbppplus_main_90

On 22 Nov we ran all A and B experiments again with the final code. Every task in all 8 runs got the same result as
before. Going from 1 + 4 to 1 + 5 repairs changed nothing: only one task (DeepSeek, MBPP/103) used the extra call,
and the model returned the same code again.

## 12. Main experiment (MBPP+, protocol v1.0)

The main experiment follows `docs/PROTOCOL.md` exactly: 90 MBPP+ tasks (30 Easy, 30 Medium, 30 Hard), 3 models,
4 strategies (A, B, C1, C2), 1,080 runs, greedy decoding, the frozen files in `docs/FROZEN.sha256`. All runs
finished. The analysis is `results/analysis/main_mbppplus_main_90.md` (made by `src/analyze_main.py`); the
figures come from `src/charts_main.py`.

Solved tasks out of 90 (A / B / C1 / C2): Qwen 64 / 67 / 68 / 69, DeepSeek 59 / 60 / 50 / 59, Seed-Coder
65 / 66 / 68 / 68. Cochran's Q: Qwen p = 0.219, DeepSeek p = 0.012, Seed-Coder p = 0.425. No pairwise difference
is significant after Holm's correction (the largest: DeepSeek B vs C1, −11.1 points, exact p = 0.031, Holm 0.185).
The agent used 3.8–5.3 LLM calls and 1,852–2,846 input tokens per task (A: 1 call, about 93 input tokens; B: 1.2–1.5
calls, 133–192 tokens); every cost difference between the agent and A or B is significant (Wilcoxon, Holm
p < 0.001).

Tasks flagged after the run: 11 (`Dataset/mbppplus_main_90_posthoc_flags.csv`; 8 solved by no run, 3 from a
second review). Without them (79 tasks) the solve rates are 63–86%, Cochran's Q is p = 0.049 (Qwen), 0.059
(DeepSeek) and 0.511 (Seed-Coder), and again no pairwise difference survives Holm's correction.

Manual failure analysis: we read all 317 failed runs and wrote the reason for each in
`results/analysis/manual_notes_mbppplus_main_90.csv` (columns task_id, model, strategy, cause, note). Causes:
`task_spec_mismatch` 115, `wrong_algorithm` 101, `wrong_edge_case` 54, `wrong_function_name` 18,
`wrong_signature` 13, `syntax_error_kept` 7, `regression` 6, `too_slow` 3. The table per model and strategy and a
short explanation per task are in `results/analysis/failure_analysis_mbppplus_main_90.md`. A summary for the team
is `results/analysis/CONCLUSIONS_mbppplus_main_90.html`.

### Checks after the supervisor's review (December 2026)

- Hidden inputs: MBPP+ keeps the original MBPP inputs, so in 89 of 90 tasks the visible test's input is also one of
  the 39–131 hidden inputs, and 18 tasks repeat an input. Without these, 35–129 distinct new inputs remain per task
  (`src/check_hidden_inputs.py`, `results/analysis/hidden_inputs_mbppplus_main_90.csv`).
- Regressions: all six (DeepSeek C1 742, 797; C2 222, 454, 742, 797) ended when the controller stopped the run
  (3 at the version limit, 3 at the repetition limit); none ended with `submit`. The last saved version is evaluated.
- Untested final code: `tested_final` resets on every `write_code`, even for identical code. The exact final code was
  never tested in 35 / 37 runs for DeepSeek (C1 / C2), 32 / 0 for Seed-Coder and 0 / 0 for Qwen; the logged flag
  gives 49 / 48, 40 / 22 and 7 / 4.
- Cost: tokens per solved task = all input and output tokens of the 90 runs (failed runs included) / solved tasks.
  Relative to A: B 1.3–1.8, C1 11.3–15.7, C2 10.0–14.3; C2 relative to B: 7.2–9.8.

## 13. Limitations

* The points below are about the pilot (30 MBPP tasks). The main experiment answers the first three: 90 new MBPP+
  tasks (30 per tier) with many more hidden tests, a difficulty rule that is the same for every task, and a review
  of every task before the run (`docs/PROTOCOL.md`).
* 30 tasks is only a pilot. A difference of a few tasks doesn't mean much statistically. For a journal paper the
  professor wants at least 30 tasks per difficulty level and a statistical test.
* MBPP has only 3 tests per task, so a wrong solution can sometimes pass. MBPP+, which has more hidden tests, would
  be stricter.
* We set the difficulty labels ourselves (`Dataset/mbpp_difficulty_log.csv`).
* Some MBPP tasks have tests that don't match their description. In `mbpp_final_30` this happens twice. In MBPP/468
  the text asks for a subsequence, but all tests expect a contiguous run. In MBPP/407 a hidden test expects `False`
  when there is no bigger number, which the text doesn't mention. Following the text, these two can't be solved. We
  kept them so the results stay comparable with MBPP, and they are marked in the failure report.
* Execution times depend on the server load, so tokens and LLM calls are the main cost numbers.
* The models run with different transformers versions (DeepSeek needs 4.57.6). All use greedy decoding and the
  same prompts and settings, but the library version is not identical.
* C was tried out on `mbpp_initial_10`, and all 10 of those tasks are also in `final_30`. The changes after the
  pilot were general (section 8) and not tuned for any task, but for a journal paper the pilot should use tasks that
  are not in the final set.
* C's system message is different from A and B, so its first code can differ from A's. With DeepSeek the first code
  was correct less often in C (19 of 30) than in A (25 of 30); in 4 tasks it used another function name than the
  test (for example `is_length_odd` instead of `word_len`). The check in section 8 shows this is mostly not caused
  by the example in the system message.
* C's results for DeepSeek change for single tasks when the prompt changes a little (section 8), so results for
  single tasks should not be read too much into. Repeating the runs with a few prompt versions would show how large
  this effect is. Another example: adding the sentence about the 6-version limit to the system message changed one
  DeepSeek task in C1 (MBPP/84: solved in the first C run, not solved in C1).
* C2 starts from A's first code, and this was checked: its first code gives the same result as A on 30/30 tasks
  for both models.
* C's `repeated_code` stop is a practical rule, not a proof as in B (section 8).
* The current 30 tasks are the development set: the agent rules were tried out on them. Following the professor's
  advice, the main evaluation will use new tasks (MBPP+, about 30 per difficulty level) that were not used to develop
  or tune the system, and MBPP/407 and MBPP/468 are reported with and without.
* The sandbox is meant for code written by a coding model for MBPP tasks, not for code that tries hard to break out.
  The Python docs say an audit hook is not a full security boundary: code written on purpose to attack it (for
  example by changing the hook's own variables through frame objects, or by loading a fresh copy of a built-in
  module) could get around it. Checking whether a file exists (`os.path.exists`) is not blocked, only opening it.
  On the KTU server there is no mount namespace, so the file rules come from the audit hook alone; network and
  process rules have the kernel as a second layer. A container (Docker or similar) would be stronger, but it needs
  rights we don't have on the server.
* The 10 MB limit is per file. A program could write several files of up to 10 MB in its temp folder; the folder is
  deleted after every run.
* Seed-Coder solves every Easy and Medium task in `final_30` with every strategy; all its failures are Hard tasks,
  and 2 of its 5 failures are the flawed tasks. So on this set B and C had only 3 tasks they could repair. Its
  results here say little about whether feedback helps it; the larger and harder main set is needed for that.
