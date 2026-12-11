#!/usr/bin/env python3
"""
Failure report for A, B, C1 and C2 (no model needed).

Reads the runs of one data file (A = oneshot_*, B = feedback_r*, C1 = agent_c1_*, C2 = agent_c2_*; the C runs
are optional, and older C runs without the version limit, agent_s*, are shown as "C") and writes to
results/analysis/:
    failure_report_<data>.md   comparison tables + every failed task with its history
    failures_<data>.csv        one row per failed task (B and C)

Our notes on why each task failed go in results/analysis/manual_notes_<data>.csv
(task_id, model, strategy, cause, note). They are added to the report and the CSV.

Categories for tasks still wrong at the end:
    passes_visible_fails_hidden  passes test 1 but fails the hidden tests
    never_tested                 C only: the agent never ran its code (no run_tests / check_syntax)

Statistics: solve rate with a 95% Wilson interval; for every pair of strategies the exact McNemar test and
the difference in solve rate (effect size) with a 95% Newcombe interval for paired data. The tables are also
given without the two tasks whose tests don't match their description (FLAWED).
    feedback_ignored             the model kept returning the same program after the feedback
    changed_but_still_wrong      the code changed but never passed test 1

    python src/analyze_failures.py                        # mbpp_final_30
    python src/analyze_failures.py --data mbpp_initial_10
"""
import argparse
import ast
import csv
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_oneshot as base  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="mbpp_final_30")
ap.add_argument("--results", default="results")
a = ap.parse_args()
R, D = Path(a.results), a.data
OUT = R / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = {"Easy": 0, "Medium": 1, "Hard": 2}
FLAWED = {"MBPP/407", "MBPP/468"}  # tests don't match the task text (see manual_notes)
Z = 1.959964  # 95%

TESTS = {}
for f in glob.glob("Dataset/mbpp_*.jsonl"):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            TESTS[f"MBPP/{row['task_id']}"] = row["test_list"][0]


def read(stem):
    rows = {r["task_id"]: r for r in csv.DictReader(open(f"{stem}.csv", encoding="utf-8"))}
    logs = {}
    for line in open(f"{stem}_code.jsonl", encoding="utf-8"):
        g = json.loads(line)
        logs[g["task_id"]] = g
    return rows, logs


def short_model(label):
    for key, name in (("Qwen", "Qwen"), ("DeepSeek", "DeepSeek"), ("Seed-Coder", "Seed-Coder")):
        if key in label:
            return name
    return label.split("/")[-1]


def pct(x, n):
    return f"{x}/{n} ({100 * x / n:.0f}%)" if n else "-"


def same_program(code):
    """Code without comments and formatting (AST), so a version that only adds comments is not a new program."""
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code.strip()


def feedback_kind(fb):
    if not fb:
        return "passed"
    m = re.match(r"(?:FAILED: )?(\w+Error|Timeout)", fb)
    return m.group(1) if m else fb.split(":")[0][:30]


def ambiguous(strategy, logs):
    """Answers with several different candidate code blocks (A/B re-checked with the rule, C from its log)."""
    n = 0
    for t, g in logs.items():
        if strategy.startswith("C"):
            n += sum(bool(s.get("extraction") and s["extraction"].get("ambiguous")) for s in g["steps"])
            continue
        fn = base.called_function(TESTS[t]) if t in TESTS else None
        for x in g.get("attempts", [g]):
            n += base.extract_code_info(x["raw_output"], fn)[1]["ambiguous"]
    return n


def first_ok(strategy, r):
    """Was the first code correct on all tests? (A: its only answer)"""
    if strategy == "A":
        return r["status"] == "passed"
    return r["first_status" if strategy == "B" else "first_code_status"] == "passed"


def wilson(k, n):
    """95% Wilson interval for k successes out of n."""
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * ((p * (1 - p) / n + Z * Z / (4 * n * n)) ** 0.5) / (1 + Z * Z / n)
    return max(0.0, c - h), min(1.0, c + h)


def paired_diff(x, y):
    """Difference in solve rate (second - first) on the same tasks, with the 95% Newcombe interval for paired
    proportions (Newcombe 1998, method 10)."""
    ts = list(x)
    n = len(ts)
    a = sum(1 for t in ts if x[t] and y[t])
    b = sum(1 for t in ts if x[t] and not y[t])
    c = sum(1 for t in ts if not x[t] and y[t])
    d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    num = a * d - b * c
    den = ((a + b) * (c + d) * (a + c) * (b + d)) ** 0.5
    phi = 0.0 if not den else (max(num - n / 2, 0) if num > 0 else num) / den
    diff = p2 - p1
    lo = diff - ((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2) ** 0.5
    hi = diff + ((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2) ** 0.5
    return diff, max(-1.0, lo), min(1.0, hi)


def mcnemar(x, y):
    """Exact McNemar test on paired results (same tasks). Returns (only x solved, only y solved, p)."""
    b = sum(1 for t in x if x[t] and not y[t])
    c = sum(1 for t in x if not x[t] and y[t])
    n = b + c
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, round(p, 3)


# ---- find runs per model: A, B (feedback_r* preferred), C1/C2 (agent_c1_*, agent_c2_*), older C (agent_s*)
runs = {}
for f in sorted(glob.glob(str(R / f"oneshot_*_mbpp_{D}.csv"))):
    label = Path(f).stem[len("oneshot_"):-len(f"_mbpp_{D}")]
    bs = sorted(glob.glob(str(R / f"feedback_r*_{label}_mbpp_{D}.csv"))) or \
        sorted(glob.glob(str(R / f"feedback_it*_{label}_mbpp_{D}.csv")))
    if not bs:
        continue
    st = {"A": f[:-4], "B": bs[-1][:-4]}
    for key, pat in (("C1", "agent_c1_*"), ("C2", "agent_c2_*")):
        cs = sorted(glob.glob(str(R / f"{pat}_{label}_mbpp_{D}.csv")))
        if cs:
            st[key] = cs[-1][:-4]
    if "C1" not in st:
        cs = sorted(glob.glob(str(R / f"agent_s*_{label}_mbpp_{D}.csv")))
        if cs:
            st["C"] = cs[-1][:-4]
    runs[short_model(label)] = st
MODEL_ORDER = ["Qwen", "DeepSeek", "Seed-Coder"]  # order in which the models were added to the study
runs = dict(sorted(runs.items(), key=lambda kv: (MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99, kv[0])))
if not runs:
    raise SystemExit(f"No A/B runs found for {D} in {R}")

data = {m: {s: read(stem) for s, stem in st.items()} for m, st in runs.items()}
strategies = [s for s in ("A", "B", "C", "C1", "C2") if all(s in d for d in data.values())]
agents = [s for s in strategies if s.startswith("C")]
title = " and ".join([", ".join(strategies[:-1]), strategies[-1]]) if len(strategies) > 1 else strategies[0]
md = [f"# Failure analysis: Strategy {title} on {D}", "",
      "Generated by `src/analyze_failures.py` from the saved runs (no LLM). Files used:", ""]
for m, st in runs.items():
    for s in strategies:
        md += [f"* {m} {s}: `{Path(st[s]).name}`"]
tids = sorted(next(iter(data.values()))["A"][0],
              key=lambda t: (ORDER.get(next(iter(data.values()))["A"][0][t]["difficulty"], 9), int(t.split("/")[-1])))
solved = {(m, s): {t: data[m][s][0][t]["solved"] == "1" for t in tids} for m in data for s in strategies}

# ---- 1. overview
md += ["", "## 1. Overview", "",
       "| Model | Strategy | Solved | 95% CI | First code wrong | Repaired | Still wrong | Broken by later steps | "
       "Avg LLM calls | Avg input tokens | Avg output tokens | Avg gen. time (s) | Ambiguous extractions |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for m in data:
    for s in strategies:
        rows, logs = data[m][s]
        n = len(rows)
        k = sum(int(r["solved"]) for r in rows.values())
        lo, hi = wilson(k, n)
        bad = [r for r in rows.values() if not first_ok(s, r)]
        rep = sum(int(r["solved"]) for r in bad)
        broken = sum(1 for r in rows.values() if first_ok(s, r) and r["solved"] != "1")
        avg = lambda key: sum(float(r[key]) for r in rows.values()) / n
        md += [f"| {m} | {s} | {pct(k, n)} | {100 * lo:.0f}-{100 * hi:.0f}% | {len(bad)} | "
               f"{'-' if s == 'A' else rep} | {len(bad) - rep} | {'-' if s == 'A' else broken} | "
               f"{avg('llm_calls'):.2f} | {avg('input_tokens'):.0f} | {avg('output_tokens'):.0f} | "
               f"{avg('gen_time_s'):.1f} | {ambiguous(s, logs)} |"]
md += ["", "First code wrong = the first code (A: the answer; B: attempt 1; C: the first code the agent saved; "
       "C2: A's code) fails on all tests. Repaired = first code wrong, final code right. Broken by later steps = "
       "first code right, final code wrong. Times depend on the server load; tokens and LLM calls are the main "
       "cost numbers. B's attempt 1 and C2's first code use the same prompt as A, so they should match A:"]
for m in data:
    ra = data[m]["A"][0]
    for s, key in (("B", "first_status"), ("C2", "first_code_status")):
        if s not in data[m]:
            continue
        rs = data[m][s][0]
        diff = [t for t in ra if (ra[t]["status"] == "passed") != (rs[t][key] == "passed")]
        md += [f"* {m}: A = {s} first code on {len(ra) - len(diff)}/{len(ra)} tasks"
               + (f" (different: {', '.join(diff)})" if diff else "")]
if "C" in strategies or "C1" in strategies:
    md += ["", "C/C1 uses its own system prompt (the agent rules), so its first code can differ from A's."]

# ---- 1b. one row per model: the behaviour behind the numbers
if all(x in strategies for x in ("A", "B", "C1", "C2")):
    md += ["", "## 1b. How each model behaves", "",
           "| Model | First code right (A) | B: repaired / first code wrong | B: same code sent back | "
           "C1 first code right (agent prompt) | C1 format errors | Agent repaired / broke (C1; C2) | "
           "Never ran run_tests, of them wrong (C1; C2) | C2 cost vs B (LLM calls; input tokens) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for m in data:
        A, B, C1, C2 = (list(data[m][x][0].values()) for x in ("A", "B", "C1", "C2"))
        n = len(A)
        right = lambda s_, rows: sum(first_ok(s_, r) for r in rows)
        rep = lambda s_, rows: sum(1 for r in rows if not first_ok(s_, r) and r["solved"] == "1")
        brk = lambda s_, rows: sum(1 for r in rows if first_ok(s_, r) and r["solved"] != "1")
        def untested(rows):
            no = [r for r in rows if int(r.get("n_run_tests") or 0) == 0]
            return f"{len(no)} ({sum(r['solved'] != '1' for r in no)})"
        tot = lambda rows, k: sum(float(r[k]) for r in rows)
        md += [f"| {m} | {right('A', A)}/{n} | {rep('B', B)} / {n - right('B', B)} | "
               f"{sum(r['stop_reason'] == 'repeated_code' for r in B)} | {right('C1', C1)}/{n} | "
               f"{int(tot(C1, 'format_errors'))} | {rep('C1', C1)}/{brk('C1', C1)}; {rep('C2', C2)}/{brk('C2', C2)} | "
               f"{untested(C1)}; {untested(C2)} | {tot(C2, 'llm_calls') / tot(B, 'llm_calls'):.1f}x; "
               f"{tot(C2, 'input_tokens') / tot(B, 'input_tokens'):.0f}x |"]
    md += ["", "B: same code sent back = B stopped because the model answered the feedback with the same program "
           "(repeated_code). C1 first code right shows how well the model writes code under the agent's system "
           "prompt, compared with A. Never ran run_tests = tasks where the agent never "
           "ran the visible test (in brackets: how many of them ended wrong)."]

# ---- 2. paired comparison
def paired_table(task_ids, header):
    out = ["", header, "",
           "| Model | Comparison | Solved only by the first | Solved only by the second | Difference (second - first) "
           "| 95% CI | McNemar p |", "|---|---|---|---|---|---|---|"]
    for m in data:
        for i, s1 in enumerate(strategies):
            for s2 in strategies[i + 1:]:
                x = {t: solved[(m, s1)][t] for t in task_ids}
                y = {t: solved[(m, s2)][t] for t in task_ids}
                b, c, p = mcnemar(x, y)
                d, lo, hi = paired_diff(x, y)
                out += [f"| {m} | {s1} vs {s2} | {b} | {c} | {100 * d:+.1f} pp | {100 * lo:+.1f} to {100 * hi:+.1f} pp "
                        f"| {p} |"]
    return out


md += paired_table(tids, "## 2. Strategies compared on the same tasks")
md += ["", "Only the tasks where the two strategies disagree count for McNemar. The difference in solve rate "
       "(percentage points) is the effect size; its 95% interval uses Newcombe's method for paired data. "
       "p < 0.05, or an interval that does not include 0, would mean the difference is unlikely to be chance."]

# ---- 2b. without the flawed tasks
kept = [t for t in tids if t not in FLAWED]
md += ["", f"## 2b. Without the two flawed tasks ({', '.join(sorted(FLAWED))})", "",
       "Their tests don't match the task description, so no model can solve them by following the text "
       "(see the manual analysis). Same tables on the other tasks:", "",
       "| Model | Strategy | Solved | 95% CI |", "|---|---|---|---|"]
for m in data:
    for s in strategies:
        k = sum(solved[(m, s)][t] for t in kept)
        lo, hi = wilson(k, len(kept))
        md += [f"| {m} | {s} | {pct(k, len(kept))} | {100 * lo:.0f}-{100 * hi:.0f}% |"]
md += paired_table(kept, "Paired comparison without the flawed tasks:")

# ---- 3. by difficulty
levels = sorted({data[m]["A"][0][t]["difficulty"] for m in data for t in tids}, key=lambda x: ORDER.get(x, 9))
md += ["", "## 3. Solved by difficulty", "", "| Model | Strategy | " + " | ".join(levels) + " |",
       "|---|---|" + "---|" * len(levels)]
for m in data:
    for s in strategies:
        rows = data[m][s][0]
        cells = []
        for lv in levels:
            sub = [r for r in rows.values() if r["difficulty"] == lv]
            cells.append(pct(sum(int(r["solved"]) for r in sub), len(sub)))
        md += [f"| {m} | {s} | " + " | ".join(cells) + " |"]

# ---- 4. B repairs by first error
md += ["", "## 4. B: what happened to each kind of first error", "",
       "| Model | first error (on all tests) | tasks | repaired | still wrong |", "|---|---|---|---|---|"]
for m in data:
    by = defaultdict(list)
    for r in data[m]["B"][0].values():
        if r["first_status"] != "passed":
            by[r["first_status"]].append(r)
    for k, v in sorted(by.items()):
        rep = sum(int(r["solved"]) for r in v)
        md += [f"| {m} | {k} | {len(v)} | {rep} | {len(v) - rep} |"]

# ---- 5. stop reasons
md += ["", "## 5. Why the loop stopped", "", "| Model | Strategy | stop reason | tasks | solved in the end |",
       "|---|---|---|---|---|"]
for m in data:
    for s in [x for x in strategies if x != "A"]:
        by = defaultdict(list)
        for r in data[m][s][0].values():
            by[r["stop_reason"]].append(r)
        for k, v in sorted(by.items()):
            md += [f"| {m} | {s} | {k} | {len(v)} | {sum(int(r['solved']) for r in v)} |"]

# ---- 6. C behaviour
if agents:
    md += ["", "## 6. C: how the agent behaved", "",
           "| Model | Strategy | Avg steps | Code versions | write_code | check_syntax | run_tests | read_code | "
           "Submitted after a test | Never ran run_tests | Different action sequences | Format errors | "
           "Replies cut after the 1st action | Code under another action |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in data:
        for s in agents:
            rows = list(data[m][s][0].values())
            tot = lambda k: sum(int(r.get(k) or 0) for r in rows)
            subm = sum(r["stop_reason"] == "submitted" for r in rows)
            vers = tot("code_versions") if "code_versions" in rows[0] else tot("n_write_code")
            never = sum(int(r.get("n_run_tests") or 0) == 0 for r in rows)
            # the order of actions the agent chose in each task (A's injected first code not counted)
            seqs = {" ".join(st["action"] or "invalid" for st in g["steps"] if st["action"] != "start_code_from_A")
                    for g in data[m][s][1].values()}
            md += [f"| {m} | {s} | {tot('steps') / len(rows):.1f} | {vers} | {tot('n_write_code')} | "
                   f"{tot('n_check_syntax')} | {tot('n_run_tests')} | {tot('n_read_code')} | "
                   f"{tot('tested_before_submit')} of {subm} | {never} | {len(seqs)} of {len(rows)} | "
                   f"{tot('format_errors')} | {tot('multi_action_replies')} | {tot('code_ignored')} |"]
    md += ["", "In C2 the first code version comes from A's prompt, so write_code counts only the agent's own "
           "versions. Different action sequences: how many different orders of actions the agent chose over the "
           "tasks. A fixed loop like B would always give the same order; a low number means the model chose to "
           "behave almost like a fixed loop."]

# ---- 7. task matrix
md += ["", "## 7. Every task (S = solved, x = not solved)", "",
       "| Task | Difficulty | " + " | ".join(f"{m} {s}" for m in data for s in strategies) + " |",
       "|---|---|" + "---|" * (len(data) * len(strategies))]
for t in tids:
    cells = ["S" if solved[(m, s)][t] else "x" for m in data for s in strategies]
    md += [f"| {t} | {data[next(iter(data))]['A'][0][t]['difficulty']} | " + " | ".join(cells) + " |"]
all_fail = [t for t in tids if not any(solved[(m, s)][t] for m in data for s in strategies)]
md += ["", f"Not solved by any model or strategy: {', '.join(all_fail) if all_fail else 'none'}"]

# ---- 8/9. failed tasks with history
fail_rows, cat_count = [], Counter()


def add_fail(m, s, t, cat, r, calls, codes, hist, extra):
    cat_count[(m, s, cat)] += 1
    fail_rows.append({"model": m, "strategy": s, "task_id": t, "difficulty": r["difficulty"], "category": cat,
                      "A_status": data[m]["A"][0][t]["status"], "final_status": r["status"], "llm_calls": calls,
                      "distinct_programs": codes, "stop_reason": r["stop_reason"], "history": hist,
                      "final_error": (r["error"] or "")[:200], "manual_cause": "", "manual_note": "", **extra})


md += ["", "## 8. Tasks still wrong after B, with the error history", ""]
for m in data:
    md += [f"### {m}", ""]
    ra, (rb, lb) = data[m]["A"][0], data[m]["B"]
    for t in tids:
        r = rb[t]
        if r["solved"] == "1":
            continue
        atts = lb[t]["attempts"]
        codes = len({same_program(x["code"]) for x in atts})
        cat = ("passes_visible_fails_hidden" if int(r["dev_passed"]) else
               "feedback_ignored" if codes == 1 else "changed_but_still_wrong")
        hist = " -> ".join(feedback_kind(x["feedback"]) for x in atts)
        md += [f"**{t}** ({r['difficulty']}): {cat}. A: {ra[t]['status']}. B: {r['first_status']} -> {r['status']}, "
               f"{r['llm_calls']} LLM calls, {codes} different program(s), stop: {r['stop_reason']}", "",
               f"* visible-test feedback per attempt: {hist}",
               f"* last feedback: `{(atts[-1]['feedback'] or 'visible test passed').strip()[:160]}`",
               f"* final error on all tests: `{(r['error'] or '').strip()[:160]}`", ""]
        add_fail(m, "B", t, cat, r, r["llm_calls"], codes, hist, {})

for sc_ in agents:
    md += [f"## 9{'' if sc_ == agents[0] else chr(ord('a') + agents.index(sc_))}. Tasks still wrong after {sc_}, "
           "with the agent's steps", ""]
    for m in data:
        md += [f"### {m}", ""]
        rc, lc = data[m][sc_]
        for t in tids:
            r = rc[t]
            if r["solved"] == "1":
                continue
            steps = lc[t]["steps"]
            codes = len({same_program(s_["code"]) for s_ in steps
                         if s_["action"] in ("write_code", "start_code_from_A") and s_["code"]})
            tested = int(r["n_run_tests"]) + int(r["n_check_syntax"]) > 0
            cat = ("passes_visible_fails_hidden" if int(r["final_dev_passed"]) else
                   "never_tested" if not tested else
                   "feedback_ignored" if codes <= 1 else "changed_but_still_wrong")
            acts = " ".join(s_["action"] or "?" for s_ in steps)
            seen = [s_["observation"].split("\n")[0] for s_ in steps if s_["action"] in ("run_tests", "check_syntax")]
            hist = " -> ".join(feedback_kind(o if o.startswith("FAILED") or "Error" in o else "") for o in seen) or "-"
            md += [f"**{t}** ({r['difficulty']}): {cat}. A: {data[m]['A'][0][t]['status']}. {sc_}: first code "
                   f"{r['first_code_status']} -> {r['status']}, {r['steps']} steps, {codes} different program(s), "
                   f"stop: {r['stop_reason']}", "",
                   f"* actions: {acts}",
                   f"* test / syntax results the agent saw: {hist}",
                   f"* final error on all tests: `{(r['error'] or '').strip()[:160]}`", ""]
            add_fail(m, sc_, t, cat, r, r["llm_calls"], codes, hist, {})

# ---- manual notes
notes_file = OUT / f"manual_notes_{D}.csv"
notes = {}
if notes_file.exists():
    for n in csv.DictReader(open(notes_file, encoding="utf-8")):
        notes[(n["model"], n.get("strategy") or "B", n["task_id"])] = n
for fr in fail_rows:
    n = notes.get((fr["model"], fr["strategy"], fr["task_id"]))
    if n:
        fr["manual_cause"], fr["manual_note"] = n["cause"], n["note"]

md += ["## 10. Failure categories", "", "| Model | Strategy | category | tasks |", "|---|---|---|---|"]
for (m, s, c), v in sorted(cat_count.items()):
    md += [f"| {m} | {s} | {c} | {v} |"]
md += ["", "passes_visible_fails_hidden = the code fits the example but not the task (feedback on test 1 cannot see "
       "this); never_tested = the agent never ran its code; feedback_ignored = the same program (comments and "
       "formatting ignored) after the feedback; changed_but_still_wrong = the code changed but never passed test 1.",
       "", f"Why each task failed (read by hand) goes into `manual_notes_{D}.csv` (task_id, model, strategy, cause, "
       "note); it is merged into section 11 and into the failures CSV."]

if notes:
    md += ["", "## 11. Manual analysis: why each task failed", "",
           f"From `{notes_file.name}` (hand-written after reading the task, the tests and the model's code).", "",
           "| Task | Model | Strategy | Cause | Note |", "|---|---|---|---|---|"]
    for fr in fail_rows:
        md += [f"| {fr['task_id']} | {fr['model']} | {fr['strategy']} | {fr['manual_cause'] or '-'} | "
               f"{fr['manual_note'] or 'not analysed yet'} |"]
    causes = Counter((fr["model"], fr["strategy"], fr["manual_cause"]) for fr in fail_rows if fr["manual_cause"])
    md += ["", "| Model | Strategy | cause | tasks |", "|---|---|---|---|"]
    for (m, s, c), v in sorted(causes.items()):
        md += [f"| {m} | {s} | {c} | {v} |"]
    md += ["", "task_spec_mismatch = the hidden tests require something the task text does not say; "
           "wrong_algorithm = the method does not solve the task; wrong_edge_case = right method, wrong base or "
           "special case; wrong_function_name = the code does not define the function the test calls; "
           "syntax_error_kept = the code has a syntax error the model did not fix; incomplete_code = the code is "
           "missing a part (e.g. no return); broken_without_testing = the first code was correct, the agent changed it "
           "without running the tests and made it wrong."]

(OUT / f"failure_report_{D}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
with open(OUT / f"failures_{D}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fail_rows[0]) if fail_rows else ["model"])
    w.writeheader()
    w.writerows(fail_rows)
print(f"wrote {OUT / f'failure_report_{D}.md'} and {OUT / f'failures_{D}.csv'} ({len(fail_rows)} failed tasks)")
