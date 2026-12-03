#!/usr/bin/env python3
"""
Runs the final evaluation of all saved solutions again inside the sandbox and compares
with the CSV results. Then runs every visible-test check of B and C again (the feedback the model saw
during the run) and compares the feedback text. If everything matches, the old runs are still valid
with the current sandbox.

    python src/reevaluate_sandbox.py
"""
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_oneshot as base  # noqa: E402
import strategy_b as sb  # noqa: E402

print("Sandbox:", base.sandbox_info(), "\n")

tasks = {}
for f in glob.glob("Dataset/mbpp_*.jsonl"):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            t = base.normalize(json.loads(line), "mbpp")
            tasks[t["task_id"]] = t

total = same = 0
for code_file in sorted(glob.glob("results/oneshot_*_code.jsonl") + glob.glob("results/feedback_*_code.jsonl") + glob.glob("results/agent_*_code.jsonl")):
    csv_file = code_file.replace("_code.jsonl", ".csv")
    stored = {r["task_id"]: r["status"] for r in csv.DictReader(open(csv_file, encoding="utf-8"))}
    diffs = []
    for line in open(code_file, encoding="utf-8"):
        g = json.loads(line)
        # B: last attempt, C: the code the agent had saved at the end, A: the answer
        code = g["attempts"][-1]["code"] if "attempts" in g else g["final_code"] if "steps" in g else g["code"]
        status = base.run_code(base.add_tests_to_code(tasks[g["task_id"]], code), 10)[0] if code.strip() else "no_code"
        total += 1
        if status == stored[g["task_id"]]:
            same += 1
        else:
            diffs.append(f"{g['task_id']}: stored={stored[g['task_id']]} sandbox={status}")
    name = Path(csv_file).name
    print(f"{name[:75]:<77} {'all the same' if not diffs else 'DIFFERENT: ' + '; '.join(diffs)}")

print(f"\n{same}/{total} solutions give the same result inside the sandbox.")
print("Sandbox:", base.sandbox_info())

# Part 2: the feedback the model saw during B and C (visible test only)
dev_tasks = {t["task_id"]: t for f in glob.glob("Dataset/mbpp_*.jsonl") for t in sb.load_tasks("mbpp", f)}
checks = changed = 0
print()
for code_file in sorted(glob.glob("results/feedback_*_code.jsonl") + glob.glob("results/agent_c[12]_*_code.jsonl")):
    diffs = []
    for line in open(code_file, encoding="utf-8"):
        g = json.loads(line)
        task = dev_tasks[g["task_id"]]
        if "attempts" in g:  # B: every attempt that got to the test
            for a in g["attempts"]:
                if not a["code"].strip() or a["check_stage"] in ("no_code", "compile_error"):
                    continue
                ok, fb, _, stage = sb.run_tester(task, a["code"], 10)
                checks += 1
                if stage != a["check_stage"] or fb != a["feedback"]:
                    diffs.append(f"{g['task_id']} attempt {a['attempt']}")
        else:  # C: every run_tests action, on the code saved at that moment
            code = ""
            for st in g["steps"]:
                obs = st.get("observation") or ""
                if st["action"] in ("write_code", "start_code_from_A") and st.get("code") and obs.startswith("Code saved"):
                    code = base.remove_model_tests(st["code"])
                if st["action"] == "run_tests" and code:
                    ok, fb, _, _ = sb.run_tester(task, code, 10)
                    checks += 1
                    if not obs.startswith("PASSED: the example test passed." if ok else "FAILED: " + fb):
                        diffs.append(f"{g['task_id']} step {st['step']}")
    changed += len(diffs)
    name = Path(code_file).name.replace("_code.jsonl", "")
    print(f"{name[:75]:<77} {'same feedback' if not diffs else 'DIFFERENT: ' + '; '.join(diffs)}")

print(f"\n{checks - changed}/{checks} visible-test checks of B and C give the same feedback inside the sandbox.")
