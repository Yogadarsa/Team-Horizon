"""Integration check of the MBPP+ hidden-test program (offline, no LLM needed).

Takes every distinct code the three models wrote in the pilot (A, B attempts, C versions; final_30),
builds the MBPP+ hidden-test program for those pilot tasks with the same template as
select_mbppplus.py, and grades each code twice:
  1. our way: the program runs in our sandbox (baseline_oneshot.run_code), as in the experiment;
  2. EvalPlus's own checker (evalplus.eval.untrusted_check) on the same inputs and expected outputs.
The two verdicts must agree. It also reports how many pilot codes pass the 3 original MBPP tests but
fail MBPP+ (the stricter hidden tests).

    python src/check_mbppplus_harness.py       # writes results/analysis/mbppplus_harness_check.{md,csv}
"""
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_oneshot as base  # noqa: E402
import select_mbppplus as sel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "analysis"


def pilot_codes():
    """(task_id, code) pairs from all saved pilot logs, distinct per task."""
    seen = {}
    for f in glob.glob(str(ROOT / "results" / "*_mbpp_final_30_code.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            tid = int(r["task_id"].split("/")[1])
            codes = [r.get("code"), r.get("final_code")]
            codes += [a.get("code") for a in r.get("attempts", [])]
            codes += [s.get("code") for s in r.get("steps", [])]
            for c in codes:
                if c and c.strip():
                    seen.setdefault((tid, c.strip()), None)
    return sorted(seen)


def main():
    from evalplus.eval import untrusted_check
    plus, _ = sel.load_mbpp_plus()
    pilot = {json.loads(l)["task_id"]: json.loads(l) for l in open(ROOT / "Dataset" / "mbpp_final_30.jsonl")}
    built = {}
    for tid, row in pilot.items():
        t = plus.get(f"Mbpp/{tid}")
        if not t:
            continue
        inputs = list(t["base_input"]) + list(t["plus_input"])
        gt, err = sel.ground_truth(t, inputs)
        if gt is None or not gt["roundtrip"] or not sel.roundtrips(inputs):
            print(f"skip Mbpp/{tid}: {err or 'not exact Python literals'}")
            continue
        text, visible = sel.split_prompt(t["prompt"])
        hidden = sel.HIDDEN_TEMPLATE.format(version=sel.VERSION, n=len(inputs), atol=float(t["atol"] or 0),
                                            inputs=repr(inputs), expected=gt["expected"], entry=t["entry_point"])
        task = base.normalize({"task_id": tid, "prompt": text, "test_imports": row.get("test_imports", []),
                               "test_list": [visible], "hidden_tests": hidden}, "mbpp")
        orig = base.normalize(row, "mbpp")  # the 3 original MBPP tests, as in the pilot
        built[tid] = (t, inputs, eval(gt["expected"]), task, orig, gt["seconds"])

    rows = []
    for tid, code in pilot_codes():
        if tid not in built:
            continue
        t, inputs, expected, task, orig, secs = built[tid]
        ours = base.run_code(base.add_tests_to_code(task, code), sel.TIMEOUT)[0]
        ref_time = [max(secs / len(inputs), 1e-3)] * len(inputs)
        prog = "\n".join(task["tests"].split("\n")[:1]) + "\n" + code  # test imports + code, as EvalPlus runs it
        ep, _ = untrusted_check("mbpp", prog, inputs, t["entry_point"], expected, float(t["atol"] or 0), ref_time,
                                fast_check=True, min_time_limit=sel.TIMEOUT, gt_time_limit_factor=4.0)
        mbpp = base.run_code(base.add_tests_to_code(orig, code), sel.TIMEOUT)[0]
        rows.append({"task_id": tid, "ours": ours, "evalplus": ep,
                     "agree": int((ours == "passed") == (ep == "pass")), "original_mbpp": mbpp})
        print(f"Mbpp/{tid:<4} ours={ours:<14} evalplus={ep:<8} mbpp3={mbpp}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "mbppplus_harness_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    agree = sum(r["agree"] for r in rows)
    p_ours = sum(r["ours"] == "passed" for r in rows)
    p_mbpp = sum(r["original_mbpp"] == "passed" for r in rows)
    stricter = sum(r["original_mbpp"] == "passed" and r["ours"] != "passed" for r in rows)
    looser = sum(r["original_mbpp"] != "passed" and r["ours"] == "passed" for r in rows)
    md = [
        "# MBPP+ integration check",
        "",
        f"Distinct pilot codes graded: {n} (all models and strategies, {len(built)} pilot tasks that are in MBPP+).",
        "",
        f"- Our sandboxed hidden-test program and EvalPlus's own checker agree on **{agree}/{n}** codes.",
        f"- Pass the 3 original MBPP tests: {p_mbpp}/{n}. Pass MBPP+ (base + plus inputs): {p_ours}/{n}.",
        f"- Pass MBPP but fail MBPP+: {stricter}. Fail MBPP but pass MBPP+: {looser}.",
    ]
    if agree < n:
        md += ["", "Disagreements:", ""] + [f"- Mbpp/{r['task_id']}: ours {r['ours']}, EvalPlus {r['evalplus']}"
                                             for r in rows if not r["agree"]]
    (OUT / "mbppplus_harness_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
