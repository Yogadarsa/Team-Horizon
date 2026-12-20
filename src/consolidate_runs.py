"""Join the 12 main-run result files into one table, and list the environment of each run.

Output: results/analysis/all_runs_mbppplus_main_90.csv and results/analysis/environment_mbppplus_main_90.md
Usage: python src/consolidate_runs.py
"""
import csv, glob, json, os
from collections import Counter

from analyze_main import final_code_ever_tested

DATA = "mbppplus_main_90"
OUT_CSV = f"results/analysis/all_runs_{DATA}.csv"
OUT_ENV = f"results/analysis/environment_{DATA}.md"
ORDER = {"A_oneshot": 0, "B_feedback": 1, "C1_agent": 2, "C2_agent": 3}


def strategy_of(path):
    """A, B, C1 or C2, from the file name."""
    name = os.path.basename(path)
    if name.startswith("oneshot_"): return "A"
    if name.startswith("feedback_"): return "B"
    if name.startswith("agent_c1_"): return "C1"
    if name.startswith("agent_c2_"): return "C2"
    raise ValueError(name)


def main():
    """Write both files and print the totals."""
    flags = {f"MBPP/{r['task_id']}": r["criterion"] for r in csv.DictReader(open(f"Dataset/{DATA}_posthoc_flags.csv"))}
    hidden = {}
    for line in open(f"Dataset/{DATA}.jsonl"):
        t = json.loads(line)
        hidden[f"MBPP/{t['task_id']}"] = t["n_hidden_inputs"]

    rows, env_rows = [], []
    for csv_path in sorted(glob.glob(f"results/*_{DATA}.csv")):
        base = csv_path[:-4]
        stops, tested = {}, {}
        for line in open(base + "_code.jsonl"):
            r = json.loads(line)
            stops[r["task_id"]] = r.get("stop_reason") or "single_call"
            if strategy_of(csv_path) in ("C1", "C2"):
                tested[r["task_id"]] = final_code_ever_tested(r)
        run = json.load(open(base + ".json"))
        s, e = run["settings"], run["settings"]["environment"]
        env_rows.append((s["model"], strategy_of(csv_path), e.get("cuda_visible_devices"), ", ".join(e.get("gpus", [])),
                         e.get("cuda"), e.get("torch"), e.get("transformers"), e.get("accelerate"), e.get("python"),
                         e.get("model_revision"), e.get("model_class"), e.get("dtype"), s.get("quant"),
                         s.get("decoding"), s.get("max_new_tokens"), s.get("remote_code"),
                         s.get("timeout_s"), s.get("mem_limit_mb"), os.path.basename(base)))
        for r in csv.DictReader(open(csv_path)):
            r["strategy"] = strategy_of(csv_path)
            r["stop_reason"] = stops[r["task_id"]]
            r["hidden_test_inputs"] = hidden[r["task_id"]]
            r["flagged_after_run"] = flags.get(r["task_id"], "")
            r["final_code_ever_tested"] = tested.get(r["task_id"], "")
            r["source_file"] = os.path.basename(csv_path)
            rows.append(r)

    first = ["task_id", "difficulty", "model", "strategy", "solved", "status", "stop_reason", "flagged_after_run",
             "hidden_test_inputs"]
    rest = []
    for r in rows:
        rest += [k for k in r if k not in first and k not in rest]
    rows.sort(key=lambda r: (r["model"], ["A", "B", "C1", "C2"].index(r["strategy"]), int(r["task_id"].split("/")[1])))
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=first + rest, restval="")
        w.writeheader()
        w.writerows(rows)

    with open(OUT_ENV, "w") as f:
        f.write(f"# Environment of the main experiment ({DATA})\n\n")
        f.write("Copied from `settings` in each run JSON in `results/`. Each model had its own GPU and ran its four "
                "strategies one after another, one request at a time.\n\n")
        f.write("| Model | Strategy | CUDA device | GPU | CUDA | torch | transformers | accelerate | Python | "
                "Model revision | Model class | dtype | Quantization | Decoding | Max new tokens | trust_remote_code | "
                "Exec. time limit (s) | Exec. memory limit (MB) | Run file |\n")
        f.write("|" + "---|" * 19 + "\n")
        for e in sorted(env_rows, key=lambda x: (x[0], x[1])):
            f.write("| " + " | ".join(str(x) for x in e) + " |\n")

    by = Counter((r["model"].split("/")[1], r["strategy"]) for r in rows if r["solved"] == "1")
    print(f"{len(rows)} runs, {sum(r['solved'] == '1' for r in rows)} solved")
    for k in sorted(by): print(" ", k, by[k])
    print("stop reasons:", dict(Counter(r["stop_reason"] for r in rows)))
    print("written", OUT_CSV, OUT_ENV)


if __name__ == "__main__":
    main()
