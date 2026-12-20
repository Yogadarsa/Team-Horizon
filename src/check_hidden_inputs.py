"""Counts the hidden test inputs of each main task: all, distinct, and distinct ones other than the visible test's input.

MBPP+ keeps the original MBPP inputs, so the visible test's input is usually one of the hidden inputs, and a few
tasks list the same input twice. Lists and tuples count as the same input.

    python src/check_hidden_inputs.py   # writes results/analysis/hidden_inputs_mbppplus_main_90.csv
"""
import ast, csv, json, re, statistics

DATA = "mbppplus_main_90"


def norm(x):
    """Tuples become lists, so (1, 2) and [1, 2] count as the same input."""
    if isinstance(x, (list, tuple)):
        return [norm(y) for y in x]
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items()}
    return x


def main():
    rows = []
    for line in open(f"Dataset/{DATA}.jsonl"):
        t = json.loads(line)
        inputs = [norm(x) for x in ast.literal_eval(re.search(r"^_INPUTS = (.*)$", t["hidden_tests"], re.M).group(1))]
        call = next(n for n in ast.walk(ast.parse(t["test_list"][0]))
                    if isinstance(n, ast.Call) and getattr(n.func, "id", None) == t["entry_point"])
        visible = norm([ast.literal_eval(a) for a in call.args])
        distinct = {}
        for x in inputs:
            distinct.setdefault(repr(x), x)
        is_visible = lambda k, x: k == repr(visible) or x == visible
        rows.append({"task_id": f"MBPP/{t['task_id']}", "hidden_inputs": len(inputs), "distinct": len(distinct),
                     "visible_input_included": int(any(is_visible(k, x) for k, x in distinct.items())),
                     "distinct_without_visible": sum(not is_visible(k, x) for k, x in distinct.items())})
    out = f"results/analysis/hidden_inputs_{DATA}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ("hidden_inputs", "distinct", "distinct_without_visible"):
        v = [r[k] for r in rows]
        print(f"{k}: {min(v)}-{max(v)} (median {statistics.median(v)})")
    print("visible input among the hidden inputs:", sum(r["visible_input_included"] for r in rows), "of", len(rows))
    print("tasks with repeated inputs:", sum(r["distinct"] < r["hidden_inputs"] for r in rows))
    print("written", out)


if __name__ == "__main__":
    main()
