"""Build the task files for the main experiment from MBPP+ (EvalPlus), in a fixed, documented way.

What it does (every step is recorded in Dataset/mbppplus_selection.csv):
  1. Loads MBPP+ v0.2.0 through the evalplus package and checks the file's SHA-256.
  2. Excludes the 30 pilot tasks (Dataset/mbpp_final_30.jsonl; the 10 initial tasks are a subset).
  3. Excludes tasks that EvalPlus grades with a special rule (set comparison, "not None", custom oracle),
     so that every task uses the same comparison rule.
  4. Computes the expected outputs by running the canonical solution once on every input (as EvalPlus
     does), and excludes tasks whose inputs or outputs can't be written back exactly as Python literals,
     or whose canonical solution is slow (> SLOW_S seconds for all inputs).
  5. Checks every remaining task inside our sandbox: the canonical solution must pass the visible test
     and the full hidden test program within the normal limits.
  6. Difficulty: number of AST nodes of the canonical solution (calibrated on the 28 pilot tasks that are
     in MBPP+: Spearman 0.85 with our manual labels). Easy / Medium / Hard = lower / middle / upper third
     of the eligible pool.
  7. Draws 30 tasks per tier with a fixed seed (main set), then 2 per tier from the rest (dev set for the
     integration check). Tasks found flawed in the manual review are replaced by the next task of the
     same tier in the same random order (see --flawed).

Output (Dataset/): mbppplus_main_90.jsonl, mbppplus_dev_6.jsonl, mbppplus_selection.csv,
mbppplus_selection.json (versions, hash, cut-points, counts).

The task rows keep the team format (task_id, prompt, test_imports, test_list, difficulty), so the
strategies are unchanged: test_list[0] is the visible test from the MBPP+ prompt (shown to the model and
used for feedback). The field hidden_tests holds the final evaluation program (all base + plus inputs);
baseline_oneshot.normalize() uses it instead of test_list when it is present.

    python src/select_mbppplus.py                      # build the files
    python src/select_mbppplus.py --flawed 123,456     # rebuild after the manual review
    python src/select_mbppplus.py --check              # rebuild in memory and compare with the files
"""
import argparse
import ast
import copy
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_oneshot as base  # noqa: E402
import strategy_b as sb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Dataset"
VERSION = "v0.2.0"
SHA256 = "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad"
SEED = 2026
PER_TIER, DEV_PER_TIER = 30, 2
SLOW_S = 2.0          # canonical solution on all inputs, outside the sandbox
TIMEOUT = 10          # same limit as the experiment
PILOT_FILES = ["mbpp_final_30.jsonl", "mbpp_initial_10.jsonl"]

# EvalPlus grades these with a special rule (evalplus/eval/__init__.py and _special_oracle.py)
SPECIAL = {"are_equivalent", "sum_div", "surface_Area", "digit_distance_nums",
           "check_str", "text_match_three", "text_starta_endb",
           "similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly",
           "larg_nnum", "intersection_array", "find_dissimilar", "Diff"}

# The final evaluation program. Same comparison as EvalPlus for MBPP: exact equality; for floats
# (or when the task sets atol) numpy.allclose(out, exp, rtol=1e-07, atol) with atol >= 1e-6.
HIDDEN_TEMPLATE = '''
# Hidden tests: MBPP+ {version}, {n} inputs (base + plus); expected outputs from the canonical solution.
import copy as _copy

_ATOL = {atol!r}
_INPUTS = {inputs}
_EXPECTED = {expected}


def _is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    return False


def _close(out, exp, atol):
    if isinstance(exp, (list, tuple)):
        return type(out) == type(exp) and len(out) == len(exp) and all(_close(a, b, atol) for a, b in zip(out, exp))
    if isinstance(exp, bool) or not isinstance(exp, (int, float)) or isinstance(out, bool) or not isinstance(out, (int, float)):
        return out == exp
    return abs(out - exp) <= atol + 1e-07 * abs(exp)


def _check(out, exp, atol):
    if out == exp:
        return True
    if atol == 0 and _is_floats(exp):
        atol = 1e-6
    return atol != 0 and type(out) == type(exp) and _close(out, exp, atol)


for _i, (_inp, _exp) in enumerate(zip(_INPUTS, _EXPECTED)):
    _out = {entry}(*_copy.deepcopy(_inp))
    assert _check(_out, _exp, _ATOL), "hidden test %d of %d failed" % (_i + 1, len(_INPUTS))
'''

# Runs the trusted canonical solution in a separate process and prints repr() of every output.
_GROUND_TRUTH = r'''
import copy, json, resource, sys, time
resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))  # 2 GB, so the result does not depend on the machine
src, entry, inputs = json.loads(sys.stdin.read())
inputs = eval(inputs)
g = {}
exec(src, g)
t0 = time.perf_counter()
out = [g[entry](*copy.deepcopy(i)) for i in inputs]
dt = time.perf_counter() - t0
ok = []
for x in out:
    try:
        ok.append(eval(repr(x)) == x and type(eval(repr(x))) is type(x))
    except Exception:
        ok.append(False)
print(json.dumps({"expected": repr(out), "roundtrip": all(ok), "seconds": dt}))
'''


def load_mbpp_plus():
    from evalplus.data import get_mbpp_plus
    from evalplus.data.mbpp import _ready_mbpp_plus_path
    path = _ready_mbpp_plus_path(version=VERSION)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != SHA256:
        sys.exit(f"MBPP+ file hash differs: {digest} (expected {SHA256})")
    return get_mbpp_plus(version=VERSION), digest


def split_prompt(prompt):
    """MBPP+ prompt = docstring with the description and one assert. Returns (description, assert)."""
    lines = [l for l in prompt.strip().strip('"').strip().splitlines()]
    tests = [l.strip() for l in lines if l.strip().startswith("assert")]
    text = "\n".join(l for l in lines if not l.strip().startswith("assert")).strip()
    return text, tests[0]


def ast_nodes(src):
    return sum(1 for _ in ast.walk(ast.parse(src)))


def roundtrips(value):
    try:
        return eval(repr(value)) == value
    except Exception:
        return False


def ground_truth(task, inputs):
    payload = json.dumps([task["canonical_solution"], task["entry_point"], repr(inputs)])
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _GROUND_TRUTH], input=payload, capture_output=True,
                           text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, "canonical solution timed out"
    if p.returncode != 0:
        last = (p.stderr.strip().splitlines() or [f"exit code {p.returncode}"])[-1]
        return None, "canonical solution failed (" + last[:100] + ")"
    return json.loads(p.stdout), ""


def imports_for(test):
    mods = sorted({n.value.id for n in ast.walk(ast.parse(test))
                   if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ("math", "sys", "re")})
    return [f"import {m}" for m in mods]


def build(flawed=()):
    plus, digest = load_mbpp_plus()
    pilot = {json.loads(l)["task_id"] for f in PILOT_FILES for l in open(DATA / f, encoding="utf-8") if l.strip()}
    records, eligible = [], []
    for key, t in plus.items():
        tid = int(key.split("/")[1])
        rec = {"task_id": tid, "entry_point": t["entry_point"], "ast_nodes": ast_nodes(t["canonical_solution"]),
               "n_tests": len(t["base_input"]) + len(t["plus_input"]), "atol": float(t["atol"] or 0),
               "excluded": "", "tier": "", "selected": "", "order": ""}
        records.append(rec)
        if tid in pilot:
            rec["excluded"] = "pilot task"
            continue
        if t["entry_point"] in SPECIAL:
            rec["excluded"] = "special EvalPlus grading rule"
            continue
        text, visible = split_prompt(t["prompt"])
        if base.called_function(visible) != t["entry_point"]:
            rec["excluded"] = "visible test does not call the entry point"
            continue
        inputs = list(t["base_input"]) + list(t["plus_input"])
        if not roundtrips(inputs):
            rec["excluded"] = "inputs are not exact Python literals"
            continue
        gt, err = ground_truth(t, inputs)
        if gt is None:
            rec["excluded"] = err
            continue
        if not gt["roundtrip"]:
            rec["excluded"] = "outputs are not exact Python literals"
            continue
        if gt["seconds"] > SLOW_S:
            rec["excluded"] = f"canonical solution slow ({gt['seconds']:.1f} s)"
            continue
        hidden = HIDDEN_TEMPLATE.format(version=VERSION, n=len(inputs), atol=rec["atol"], inputs=repr(inputs),
                                        expected=gt["expected"], entry=t["entry_point"])
        setup = imports_for(visible)
        row = {"task_id": tid, "prompt": text, "test_imports": setup, "test_list": [visible],
               "hidden_tests": hidden, "entry_point": t["entry_point"], "n_hidden_inputs": len(inputs),
               "source": f"MBPP+ {VERSION} Mbpp/{tid}", "ast_nodes": rec["ast_nodes"]}
        # inside our sandbox, with the experiment's limits: canonical passes the visible and the hidden tests
        sol = t["canonical_solution"]
        task = base.normalize(row, "mbpp")
        vis = base.run_code(sol + "\n\n" + "\n".join(setup) + "\n" + sb.make_dev_test(visible), TIMEOUT)
        if vis[0] != "passed":
            rec["excluded"] = f"canonical fails the visible test in the sandbox ({vis[1][:80]})"
            continue
        hid = base.run_code(base.add_tests_to_code(task, sol), TIMEOUT)
        if hid[0] != "passed":
            rec["excluded"] = f"canonical fails the hidden tests in the sandbox ({hid[1][:80]})"
            continue
        rec["sandbox_s"] = round(hid[2], 3)
        eligible.append((rec, row))
        print(f"  ok Mbpp/{tid:<4} nodes={rec['ast_nodes']:<4} inputs={len(inputs):<4} sandbox={hid[2]:.2f}s", flush=True)

    # difficulty: thirds of the eligible pool by AST nodes (ties go to the lower tier)
    nodes = sorted(r["ast_nodes"] for r, _ in eligible)
    n = len(nodes)
    cut1, cut2 = nodes[n // 3 - 1], nodes[2 * n // 3 - 1]
    tiers = {"Easy": [], "Medium": [], "Hard": []}
    for rec, row in eligible:
        tier = "Easy" if rec["ast_nodes"] <= cut1 else "Medium" if rec["ast_nodes"] <= cut2 else "Hard"
        rec["tier"] = row["difficulty"] = tier
        tiers[tier].append((rec, row))

    # agreement of these tiers with our manual labels of the pilot tasks (which are not in the pool)
    labels = {json.loads(l)["task_id"]: json.loads(l)["difficulty"] for l in open(DATA / PILOT_FILES[0], encoding="utf-8")}
    pairs = [("Easy" if r["ast_nodes"] <= cut1 else "Medium" if r["ast_nodes"] <= cut2 else "Hard", labels[r["task_id"]])
             for r in records if r["task_id"] in labels]
    agreement = {"pilot_tasks": len(pairs), "same_tier": sum(a == b for a, b in pairs),
                 "off_by_two_tiers": sum({a, b} == {"Easy", "Hard"} for a, b in pairs)}

    rng = random.Random(SEED)
    main, dev = [], []
    for tier in ("Easy", "Medium", "Hard"):
        pool = sorted(tiers[tier], key=lambda x: x[0]["task_id"])
        rng.shuffle(pool)
        for i, (rec, row) in enumerate(pool):
            rec["order"] = i + 1
        usable = [x for x in pool if x[0]["task_id"] not in flawed]
        for rec, _ in pool:
            if rec["task_id"] in flawed:
                rec["excluded"] = "flawed (manual review)"
        for rec, row in usable[:PER_TIER]:
            rec["selected"] = "main"
            main.append(row)
        for rec, row in usable[PER_TIER:PER_TIER + DEV_PER_TIER]:
            rec["selected"] = "dev"
            dev.append(row)
    key = lambda r: ({"Easy": 0, "Medium": 1, "Hard": 2}[r["difficulty"]], r["task_id"])
    main.sort(key=key)
    dev.sort(key=key)
    counts = {}
    for r in records:
        reason = r["excluded"].split(" (")[0] if r["excluded"] else ("eligible" if r["tier"] else "")
        counts[reason] = counts.get(reason, 0) + 1
    meta = {"dataset": "MBPP+ (EvalPlus)", "version": VERSION, "sha256": digest, "evalplus": _evalplus_version(),
            "python": sys.version.split()[0], "seed": SEED, "tasks_in_mbppplus": len(plus),
            "pilot_tasks_excluded": sum(r["excluded"] == "pilot task" for r in records),
            "eligible": len(eligible), "cut_points_ast_nodes": {"easy_max": cut1, "medium_max": cut2},
            "tier_sizes": {k: len(v) for k, v in tiers.items()}, "counts": counts,
            "pilot_label_agreement": agreement,
            "flawed_replaced": sorted(flawed), "main": [r["task_id"] for r in main], "dev": [r["task_id"] for r in dev]}
    return records, main, dev, meta


def _evalplus_version():
    try:
        import evalplus
        return evalplus.__version__
    except Exception:
        return None


def write(records, main, dev, meta):
    for name, rows in (("mbppplus_main_90.jsonl", main), ("mbppplus_dev_6.jsonl", dev)):
        with open(DATA / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    fields = ["task_id", "entry_point", "ast_nodes", "tier", "n_tests", "atol", "sandbox_s", "excluded", "order", "selected"]
    with open(DATA / "mbppplus_selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(records, key=lambda r: r["task_id"]))
    (DATA / "mbppplus_selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flawed", default="", help="comma-separated task ids found flawed in the manual review")
    ap.add_argument("--check", action="store_true", help="rebuild and compare with the saved files")
    a = ap.parse_args()
    flawed = {int(x) for x in a.flawed.split(",") if x.strip()}
    if a.check and not flawed and (DATA / "mbppplus_selection.json").exists():
        flawed = set(json.loads((DATA / "mbppplus_selection.json").read_text())["flawed_replaced"])
    records, main_rows, dev, meta = build(flawed)
    if a.check:
        saved = [json.loads(l) for l in open(DATA / "mbppplus_main_90.jsonl", encoding="utf-8")]
        same = saved == json.loads(json.dumps(main_rows))
        print("Rebuilt main set is identical to the saved file." if same else "DIFFERENT from the saved file!")
        sys.exit(0 if same else 1)
    write(records, main_rows, dev, meta)
    print(json.dumps({k: meta[k] for k in ("eligible", "cut_points_ast_nodes", "tier_sizes", "counts",
                                          "pilot_label_agreement")}, indent=1))
    print(f"main: {len(main_rows)} tasks, dev: {len(dev)} tasks -> Dataset/mbppplus_main_90.jsonl, mbppplus_dev_6.jsonl")


if __name__ == "__main__":
    main()
