"""Analysis of the main experiment, as fixed in docs/PROTOCOL.md (section 9) before the run.

For each model: solve rates with Wilson intervals (overall and per tier), Cochran's Q, exact McNemar tests with
Holm correction and Newcombe intervals, cost (calls, tokens, versions, test runs, time) with Wilcoxon tests, and
behaviour (repairs, regressions, untested final code, visible-only passes). Everything is reported with and
without the tasks flagged after the run (--flags).

    python src/analyze_main.py --data mbppplus_main_90
"""
import argparse
import csv
import glob
import json
import statistics
from math import comb
from pathlib import Path

from scipy import stats as st

Z = 1.959964
STRATS = ["A", "B", "C1", "C2"]
MODEL_ORDER = ["Qwen", "DeepSeek", "Seed-Coder"]
TIERS = ["Easy", "Medium", "Hard"]


# statistics
def wilson(k, n):
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * ((p * (1 - p) / n + Z * Z / (4 * n * n)) ** 0.5) / (1 + Z * Z / n)
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(x, y):
    """Paired difference p(y) - p(x) with the 95% Newcombe interval (method 10)."""
    ts = list(x)
    n = len(ts)
    a = sum(x[t] and y[t] for t in ts)
    b = sum(x[t] and not y[t] for t in ts)
    c = sum((not x[t]) and y[t] for t in ts)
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
    return diff, max(-1.0, lo), min(1.0, hi), b, c


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def cochran_q(table):
    """table: list of rows (tasks), each a list of 0/1 (strategies). Returns (Q, df, p)."""
    k = len(table[0])
    col = [sum(r[j] for r in table) for j in range(k)]
    row = [sum(r) for r in table]
    n_tot = sum(row)
    den = k * n_tot - sum(r * r for r in row)
    if den == 0:
        return 0.0, k - 1, 1.0
    q = (k - 1) * (k * sum(c * c for c in col) - n_tot ** 2) / den
    return q, k - 1, float(st.chi2.sf(q, k - 1))


def holm(ps):
    """Holm-adjusted p values, same order as given."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def wilcoxon(x, y):
    d = [b - a for a, b in zip(x, y)]
    if not any(d):
        return 1.0, 0.0
    return float(st.wilcoxon(x, y, zero_method="wilcox").pvalue), statistics.median(d)


# data
def short_model(label):
    for key in MODEL_ORDER:
        if key in label:
            return key
    return label.split("/")[-1]


def find_runs(results, data):
    runs = {}
    for f in sorted(glob.glob(str(results / f"oneshot_*_mbpp_{data}.csv"))):
        label = Path(f).stem[len("oneshot_"):-len(f"_mbpp_{data}")]
        found = {"A": f}
        for key, pat in (("B", "feedback_r*"), ("C1", "agent_c1_*"), ("C2", "agent_c2_*")):
            g = sorted(glob.glob(str(results / f"{pat}_{label}_mbpp_{data}.csv")))
            if g:
                found[key] = g[-1]
        if len(found) == 4:
            runs[short_model(label)] = found
    return dict(sorted(runs.items(), key=lambda kv: MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99))


def num(r, k, default=0.0):
    v = r.get(k)
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


def first_correct(s, r):
    v = r.get("first_code_status") or (r["status"] if s == "A" else r.get("first_status", ""))
    return v == "passed"


def final_code_ever_tested(log):
    """Agent log: was the final code (same text) run on the visible test at any step?

    tested_final in the CSV only counts a test after the last write_code, so saving the same code again
    after a test makes it look untested. This checks the code itself."""
    code, tested = "", set()
    for step in log["steps"]:
        obs = (step.get("observation") or "").split("\n")[0]
        if step.get("action") in ("write_code", "start_code_from_A") and obs.startswith("Code saved"):
            code = step["code"]
        elif step.get("action") == "run_tests" and code and (obs.startswith("PASSED") or (
                obs.startswith("FAILED:") and not any(e in obs for e in ("SyntaxError", "IndentationError", "TabError")))):
            tested.add(code.strip())
    final = (log.get("final_code") or "").strip()
    return int(bool(final) and final in tested)


def load(runs):
    data = {}
    for m, files in runs.items():
        data[m] = {}
        for s, f in files.items():
            data[m][s] = {r["task_id"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}
            log = Path(f[:-4] + "_code.jsonl")
            if log.exists():
                for line in open(log, encoding="utf-8"):
                    rec = json.loads(line)
                    row = data[m][s].get(rec["task_id"])
                    if row is not None:
                        row["stop_reason"] = rec.get("stop_reason") or "single_call"
                        if s in ("C1", "C2"):
                            row["final_code_ever_tested"] = final_code_ever_tested(rec)
    return data


# report
def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * lo:.0f}–{100 * hi:.0f}%"


def effectiveness(data, tasks, md, out_rows, label):
    md += [f"### Solve rate ({label}, {len(tasks)} tasks)", "",
           "| Model | " + " | ".join(STRATS) + " |", "|---|" + "---|" * len(STRATS)]
    for m, d in data.items():
        cells = []
        for s in STRATS:
            k = sum(int(d[s][t]["solved"]) for t in tasks)
            cells.append(f"{pct(k, len(tasks))}<br>CI {ci(k, len(tasks))}")
            out_rows.append({"set": label, "model": m, "strategy": s, "tier": "all", "solved": k, "tasks": len(tasks),
                             "ci_low": round(wilson(k, len(tasks))[0], 4), "ci_high": round(wilson(k, len(tasks))[1], 4)})
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    md += ["", f"### Solve rate by difficulty ({label})", "",
           "| Model | Tier | " + " | ".join(STRATS) + " |", "|---|---|" + "---|" * len(STRATS)]
    for m, d in data.items():
        for tier in TIERS:
            tt = [t for t in tasks if d["A"][t]["difficulty"] == tier]
            if not tt:
                continue
            cells = []
            for s in STRATS:
                k = sum(int(d[s][t]["solved"]) for t in tt)
                cells.append(pct(k, len(tt)))
                out_rows.append({"set": label, "model": m, "strategy": s, "tier": tier, "solved": k, "tasks": len(tt),
                                 "ci_low": round(wilson(k, len(tt))[0], 4), "ci_high": round(wilson(k, len(tt))[1], 4)})
            md.append(f"| {m} | {tier} | " + " | ".join(cells) + " |")
    md.append("")


def statistics_section(data, tasks, md, out_rows, label):
    md += [f"### Paired comparisons ({label})", "",
           "Cochran's Q over the four strategies, then exact McNemar tests for every pair with Holm correction "
           "(6 pairs per model). Difference = second minus first, with 95% Newcombe interval; b = only the "
           "first solved, c = only the second solved.", ""]
    for m, d in data.items():
        table = [[int(d[s][t]["solved"]) for s in STRATS] for t in tasks]
        q, df, p = cochran_q(table)
        md += [f"**{m}**: Cochran's Q = {q:.2f}, df = {df}, p = {p:.3f}", "",
               "| Pair | Difference | 95% CI | b | c | p (exact) | p (Holm) |", "|---|---|---|---|---|---|---|"]
        pairs = [(STRATS[i], STRATS[j]) for i in range(4) for j in range(i + 1, 4)]
        res = []
        for s1, s2 in pairs:
            x = {t: int(d[s1][t]["solved"]) for t in tasks}
            y = {t: int(d[s2][t]["solved"]) for t in tasks}
            diff, lo, hi, b, c = newcombe(x, y)
            res.append((s1, s2, diff, lo, hi, b, c, mcnemar_exact(b, c)))
        adj = holm([r[-1] for r in res])
        for (s1, s2, diff, lo, hi, b, c, p_raw), p_h in zip(res, adj):
            md.append(f"| {s1} vs {s2} | {100 * diff:+.1f} pp | {100 * lo:+.1f} to {100 * hi:+.1f} | {b} | {c} | "
                      f"{p_raw:.3f} | {p_h:.3f} |")
            out_rows.append({"set": label, "model": m, "pair": f"{s1}-{s2}", "diff": round(diff, 4), "ci_low": round(lo, 4),
                             "ci_high": round(hi, 4), "b": b, "c": c, "p_exact": round(p_raw, 4), "p_holm": round(p_h, 4),
                             "cochran_q": round(q, 3), "cochran_p": round(p, 4)})
        md.append("")


def cost_section(data, tasks, md, out_rows):
    md += ["### Cost per task (all tasks, means)", "",
           "LLM calls = generate calls (C2 includes A's call). Code versions = code texts produced; test runs = "
           "visible-test executions by the strategy itself. Diagnostic runs are not included in the times. "
           "Tokens / solved = all input and output tokens of all runs (failed runs included) divided by the "
           "number of solved tasks; x A = the same, relative to A for the same model.", "",
           "| Model | Strategy | LLM calls | Input tok | Output tok | Tokens / solved | x A | Code versions (distinct) | "
           "Test runs | Gen s | Exec s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in data.items():
        base_tps = None
        for s in STRATS:
            rows = [d[s][t] for t in tasks]
            n = len(rows)
            solved = sum(int(r["solved"]) for r in rows)
            mean = lambda k: sum(num(r, k) for r in rows) / n
            tok = sum(num(r, "input_tokens") + num(r, "output_tokens") for r in rows)
            versions = mean("code_versions") if rows[0].get("code_versions") not in (None, "") else float("nan")
            distinct = mean("distinct_code_versions") if rows[0].get("distinct_code_versions") not in (None, "") else float("nan")
            tests = mean("test_runs") if rows[0].get("test_runs") not in (None, "") else float("nan")
            f2 = lambda v: "-" if v != v else f"{v:.2f}"  # nan (field missing in older runs) -> "-"
            tps = tok / solved if solved else float("nan")
            base_tps = tps if s == "A" else base_tps
            md.append(f"| {m} | {s} | {mean('llm_calls'):.2f} | {mean('input_tokens'):.0f} | {mean('output_tokens'):.0f} | "
                      f"{tps:.0f} | {tps / base_tps:.1f} | {f2(versions)} ({f2(distinct)}) | {f2(tests)} | "
                      f"{mean('gen_time_s'):.2f} | {mean('exec_time_s'):.2f} |" if solved else
                      f"| {m} | {s} | {mean('llm_calls'):.2f} | - | - | - | - | - | - | - | - |")
            out_rows.append({"model": m, "strategy": s, "llm_calls": round(mean("llm_calls"), 3),
                             "input_tokens": round(mean("input_tokens"), 1), "output_tokens": round(mean("output_tokens"), 1),
                             "tokens_per_solved": round(tok / solved, 1) if solved else "",
                             "tokens_per_solved_vs_A": round(tps / base_tps, 2) if solved else "",
                             "code_versions": round(versions, 3),
                             "distinct_code_versions": round(distinct, 3), "test_runs": round(tests, 3),
                             "gen_time_s": round(mean("gen_time_s"), 3), "exec_time_s": round(mean("exec_time_s"), 3)})
    md += ["", "Paired Wilcoxon signed-rank tests on per-task cost (Holm over the 6 pairs per model and metric); "
           "median difference = second minus first.", "",
           "| Model | Metric | Pair | Median difference | p (Holm) |", "|---|---|---|---|---|"]
    for m, d in data.items():
        for metric in ("llm_calls", "input_tokens"):
            pairs = [(STRATS[i], STRATS[j]) for i in range(4) for j in range(i + 1, 4)]
            res = [wilcoxon([num(d[a][t], metric) for t in tasks], [num(d[b][t], metric) for t in tasks]) for a, b in pairs]
            adj = holm([r[0] for r in res])
            for (a, b), (p, med), ph in zip(pairs, res, adj):
                md.append(f"| {m} | {metric} | {a} vs {b} | {med:+.1f} | {ph:.3f} |")
    md.append("")


def behaviour_section(data, tasks, md, out_rows):
    md += ["### Behaviour", "",
           "First correct = first code passes all hidden tests. Repaired = first code wrong, final correct. "
           "Regressed = first code correct, final wrong. Untested final = no visible test after the last "
           "write_code action (as logged; saving the same code again counts as a change). Final code never "
           "tested = the exact final code was never run on the visible test at any step (agent only). A never "
           "tests. Visible-only = final code passes the visible test but fails the hidden tests.", "",
           "| Model | Strategy | First correct | Repaired / first wrong | Regressed / first correct | Untested final | "
           "Final code never tested | Visible-only |", "|---|---|---|---|---|---|---|---|"]
    stops = {}
    for m, d in data.items():
        for s in STRATS:
            rows = [d[s][t] for t in tasks]
            fc = [first_correct(s, r) for r in rows]
            sol = [int(r["solved"]) for r in rows]
            rep = sum((not f) and v for f, v in zip(fc, sol))
            reg = sum(f and not v for f, v in zip(fc, sol))
            has_vis = rows[0].get("visible_passed") not in (None, "")
            untested = ("all (by design)" if s == "A" else
                        str(sum(not int(num(r, "tested_final")) for r in rows)) if rows[0].get("tested_final") not in (None, "") else "-")
            vis_only = sum(int(num(r, "visible_passed")) and not int(r["solved"]) for r in rows) if has_vis else "-"
            never = (str(sum(1 - r["final_code_ever_tested"] for r in rows))
                     if s in ("C1", "C2") and "final_code_ever_tested" in rows[0] else "-")
            for f, v, r in zip(fc, sol, rows):
                if f and not v:
                    stops[r.get("stop_reason", "?")] = stops.get(r.get("stop_reason", "?"), 0) + 1
            md.append(f"| {m} | {s} | {pct(sum(fc), len(rows))} | {rep} / {len(rows) - sum(fc)} | "
                      f"{reg} / {sum(fc)} | {untested} | {never} | {vis_only} |")
            out_rows.append({"model": m, "strategy": s, "first_correct": sum(fc), "repaired": rep,
                             "first_wrong": len(rows) - sum(fc), "regressed": reg, "untested_final": untested,
                             "final_code_never_tested": never,
                             "visible_only": vis_only})
    md += ["", "How the regressed runs ended (stop reason): "
           + (", ".join(f"{k} {v}" for k, v in sorted(stops.items())) or "none") + ".", ""]


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mbppplus_main_90")
    ap.add_argument("--results", default="results")
    ap.add_argument("--flags", default=None, help="comma-separated task ids, or a CSV with a task_id column")
    a = ap.parse_args()
    results = Path(a.results)
    runs = find_runs(results, a.data)
    if not runs:
        raise SystemExit(f"No complete A/B/C1/C2 runs for {a.data} in {results}")
    data = load(runs)
    tasks = sorted(set.intersection(*[set(d[s]) for d in data.values() for s in STRATS]),
                   key=lambda t: int(t.split("/")[1]))
    flags_src = a.flags or f"Dataset/{a.data}_posthoc_flags.csv"
    if Path(flags_src).exists():
        flagged = {f"MBPP/{r['task_id']}" for r in csv.DictReader(open(flags_src, encoding="utf-8"))}
    else:
        flagged = {f"MBPP/{x.strip()}" for x in (a.flags or "").split(",") if x.strip().isdigit()}
    clean = [t for t in tasks if t not in flagged]

    md = [f"# Main analysis: {a.data}", "",
          f"Models: {', '.join(data)}. Tasks: {len(tasks)} (same tasks for every model and strategy). "
          f"Flagged after the run: {len(tasks) - len(clean)} "
          f"({', '.join(sorted(flagged & set(tasks), key=lambda t: int(t.split('/')[1]))) or 'none'}).", "",
          "## 1. Effectiveness", ""]
    eff, sta, cost, beh = [], [], [], []
    effectiveness(data, tasks, md, eff, "all tasks")
    if len(clean) < len(tasks):
        effectiveness(data, clean, md, eff, "without flagged tasks")
    md += ["## 2. Statistical comparison", ""]
    statistics_section(data, tasks, md, sta, "all tasks")
    if len(clean) < len(tasks):
        statistics_section(data, clean, md, sta, "without flagged tasks")
    md += ["## 3. Cost", ""]
    cost_section(data, tasks, md, cost)
    md += ["## 4. Behaviour", ""]
    behaviour_section(data, tasks, md, beh)

    out = results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"main_{a.data}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name, rows in (("solve_rates", eff), ("pairwise", sta), ("cost", cost), ("behaviour", beh)):
        write_csv(out / f"main_{a.data}_{name}.csv", rows)
    print(f"Wrote {out / f'main_{a.data}.md'} ({len(tasks)} tasks, {len(data)} models)")


if __name__ == "__main__":
    main()
