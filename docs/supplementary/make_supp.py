"""Supplementary materials for the paper (markdown, then docx with pandoc).

Run from the repository root:
    python docs/supplementary/make_supp.py . docs/supplementary/supp.md docs/figures
    cd docs/supplementary && pandoc supp.md -o Supplementary_Materials.docx --toc --toc-depth=2
"""
import ast, csv, json, glob, re, sys
from pathlib import Path
R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); FIG = Path(sys.argv[3])
md = []
A = md.append
def code(txt, lang=""):
    A(f"~~~~{lang}\n{txt.rstrip()}\n~~~~\n")
A("---\ntitle: \"Supplementary Materials\"\nsubtitle: \"Experimental Study of the Effectiveness and Computational Efficiency of LLM-Based Programming Agents\"\n---\n")
A("Contents: S1 flowcharts of strategies A and B; S2 prompts; S3 configuration; S4 function map of the code; S5 task list "
  "and flagged tasks; S6 complete LLM input/output examples; S7 additional result tables; S8 sandbox validation; "
  "S9 reproduction. All numbers refer to the main experiment (90 MBPP+ tasks, 3 models, 4 strategies, 1,080 runs).\n")

# S1
A("# S1. Flowcharts of Strategies A and B\n")
A(f"![Strategy A: one-shot generation.]({FIG}/strategy_A_flowchart.png){{width=9cm}}\n")
A(f"![Strategy B: fixed execution-feedback loop with up to five repairs.]({FIG}/strategy_B_flowchart.png){{width=11cm}}\n")
A("Editable SVG and draw.io versions of all flowcharts and of the architecture diagram are in `docs/figures/` of the repository.\n")

# S2 prompts, taken from the logs of the main run (Qwen, MBPP/63)
logs = {}
for f in glob.glob(str(R / "results" / "*Qwen*mbppplus_main_90_code.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r["task_id"] == "MBPP/63": logs[f.split("/")[-1].split("_")[0] + ("1" if "agent_c1" in f else "2" if "agent_c2" in f else "")] = r
A("# S2. Prompts\n")
A("The prompts are shown as rendered by the Qwen chat template for task MBPP/63; the other models receive the same "
  "messages in their own chat template.\n")
A("## S2.1 Strategy A (and the first attempt of B and the first step of C2)\n")
code(logs["oneshot"]["prompt_rendered"])
A("## S2.2 Strategy B, repair prompt\n")
rep = [a for a in logs["feedback"]["attempts"] if a["kind"] != "initial"]
code(rep[0]["prompt_rendered"] if rep else "(no repair needed)")
A("## S2.3 Strategy C, agent instructions and first message (C1; C2 receives the same after A's call)\n")
code(logs["agent1"]["first_prompt_rendered"])

# S3 configuration
A("# S3. Configuration\n")
A("| Setting | Value |\n|---|---|")
for k, v in [("Dataset", "MBPP+ v0.2.0 (EvalPlus), SHA-256 b54e7627…3dad; 90 main tasks, 6 development tasks"),
             ("Qwen", "Qwen/Qwen2.5-Coder-7B-Instruct, revision c03e6d358207e414f1eca0bb1891e29f1db0e242, transformers 5.20.2"),
             ("DeepSeek", "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct, revision e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11, transformers 4.57.6"),
             ("Seed-Coder", "ByteDance-Seed/Seed-Coder-8B-Instruct, revision 1c5af72afa21c22c9272a0b60a3a404195e88fcd, transformers 5.20.2"),
             ("Decoding", "greedy, at most 512 new tokens per call, bfloat16, no quantization, model's own chat template"),
             ("Hardware", "one NVIDIA A100-PCIE-40GB per model, KTU JupyterHub, Python 3.13.14, torch 2.11.0+cu128"),
             ("Strategy B", "1 attempt + up to 5 repairs; stop: visible test passes, 5 repairs used, same code and same error"),
             ("Strategy C", "at most 24 steps (1 LLM call each; C2: A's call is step 1), at most 6 saved code versions; stop: submit, 7th version, 24 steps, same code saved 3 times in a row"),
             ("Execution limits", "10 s wall time, CPU limit, 1024 MB memory, 10 MB per file and per output stream"),
             ("Statistics", "Wilson 95% CI; Cochran's Q; exact McNemar + Holm; Newcombe CI; Wilcoxon signed-rank + Holm")]:
    A(f"| {k} | {v} |")
A("")

# S4 function map
A("# S4. Function map\n")
A("Main modules and functions of the implementation (first line of each docstring).\n")
for name in ["baseline_oneshot.py", "strategy_b.py", "strategy_c.py", "select_mbppplus.py", "analyze_main.py", "sandbox_tests.py"]:
    p = R / "src" / name
    t = ast.parse(p.read_text())
    doc = (ast.get_docstring(t) or "").strip().splitlines()
    A(f"## `src/{name}`\n\n{doc[0] if doc else ''}\n")
    A("| Function | Purpose |\n|---|---|")
    for n in t.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
            d = (ast.get_docstring(n) or "").strip().splitlines()
            if d and n.name not in ("main", "selftest"):
                A(f"| `{n.name}` | {d[0].replace('|', '/')} |")
    A("")

# S5 tasks
A("# S5. Tasks\n")
flags = {int(r["task_id"]): r for r in csv.DictReader(open(R / "Dataset" / "mbppplus_main_90_posthoc_flags.csv"))}
rows = [json.loads(l) for l in open(R / "Dataset" / "mbppplus_main_90.jsonl")]
A("## S5.1 The 90 main tasks\n")
A("| Task | Tier | AST nodes | Hidden inputs | Flagged after the run |\n|---|---|---|---|---|")
for r in rows:
    fl = flags.get(r["task_id"], {}).get("criterion", "")
    A(f"| MBPP/{r['task_id']} | {r['difficulty']} | {r['ast_nodes']} | {r['n_hidden_inputs']} | {fl} |")
A("")
A("## S5.2 Tasks replaced before the run (manual review)\n")
A("| Task | Tier | Criterion | Evidence |\n|---|---|---|---|")
for r in csv.DictReader(open(R / "Dataset" / "mbppplus_review.csv")):
    A(f"| MBPP/{r['task_id']} | {r['tier']} | {r['criterion']} | {r['evidence'].replace('|', '/')} |")
A("")
A("## S5.3 Tasks flagged after the run\n")
A("| Task | Criterion | Evidence |\n|---|---|---|")
for k, r in sorted(flags.items()):
    A(f"| MBPP/{k} | {r['criterion']} | {r['evidence'].replace('|', '/')} |")
A("")

# S6 examples
A("# S6. Complete LLM input/output examples\n")
def show_a(r):
    A("**Prompt** (see S2.1). **Answer:**\n"); code(r["raw_output"]); A(f"Result on the hidden tests: `{r['status']}` {r['error'][:150]}\n")
def show_b(r):
    for a in r["attempts"]:
        A(f"**Attempt {a['attempt']} ({a['kind']})**, answer:\n"); code(a["raw_output"])
        A(f"Visible test: `{a['check_stage']}`" + (f"; feedback sent to the model: {a['feedback'][:300]}" if a.get("feedback") else "") + "\n")
    A(f"Stop reason: `{r['stop_reason']}`; final result on the hidden tests: `{r['status']}`\n")
def show_c(r):
    for s in r["steps"]:
        A(f"**Step {s['step']}: {s['action'] or 'invalid reply'}**\n")
        if s.get("raw_output"): code(s["raw_output"])
        elif s.get("code"): A("(A's solution, saved as version 1)\n"); code(s["code"], "python")
        if s.get("observation"): A(f"Observation returned to the agent: {s['observation'][:400]}\n")
    A(f"Stop reason: `{r['stop_reason']}`; final result on the hidden tests: `{r['status']}`\n")
A("## S6.1 MBPP/63 with Qwen: A fails, B and C2 repair the same first solution\n")
A(f"Task: {rows[[x['task_id'] for x in rows].index(63)]['prompt']}\n")
A("### A\n"); show_a(logs["oneshot"])
A("### B\n"); show_b(logs["feedback"])
A("### C2\n"); show_c(logs["agent2"])
for f in glob.glob(str(R / "results" / "agent_c2_*deepseek*mbppplus_main_90_code.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r["task_id"] == "MBPP/222":
            A("## S6.2 MBPP/222 with DeepSeek, C2: the agent breaks a correct solution\n")
            A(f"Task: {rows[[x['task_id'] for x in rows].index(222)]['prompt']}\n"); show_c(r)

# S7 tables
A("# S7. Additional result tables\n")
main = (R / "results" / "analysis" / "main_mbppplus_main_90.md").read_text()
main = main.split("\n", 2)[2].replace("<br>", " ")
main = re.sub(r"^## ", "## S7.", main, flags=re.M).replace("## S7.1. ", "## S7.1 ").replace("### ", "#### ")
main = re.sub(r"## S7\.(\d)\. ", r"## S7.\1 ", main)
A(main)
fa = (R / "results" / "analysis" / "failure_analysis_mbppplus_main_90.md").read_text().split("\n", 2)[2]
A("## S7.5 Manual failure analysis\n"); A(fa.replace("## Per task", "#### Per task"))

# S8 sandbox
A("# S8. Sandbox validation (SEC-01 to SEC-15)\n")
sb = (R / "results" / "analysis" / "sandbox_tests.md").read_text().split("\n", 1)[1].replace("# ", "#### ")
A(sb)

# S9 reproduction
A("# S9. Reproduction\n")
A("Repository: [link to be added]. The protocol (`docs/PROTOCOL.md`), the frozen hashes (`docs/FROZEN.sha256`), "
  "all task files, result files (per-task CSV, run JSON, full logs) and analysis scripts are included.\n")
code("""python src/select_mbppplus.py --check              # rebuild the task files and compare
python src/check_mbppplus_harness.py               # hidden-test program vs EvalPlus checker
PHASE=dev  bash src/run_main.sh                    # 6 development tasks
PHASE=main bash src/run_main.sh                    # 90 tasks, 1,080 runs
python src/analyze_main.py --data mbppplus_main_90 # statistics
python src/charts_main.py results results/analysis # figures""", "bash")
OUT.write_text("\n".join(md), encoding="utf-8")
print("written", OUT)
