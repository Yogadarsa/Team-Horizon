"""Figures of the main experiment (90 MBPP+ tasks). Usage: python src/charts_main.py results results/analysis"""
import csv, glob, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
RES, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})
MODELS = ["Qwen", "DeepSeek", "Seed-Coder"]
KEY = {"Qwen": "Qwen", "DeepSeek": "deepseek", "Seed-Coder": "Seed"}
COL = {"Qwen": "#257de0", "DeepSeek": "#f47230", "Seed-Coder": "#00b894"}
STRAT = ["A", "B", "C1", "C2"]
PRE = {"A": "oneshot_", "B": "feedback_r5_", "C1": "agent_c1_", "C2": "agent_c2_"}
Z = 1.959964
def wilson(k, n):
    p = k / n; c = (p + Z*Z/(2*n)) / (1 + Z*Z/n); h = Z*((p*(1-p)/n + Z*Z/(4*n*n))**0.5) / (1 + Z*Z/n)
    return c - h, c + h
S, T = {}, {}
for m in MODELS:
    S[m], T[m] = [], []
    for s in STRAT:
        f = [x for x in glob.glob(f"{RES}/{PRE[s]}*mbppplus_main_90.csv") if KEY[m] in x][0]
        rows = list(csv.DictReader(open(f)))
        S[m].append(sum(int(r["solved"]) for r in rows))
        # all tokens (input + output) of all 90 runs, failed runs included, divided by the solved tasks
        T[m].append(sum(float(r["input_tokens"]) + float(r["output_tokens"]) for r in rows) / S[m][-1])
N = 90
fig, ax = plt.subplots(figsize=(6.3, 3.3), dpi=300)
w = 0.26
for k, m in enumerate(MODELS):
    xs = [i + (k - 1) * (w + 0.015) for i in range(4)]
    ys = [100 * v / N for v in S[m]]
    lo = [100 * wilson(v, N)[0] for v in S[m]]; hi = [100 * wilson(v, N)[1] for v in S[m]]
    ax.bar(xs, ys, width=w, color=COL[m], label=m, zorder=3, linewidth=0)
    ax.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]], fmt="none",
                ecolor="#555555", elinewidth=0.8, capsize=2, zorder=4)
    for x, v in zip(xs, S[m]):
        ax.text(x, 3, str(v), ha="center", va="bottom", fontsize=8, color="white", fontweight="bold", zorder=5)
ax.set_xticks(range(4), ["A\none-shot", "B\nfeedback loop", "C1\nagent", "C2\nagent, A's first code"])
ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Solved tasks (%)")
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_main_solved.png")

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.6), dpi=300, sharey=True)
for ax, m in zip(axes, MODELS):
    x, y = T[m], [100 * v / N for v in S[m]]
    ax.plot(x[:2], y[:2], color=COL[m], linewidth=1.2, zorder=2)
    for j in (2, 3): ax.plot([x[1], x[j]], [y[1], y[j]], color=COL[m], linewidth=1.2, linestyle=(0, (3, 2)), zorder=2)
    for j, mk in enumerate(("o", "s", "^", "D")):
        ax.scatter(x[j], y[j], s=38 if mk != "D" else 30, marker=mk, color=COL[m], edgecolor="white", linewidth=1.0,
                   zorder=3 + (j == 3))
    order = sorted(range(2, 4), key=lambda j: y[j])
    offs = {0: (-2, 7), 1: (4, 7), order[0]: (0, -14), order[1]: (0, 7)}
    for j, s in enumerate(STRAT):
        ax.annotate(s, (x[j], y[j]), textcoords="offset points", xytext=offs[j], ha="center", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(180, 7000)
    ax.xaxis.set_major_locator(FixedLocator([300, 1000, 3000])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["300", "1k", "3k"])
    ax.set_title(m, fontsize=10, color="#191919"); ax.set_ylim(50, 85)
    ax.grid(color="#eeeeee", linewidth=0.6, zorder=0)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("Solved tasks (%)")
axes[1].set_xlabel("Total tokens per solved task (input + output, log scale)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_main_cost.png")
print(S, {m: [round(t) for t in T[m]] for m in MODELS})
