"""Slide 5 v3: the model's solve error (vs reference solution) against quadrature points as % of a full grid.
Burgers 2D: conv-complexity checks/scores-c2oR{256,384,512}-2d_e0.json, quadrature-panel keys
  (LSPG-CN, dt0/4, tight), ST 'worst' = largest error over the output times vs the E0 reference;
  median over the 38 cases. m = q^2. Full grid 256^2.
Vlasov 4D: vlasov4d REPORT.md Q6 'error' columns (A1 b<=96, A2 b>=96; R'=40, 512 tight steps),
  median peak error vs the reference solver, relative to the perturbation. m = 49 b^2. Full grid 32^4.
Landau b=24 diverged on every case (omitted).
NS 2D / NS 3D quadrature panels recorded only the change vs the finest rule, not the error."""
import json, statistics as st, collections, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
CC = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-conv-consolidated/experiments/conv-complexity/checks"
INK, SUB, GRID = "#1C2230", "#4A5160", "#E4DFD5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 20, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def burgers(R):
    d = json.load(open(f"{CC}/scores-c2o{R}-2d_e0.json"))["scores"]
    g = collections.defaultdict(list)
    for k, v in d.items():
        if "rule=gauss" in k:
            g[int(k.split("rule=gauss")[1].split("|")[0])].append(v["ST"]["worst"])
    qs = sorted(g)
    return [100 * q * q / 256 ** 2 for q in qs], [100 * st.median(g[q]) for q in qs]


def pct_ticks(ax, xt):
    lo, hi = ax.get_xlim()
    v = [t for t in xt if lo <= t <= hi]
    ax.set_xticks(v)
    ax.set_xticklabels([f"{t:g}%" for t in v])


def y_ticks(ax, yt):
    lo, hi = ax.get_ylim()
    v = [t for t in yt if lo <= t <= hi]
    ax.set_yticks(v)
    ax.set_yticklabels([f"{t:g}%" for t in v])


fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), dpi=160)
ax = axes[0]
for R, col, mk in [("R256", "#9DB8DC", "s"), ("R384", "#2B63A8", "o"), ("R512", "#1B3F6E", "D")]:
    x, y = burgers(R)
    ax.plot(x, y, color=col, lw=3, marker=mk, ms=9, label=f"width {R[1:]}")
ax.set_title("Burgers 2D", pad=34)
ax.text(0, 1.03, "full grid 256² = 65,536", transform=ax.transAxes, color=SUB, fontsize=15, va="bottom")
ax.legend(frameon=False, fontsize=15, loc="lower right", bbox_to_anchor=(1.0, 0.1))

b = [32, 40, 48, 64, 80, 96, 128, 160, 192, 224]
L = [3.2356, 0.68147, 0.48408, 0.56545, 0.4843, 0.26524, 0.16996, 0.17321, 0.17346, 0.17352]
bt = [24] + b
T = [66.055, 0.29346, 0.24317, 0.30605, 0.22159, 0.1344, 0.15626, 0.14572, 0.14678, 0.14673, 0.14672]
for ax, name, bb, e, col, mk in [(axes[1], "Vlasov 4D, Landau", b, L, "#B23A48", "o"),
                                 (axes[2], "Vlasov 4D, two-stream", bt, T, "#5B6770", "s")]:
    ax.plot([100 * 49 * x * x / 32 ** 4 for x in bb], e, color=col, lw=3, marker=mk, ms=9)
    ax.set_title(name, pad=34)
    ax.text(0, 1.03, "full grid 32⁴ = 1.05M", transform=ax.transAxes, color=SUB, fontsize=15, va="bottom")

for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=1)
    pct_ticks(ax, [3, 10, 30, 100])
    y_ticks(ax, [0.035, 0.05, 0.07, 0.09] if ax is axes[0] else [0.1, 0.2, 0.3, 0.5, 1, 3, 10, 30, 100])
axes[0].set_ylabel("solve error (%)")
fig.supxlabel("quadrature points as % of the full grid", fontsize=18, color=INK)
fig.tight_layout(w_pad=3)
fig.savefig(f"{OUT}/quad-err.png", facecolor="white")
print("ok")
