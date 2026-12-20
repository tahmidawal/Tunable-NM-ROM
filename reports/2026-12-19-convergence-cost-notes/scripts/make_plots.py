"""Two slide figures: (1) model solve and decode time vs grid, (2) error vs grid.

Timing data: cost-split lane figures/*.json (exp/2026-12-18-cost-split @50230fd84f).
Error data: conv-complexity REPORT.md Q1/Q2, conv-ns2d REPORT-v1.md Q1/Q2,
conv-ns3d REPORT.md Q1/Q2 (consolidated base exp/2026-12-18-conv-consolidated).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COST = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/figures"
OUT = sys.argv[1]

BLUE, ORANGE, GREY, INK, SUB = "#2B63A8", "#C8702A", "#8A8F98", "#1C2230", "#4A5160"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 20, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def yticks(ax, vals, fmt):
    lo, hi = ax.get_ylim()
    v = [t for t in vals if lo <= t <= hi]
    ax.set_yticks(v)
    ax.set_yticklabels([fmt(t) for t in v])


def xticks(ax, vals):
    ax.set_xticks(vals)
    ax.set_xticklabels([str(t) for t in vals])


def curves(fname, tag):
    for p in json.load(open(f"{COST}/{fname}.json")):
        if p["tag"] == tag:
            return p["curves"]
    raise KeyError(tag)


# ---------- figure 1: time vs grid ----------
panels = [
    ("Burgers 2D", "burgers2d", "b2", "CC"),
    ("Burgers 3D", "burgers3d", "b3", "CC"),
    ("Navier–Stokes 2D", "ns2d", "easy", "CNAB2"),
    ("Navier–Stokes 3D", "ns3d", "hard", "FD-FFT"),
]
XT = {"Burgers 2D": [256, 1024, 5120], "Burgers 3D": [64, 128, 384], "Navier–Stokes 2D": [256, 1024, 5120],
      "Navier–Stokes 3D": [32, 128, 320]}
fig, axes = plt.subplots(1, 4, figsize=(16, 6.4), dpi=160)
for ax, (title, f, tag, std) in zip(axes, panels):
    c = curves(f, tag)
    ax.loglog(c[std]["sides"], [s * 1e3 for s in c[std]["seconds"]], "--", color=GREY, lw=2.5, marker="s", ms=6,
              label="standard solver, whole run")
    ax.loglog(c["solve"]["sides"], [s * 1e3 for s in c["solve"]["seconds"]], color=BLUE, lw=3, marker="o", ms=8,
              label="our model: solve")
    ax.loglog(c["decode"]["sides"], [s * 1e3 for s in c["decode"]["seconds"]], color=ORANGE, lw=3, marker="o", ms=8,
              label="our model: decode")
    ax.set_title(title)
    ax.set_xlabel("grid points per side")
    ax.grid(True, which="major", color="#E4DFD5", lw=1)
    ax.minorticks_off()
    xticks(ax, XT[title])
    yticks(ax, [0.1, 1, 10, 100, 1000, 10000], lambda t: f"{t:g}")
axes[0].set_ylabel("time (ms)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=18, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{OUT}/time-vs-grid.png", facecolor="white")

# ---------- figure 2: error vs grid ----------
conv = [
    dict(title="Burgers 2D",
         std=([32, 64, 128, 256, 512, 1024, 2048, 4096],
              [0.007327, 0.002048, 0.000613, 0.000272, 0.000239, 0.000234, 0.000233, 0.000232]),
         std_label="standard solver (fixed time step)", order="solver order 1.99\n(Δt shrinking with h)", xt=[32, 256, 4096],
         model=([256, 1024, 4096], [0.00201, 0.00198, 0.00198])),
    dict(title="Burgers 3D",
         std=([64, 128, 256, 384], [0.00491, 0.00422, 0.00406, 0.00403]),
         std_label="standard solver (fixed time step)", order="solver order 2.00\n(Δt shrinking with h)", xt=[64, 128, 384], yt=[0.35, 0.4, 0.45],
         model=([64, 128, 256, 384], [0.00335, 0.00329, 0.00327, 0.00327])),
    dict(title="Navier–Stokes 2D",
         std=([16, 32, 64, 128], [7.03e-02, 1.87e-02, 4.71e-03, 1.18e-03]),
         std_label="standard solver", order="solver order 2.00", xt=[16, 64, 512],
         model=([64, 128, 256, 512], [0.017272, 0.017272, 0.017272, 0.017272])),
    dict(title="Navier–Stokes 3D",
         std=([32, 48, 64, 96], [0.217, 0.101, 0.0564, 0.0244]),
         std_label="standard solver", order="solver order 1.99", xt=[32, 64, 128, 256],
         model=([32, 64, 128, 256], [0.00579, 0.00646, 0.00646, 0.00646])),
]
fig, axes = plt.subplots(1, 4, figsize=(16, 6.4), dpi=160)
for ax, d in zip(axes, conv):
    xs, ys = d["std"]
    ax.loglog(xs, [y * 100 for y in ys], "--", color=GREY, lw=2.5, marker="s", ms=7, label="standard solver")
    mx, my = d["model"]
    ax.loglog(mx, [y * 100 for y in my], color=BLUE, lw=3, marker="o", ms=9, label="our model")
    ax.set_title(d["title"])
    ax.set_xlabel("grid points per side")
    ax.grid(True, which="major", color="#E4DFD5", lw=1)
    ax.minorticks_off()
    xticks(ax, d["xt"])
    yticks(ax, d.get("yt", [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]), lambda t: f"{t:g}%")
    ax.text(0.97, 0.97, d["order"], transform=ax.transAxes, color=SUB, fontsize=16, ha="right", va="top")
axes[0].set_ylabel("error (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=18, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(f"{OUT}/error-vs-grid.png", facecolor="white")
print("ok")
