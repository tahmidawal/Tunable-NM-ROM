"""Slide figures v2: one axes per quantity, all four problems together.

(1) stages.png: our model's solve time and decode time vs total grid points n = L^d.
(2) total.png: our model's complete time vs the standard solver's complete run, same axes.
Data: cost-split lane figures/*.json (exp/2026-12-18-cost-split @50230fd84f), 'total' and the
named classical curves as timed there (median per query, ms).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COST = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/figures"
OUT = sys.argv[1]
INK, SUB, GRID = "#1C2230", "#4A5160", "#E4DFD5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 21, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})

# problem, file, panel tag, dimension, standard solver key, standard solver label, colour, marker
P = [
    ("Burgers 2D", "burgers2d", "b2", 2, "CC", "FD + Crank–Nicolson (CC)", "#2B63A8", "o"),
    ("Burgers 3D", "burgers3d", "b3", 3, "CC", "FD + Crank–Nicolson (CC)", "#C8702A", "s"),
    ("Navier–Stokes 2D", "ns2d", "easy", 2, "CNAB2", "Fourier spectral (CN/AB2)", "#2E8B6E", "^"),
    ("Navier–Stokes 3D", "ns3d", "hard", 3, "FD-FFT", "FD + FFT pressure solve", "#7A4FA3", "D"),
]


def curves(fname, tag):
    for p in json.load(open(f"{COST}/{fname}.json")):
        if p["tag"] == tag:
            return p["curves"]
    raise KeyError(tag)


def series(c, key, d):
    return [s ** d for s in c[key]["sides"]], [t * 1e3 for t in c[key]["seconds"]]


def style(ax, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.minorticks_off()
    ax.set_xlabel("total grid points n (log scale)")
    ax.set_ylabel(ylabel)
    xt = [1e5, 1e6, 1e7, 1e8]
    ax.set_xticks(xt)
    ax.set_xticklabels(["100k", "1M", "10M", "100M"])


def yt(ax, vals):
    lo, hi = ax.get_ylim()
    v = [t for t in vals if lo <= t <= hi]
    ax.set_yticks(v)
    ax.set_yticklabels([f"{t:g}" for t in v])


# ---------- (1) solve and decode ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=160, sharey=True)
for name, f, tag, d, *_rest, col, mk in P:
    c = curves(f, tag)
    x, y = series(c, "solve", d)
    a1.plot(x, y, color=col, lw=3, marker=mk, ms=9, label=name)
    x, y = series(c, "decode", d)
    a2.plot(x, y, color=col, lw=3, marker=mk, ms=9, label=name)
style(a1, "time per run (ms)")
style(a2, "")
a1.set_title("Our solve: flat")
a2.set_title("Our decode: grows with the grid")
yt(a1, [0.1, 1, 10, 100])
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=18, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(f"{OUT}/stages.png", facecolor="white")

# ---------- (2) complete time, ours vs standard ----------
fig, ax = plt.subplots(figsize=(16, 6.6), dpi=160)
for name, f, tag, d, std, std_label, col, mk in P:
    c = curves(f, tag)
    x, y = series(c, "total", d)
    ax.plot(x, y, color=col, lw=3.2, marker=mk, ms=9, label=f"{name}: ours")
    x, y = series(c, std, d)
    ax.plot(x, y, color=col, lw=2.6, ls="--", marker=mk, ms=8, mfc="white", mew=2,
            label=f"{name}: {std_label}")
style(ax, "complete time per run (ms)")
yt(ax, [10, 100, 1000, 10000])
fig.legend(*ax.get_legend_handles_labels(), loc="center right", frameon=False, fontsize=15,
           title="solid = our model\ndashed = standard solver", title_fontsize=15, alignment="left",
           bbox_to_anchor=(1.0, 0.5), labelspacing=0.9)
fig.tight_layout(rect=(0, 0, 0.66, 1))
fig.savefig(f"{OUT}/total.png", facecolor="white")
print("ok")
