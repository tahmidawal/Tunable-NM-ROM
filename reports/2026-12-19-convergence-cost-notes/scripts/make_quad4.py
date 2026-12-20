"""Slide 5 v2: quadrature error vs quadrature points as % of a full grid, one panel per case.
Full grid = the grid the standard solver needs to reach our model's median error
(cost-split REPORT, 'Cheapest classical run ... meeting the ROM median error'):
Burgers 2D 256^2, NS 2D vortex pair 256^2, NS 3D family B 128^3, Vlasov 32^4.
Quadrature data as in make_plots3.py."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
INK, SUB, GRID = "#1C2230", "#4A5160", "#E4DFD5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 20, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})
P = [
    ("Burgers 2D", "full grid 256² = 65,536", 256 ** 2,
     [("width 384", "#2B63A8", "o", [48 ** 2, 64 ** 2, 96 ** 2, 128 ** 2, 160 ** 2],
       [5.5e-05, 1.1e-05, 1.6e-06, 9.5e-07, 3.7e-07], 100)]),
    ("Navier–Stokes 2D", "full grid 256² = 65,536", 256 ** 2,
     [("width 32", "#2E8B6E", "^", [o * o for o in (20, 24, 28, 32, 36, 48, 64)],
       [4.57e-03, 9.98e-04, 4.18e-04, 1.39e-04, 3.07e-05, 2.42e-06, 1.89e-10], 100)]),
    ("Navier–Stokes 3D", "full grid 128³ = 2.1M", 128 ** 3,
     [("width 128", "#7A4FA3", "D", [8000, 13824, 21952, 32768, 64000, 110592, 175616],
       [0.0581, 0.0309, 0.00997, 0.00494, 0.00099, 0.000131, 8.97e-06], 100)]),
    ("Vlasov 4D", "full grid 32⁴ = 1.05M", 32 ** 4,
     [("Landau", "#B23A48", "o", [451584, 802816, 1254400, 1806336], [0.19089, 0.019079, 0.0030862, 0.00057383], 1),
      ("two-stream", "#5B6770", "s", [451584, 802816, 1254400, 1806336],
       [0.024306, 0.0021204, 0.00016405, 1.0543e-05], 1)]),
]


def sup(t):
    import math
    k = int(round(math.log10(t)))
    return f"{t:g}%" if -2 <= k <= 2 else f"$10^{{{k}}}$%"


fig, axes = plt.subplots(1, 4, figsize=(16, 6.6), dpi=160)
for ax, (name, sub, n, series) in zip(axes, P):
    for lab, col, mk, m, d, sc in series:
        ax.plot([100 * v / n for v in m], [x * sc for x in d], color=col, lw=3.2, marker=mk, ms=10, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.set_title(name, pad=34)
    ax.text(0.0, 1.03, sub, transform=ax.transAxes, color=SUB, fontsize=15, va="bottom")
    xt = [0.5, 1, 2, 5, 10, 20, 50, 100]
    lo, hi = ax.get_xlim()
    v = [t for t in xt if lo <= t <= hi]
    ax.set_xticks(v)
    ax.set_xticklabels([f"{t:g}%" for t in v])
    lo, hi = ax.get_ylim()
    yt = [10.0 ** k for k in range(-9, 2)]
    v = [t for t in yt if lo <= t <= hi]
    if len(v) > 4:
        v = v[::2]
    ax.set_yticks(v)
    ax.set_yticklabels([sup(t) for t in v])
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=15, loc="lower left")
axes[0].set_ylabel("quadrature error (%)")
fig.supxlabel("quadrature points as % of the full grid", fontsize=18, color=INK)
fig.tight_layout(w_pad=2.5)
fig.savefig(f"{OUT}/quad-4.png", facecolor="white")
print("ok")
