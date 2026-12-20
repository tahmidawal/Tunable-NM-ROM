"""Slide figures v3: error vs bank width (all problems) and quadrature convergence (all problems).

Numbers copied from the lane reports on exp/2026-12-18-conv-consolidated and the 2026-12-18 lanes:
- Burgers 2D/3D width floors: conv-complexity REPORT.md Q4 (median floor, Galerkin-BDF2, tight).
- NS 2D vortex pair widths: doc chart 'lane fit files 2026-12-17' (conv-ns2d v2 fits).
- NS 2D double shear: conv-ns2d REPORT.md Q2 (learned bank, GAL, finest side) and the
  2026-12-18-ns2d-width lane (training-data POD bank).
- NS 3D widths: doc chart 'lane fit files 2026-12-17' (conv-ns3d fits).
- Vlasov widths: doc chart (vlasov4d fits).
- Quadrature: conv-complexity Q6 (R384), conv-ns2d REPORT-v1 Q6 (width 32, A1),
  conv-ns3d REPORT Q6 (A2), vlasov4d REPORT Q6 (A2, post-data). Distance to the finest rule.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
INK, SUB, GRID = "#1C2230", "#4A5160", "#E4DFD5"
C = {"b2": "#2B63A8", "b3": "#C8702A", "n2": "#2E8B6E", "n3": "#7A4FA3", "vl": "#B23A48", "vt": "#5B6770"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 21, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def ticks(ax, xs, ys, yfmt=lambda t: f"{t:g}%"):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{t:g}" for t in xs])
    lo, hi = ax.get_ylim()
    v = [t for t in ys if lo <= t <= hi]
    ax.set_yticks(v)
    ax.set_yticklabels([yfmt(t) for t in v])


# ---------- width ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=160, gridspec_kw={"width_ratios": [1.6, 1]})
a.plot([128, 256, 384, 512], [0.414, 0.091, 0.034, 0.0564], color=C["b2"], lw=3, marker="o", ms=9, label="Burgers 2D")
a.plot([256, 512, 768, 1024], [0.566, 0.167, 0.0878, 0.0677], color=C["b3"], lw=3, marker="s", ms=9, label="Burgers 3D")
a.plot([32, 64, 96, 128], [0.078041, 0.014723, 0.010505, 0.010547], color=C["n2"], lw=3, marker="^", ms=10,
       label="Navier–Stokes 2D, vortex pair")
a.plot([32, 64, 96, 128], [0.13508, 0.17761, 0.24011, 0.28676], color=C["n2"], lw=3, ls="--", marker="v", ms=10,
       mfc="white", mew=2, label="Navier–Stokes 2D, shear layer (learned bank)")
a.plot([32, 64, 96, 128], [0.0207, 0.0113, 0.0114, 0.0117], color=C["n2"], lw=2.5, ls=":", marker="v", ms=9,
       label="Navier–Stokes 2D, shear layer (POD bank)")
a.plot([48, 56, 64], [0.15011, 0.11206, 0.10442], color=C["n3"], lw=3, marker="D", ms=9, label="Navier–Stokes 3D")
a.set_title("Burgers and Navier–Stokes")
a.set_xlabel("bank width R′")
a.set_ylabel("median error (%)")
ticks(a, [32, 64, 128, 256, 512, 1024], [0.01, 0.03, 0.1, 0.3, 1])
fig.legend(*a.get_legend_handles_labels(), loc="upper left", ncol=3, frameon=False, fontsize=14.5,
           bbox_to_anchor=(0.01, 1.0), columnspacing=1.2)

b.plot([8, 16, 24, 32, 40], [39.7588, 0.2161, 0.1957, 0.2263, 0.2355], color=C["vl"], lw=3, marker="o", ms=9,
       label="Landau damping")
b.plot([8, 16, 24, 32, 40], [4.1349, 0.0855, 0.1996, 0.2278, 0.1488], color=C["vt"], lw=3, marker="s", ms=9,
       label="two-stream")
b.set_title("Vlasov–Poisson 4D")
b.set_xlabel("bank width R′")
ticks(b, [8, 16, 24, 32, 40], [0.1, 0.3, 1, 3, 10, 30])
b.legend(loc="upper right", frameon=False, fontsize=15)
fig.tight_layout(rect=(0, 0, 1, 0.87))
fig.savefig(f"{OUT}/width-all.png", facecolor="white")

# ---------- quadrature ----------
fig, ax = plt.subplots(figsize=(16, 6.6), dpi=160)
q = [
    ("Burgers 2D (width 384)", C["b2"], "o", [48 ** 2, 64 ** 2, 96 ** 2, 128 ** 2, 160 ** 2],
     [5.5e-05, 1.1e-05, 1.6e-06, 9.5e-07, 3.7e-07], 100, "−2.0"),
    ("Navier–Stokes 2D (width 32)", C["n2"], "^", [o * o for o in (20, 24, 28, 32, 36, 48, 64)],
     [4.57e-03, 9.98e-04, 4.18e-04, 1.39e-04, 3.07e-05, 2.42e-06, 1.89e-10], 100, "−6.7"),
    ("Navier–Stokes 3D (width 128)", C["n3"], "D", [8000, 13824, 21952, 32768, 64000, 110592, 175616],
     [0.0581, 0.0309, 0.00997, 0.00494, 0.00099, 0.000131, 8.97e-06], 100, "−2.7"),
    ("Vlasov 4D, Landau (width 40)", C["vl"], "o", [451584, 802816, 1254400, 1806336],
     [0.19089, 0.019079, 0.0030862, 0.00057383], 1, "−4.2"),
    ("Vlasov 4D, two-stream (width 40)", C["vt"], "s", [451584, 802816, 1254400, 1806336],
     [0.024306, 0.0021204, 0.00016405, 1.0543e-05], 1, "−5.5"),
]
for name, col, mk, m, d, scale, slope in q:
    ax.plot(m, [v * scale for v in d], color=col, lw=3, marker=mk, ms=9, label=f"{name}: slope {slope}")
ax.set_xlabel("number of quadrature points m")
ax.set_ylabel("change vs finest rule (%)")
import math
ticks(ax, [1e3, 1e4, 1e5, 1e6], [1e-8, 1e-6, 1e-4, 1e-2, 1],
      yfmt=lambda t: "1%" if t == 1 else f"$10^{{{int(round(math.log10(t)))}}}$%")
ax.set_xticklabels(["1k", "10k", "100k", "1M"])
fig.legend(*ax.get_legend_handles_labels(), loc="center right", frameon=False, fontsize=15,
           title="fitted slope of the change vs m", title_fontsize=15, alignment="left", labelspacing=0.9)
fig.tight_layout(rect=(0, 0, 0.6, 1))
fig.savefig(f"{OUT}/quadrature-all.png", facecolor="white")
print("ok")
