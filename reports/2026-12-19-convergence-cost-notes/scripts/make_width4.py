"""Slide 4 v2: error vs bank width, four separate panels (Burgers 2D, 3D, NS 2D vortex pair, NS 3D).
Burgers 2D width 512 omitted (needs tuning, user 2026-12-18); shear layer and Vlasov removed.
Sources as in make_plots3.py."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
INK, SUB, GRID = "#1C2230", "#4A5160", "#E4DFD5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 21, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})
P = [
    ("Burgers 2D", "#2B63A8", "o", [128, 256, 384], [0.414, 0.091, 0.034], [0.03, 0.1, 0.3]),
    ("Burgers 3D", "#C8702A", "s", [256, 512, 768, 1024], [0.566, 0.167, 0.0878, 0.0677], [0.1, 0.2, 0.5]),
    ("Navier–Stokes 2D", "#2E8B6E", "^", [32, 64, 96, 128], [0.078041, 0.014723, 0.010505, 0.010547],
     [0.01, 0.03, 0.1]),
    ("Navier–Stokes 3D", "#7A4FA3", "D", [48, 56, 64], [0.15011, 0.11206, 0.10442], [0.1, 0.12, 0.15]),
]
fig, axes = plt.subplots(1, 4, figsize=(16, 6.6), dpi=160)
for ax, (name, col, mk, w, e, yt) in zip(axes, P):
    ax.plot(w, e, color=col, lw=3.2, marker=mk, ms=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=1)
    xt = [256, 512, 1024] if name == "Burgers 3D" else w
    ax.set_xticks(xt)
    ax.set_xticklabels([str(t) for t in xt])
    ax.set_title(name)
    ax.set_xlabel("bank width R′")
    lo, hi = min(e) / 1.4, max(e) * 1.4
    ax.set_ylim(lo, hi)
    ax.set_yticks([t for t in yt if lo <= t <= hi])
    ax.set_yticklabels([f"{t:g}%" for t in yt if lo <= t <= hi])
axes[0].set_ylabel("median error (%)")
fig.tight_layout()
fig.savefig(f"{OUT}/width-4.png", facecolor="white")
print("ok")
