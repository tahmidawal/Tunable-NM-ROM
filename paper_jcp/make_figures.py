"""Draw every data figure of the JCP manuscript from the saved result JSONs in data/.

No number is typed here: each plotted value is read from a JSON copied (byte for byte, see
data/SOURCES.json) from an audited report or experiment lane. Output: figs/fig-*.pdf.

Run:  /home/tahmid/Dev/.venv/bin/python paper_jcp/make_figures.py [name ...]
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figs"

# Entity colours (validated categorical set); line styles and markers repeat the encoding.
C_MAIN, C_SPAN, C_POD, C_FOM = "#257de0", "#f47230", "#00b894", "#6a4ce2"
C_WIDTH = {128: "#84b9f3", 256: "#257de0", 512: "#0e3d7e"}       # ordered: light to dark
C_TESTS = {256: "#9dc8f7", 512: "#519ced", 1024: "#1b64be", 2048: "#0e3d7e"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
TEXTWIDTH = 6.3  # drawn at 6.3 in and scaled to the 5.4 in text width (fonts end near 8 pt)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.direction": "out", "ytick.direction": "out",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
    "legend.handlelength": 1.8, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "figure.constrained_layout.use": True,
})


def load(name):
    return json.loads((DATA / name).read_text())


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, fontweight="bold")


def band(ax, t, arr, color, label=None, ls="-", alpha=0.16, lw=1.4):
    """Median over cases (axis 0) with the min-max range of the cases."""
    arr = np.asarray(arr, float)
    ax.fill_between(t, arr.min(0), arr.max(0), color=color, alpha=alpha, lw=0)
    return ax.plot(t, np.median(arr, 0), color=color, ls=ls, lw=lw, label=label)[0]


# ----------------------------------------------------------------------------- Burgers
def bar_labels(ax, bars, fmt="{:.2f}", dy=3):
    for r in bars:
        h = r.get_height()
        ax.annotate(fmt.format(h), (r.get_x() + r.get_width() / 2, h), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)


def fig_burgers_tests():
    """One message: more tests lower the drift and the median error; the largest error stays at the projection error."""
    d = load("burgers-tests-full6.json")
    Ms = [256, 512, 1024, 2048]
    agg = d["aggregate"]
    fig, ax = plt.subplots(figsize=(0.62 * TEXTWIDTH, 2.7))
    x = np.arange(len(Ms))
    series = [("maximum_error_worst", "largest case error", INK, "s", "-"),
              ("maximum_error_median", "median case error", C_MAIN, "o", "-"),
              ("evolution_distance_worst", "largest in-space drift", C_SPAN, "^", "--")]
    for key, lab, col, mk, ls in series:
        y = [100 * agg[str(M)][key] for M in Ms]
        ax.plot(x, y, color=col, marker=mk, ls=ls)
        dy = {"maximum_error_median": 7, "evolution_distance_worst": -7}.get(key, 0)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(8, dy), textcoords="offset points", va="center", color=col, fontsize=8.5)
    ax.set_xticks(x, [str(M) for M in Ms]); ax.set_xlabel("number of tests $M$"); ax.set_ylabel("error (%)")
    ax.set_ylim(0, 5); ax.set_xlim(-0.2, 3.2)
    save(fig, "fig-burgers-tests")


def fig_burgers_width():
    """(a) largest error by width, tests fixed or enriched; (b) the held-out cases; (c) one case where widening hurts."""
    w = load("burgers-width-final.json")
    floors = load("burgers-width-w00-raw.json")["aggregates"]
    fresh = load("burgers-fresh-width.json")
    t = np.array(load("burgers-width-plotted.json")["times"])
    agg = w["aggregates"]
    R = [128, 256, 512]
    enr = {128: 2048, 256: 4096, 512: 8192}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.6), width_ratios=[1.25, 0.85, 1.0])
    x = np.arange(3); wd = 0.36
    fixed = [100 * agg[f"R{r}-M2048"]["maximum_error_worst"] for r in R]
    enriched = [100 * agg[f"R{r}-M{enr[r]}"]["maximum_error_worst"] for r in R]
    b1 = a.bar(x - wd / 2, fixed, wd, color=C_SPAN, label="tests fixed ($M=2048$)")
    b2 = a.bar(x + wd / 2, enriched, wd, color=C_WIDTH[512], label="tests enriched ($M=16R'$)")
    for i, r in enumerate(R):
        f = 100 * floors[str(r)]["worst_all_times"]
        a.plot([i - wd, i + wd], [f, f], color=INK, lw=1.2, ls=":", label="projection error" if i == 0 else None)
    bar_labels(a, list(b1)[1:] + list(b2))
    a.set_xticks(x, [str(r) for r in R]); a.set_xlabel("width $R'$"); a.set_ylabel("largest case error (%)")
    a.set_ylim(0, 4.9); a.grid(axis="x", visible=False); panel(a, "a")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper left", ncols=3, fontsize=8, columnspacing=1.0)
    lo = fresh["arms"]["R128-M2048"]["cases"]; hi = fresh["arms"]["R512-M8192"]["cases"]
    for p_, q_ in zip(lo, hi):
        b.plot([0, 1], [100 * p_["max_error"], 100 * q_["max_error"]], color=MUTED, lw=0.8, zorder=1)
    b.scatter(np.zeros(len(lo)), [100 * p_["max_error"] for p_ in lo], color=C_SPAN, s=24, zorder=2, edgecolor="white", linewidth=0.6)
    b.scatter(np.ones(len(hi)), [100 * q_["max_error"] for q_ in hi], color=C_WIDTH[512], s=24, zorder=2, marker="s",
              edgecolor="white", linewidth=0.6)
    b.set_yscale("log"); b.set_xlim(-0.45, 1.45); b.set_xticks([0, 1], ["$R'=128$\n$M=2048$", "$R'=512$\n$M=8192$"])
    b.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"]); b.minorticks_off()
    b.set_ylabel("case error (%), held-out"); b.grid(axis="x", visible=False); panel(b, "b")
    reg = load("burgers-width-counterexamples.json")
    ce = max((x_ for x_ in reg["comparisons"] if x_["comparison_kind"] == "common_M_width_change"),
             key=lambda x_: x_["maximum_increase"])
    i = ce["case"]
    assert (ce["previous_R"], ce["R"], ce["M"]) == (256, 512, 2048)
    for r, ls, col in ((256, "--", C_SPAN), (512, "-", C_WIDTH[512])):
        c.plot(t, 100 * np.array(w["cases"][f"R{r}-case{i}"]["arms"]["2048"]["error"]), color=col, ls=ls, label=f"$R'={r}$")
    c.set_xlabel("time $t$"); c.set_ylabel("field error (%), $M=2048$"); c.set_xlim(0, 0.1); c.set_ylim(bottom=0)
    c.legend(loc="upper right"); panel(c, "c")
    save(fig, "fig-burgers-width")


def fig_burgers_derivatives():
    """Largest error of the field and of three discrete operators applied to it, for the widest setting."""
    d = load("burgers-derivative-summary.json")["derivative_case_maxima"]["R512-M8192"]
    rows = [("error", "field"), ("upwind_advection_error", "advection\nterm"), ("gradient_error", "gradient"),
            ("laplacian_error", "Laplacian")]
    fig, ax = plt.subplots(figsize=(0.62 * TEXTWIDTH, 2.6))
    x = np.arange(len(rows)); wd = 0.36
    med = [d[k]["median_percent"] for k, _ in rows]; wor = [d[k]["worst_percent"] for k, _ in rows]
    b1 = ax.bar(x - wd / 2, med, wd, color=C_WIDTH[128], label="median case")
    b2 = ax.bar(x + wd / 2, wor, wd, color=C_WIDTH[512], label="largest case")
    for r_ in list(b1) + list(b2):
        h = r_.get_height()
        ax.annotate(f"{h:.2g}" if h < 10 else f"{h:.0f}", (r_.get_x() + r_.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(0.05, 900); ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"]); ax.minorticks_off()
    ax.set_xticks(x, [l for _, l in rows]); ax.set_ylabel("error (%)"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "fig-burgers-derivatives")


def fig_quadrature():
    q = load("quad-ladders-per-case.json")
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6))
    spec = [(axs[0], "burgers", "2D", 1024, [("fibonacci", "lattice", C_MAIN, "o", "-"),
                                             ("gauss", "Gauss--Legendre", C_SPAN, "s", "--")], "a"),
            (axs[1], "burgers", "3D", 128, [("lattice", "lattice", C_MAIN, "o", "-"),
                                            ("gauss", "Gauss--Legendre", C_SPAN, "s", "--")], "b")]
    for ax, pde, dim, mesh, fams, letter in spec:
        p = next(x for x in q if x["pde"] == pde and x["dim"] == dim and x["mesh"] == mesh)
        ax.axhspan(0.95 * p["ref"]["W"], 1.05 * p["ref"]["W"], color=GRID, lw=0)
        for key, lab, col, mk, ls in fams:
            f = next(x for x in p["families"] if x["key"] == key)
            ax.plot(f["m"], f["W"], color=col, marker=mk, ls=ls, label=lab.replace("--", "–"), ms=3.5)
            i = f["m"].index(f["mstar"])
            ax.scatter([f["m"][i]], [f["W"][i]], s=70, facecolor="none", edgecolor=col, linewidth=1.0, zorder=4)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of points $m$")
        ax.set_title(f"Burgers {dim}, ${mesh}^{dim[0]}$", loc="left"); panel(ax, letter)
        if letter == "a":
            ax.legend(loc="upper right")
    axs[0].set_ylabel("largest case error (%)")
    axs[0].set_yticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"]); axs[0].minorticks_off()
    axs[1].set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"]); axs[1].minorticks_off()
    save(fig, "fig-quadrature")


# ------------------------------------------------------------------------- benchmarks
def fig_bench_tunability():
    """Error against online time on three original benchmarks, along the width of the model."""
    t = load("bench-tunability.json")
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.7))
    titles = {"poisson": "Poisson 2D, $1024^2$", "heat": "Heat 2D, $1024^2$", "burgers": "Burgers 2D, $1024^2$",
              "ns": "Navier--Stokes 3D, $96^3$".replace("--", "–")}
    for ax, key, letter in zip(axs.ravel(), ("poisson", "heat", "burgers"), "abc"):
        d = t[key]
        fom = np.array([[q[0], q[1]] for q in d["fom"]])
        ax.scatter(fom[:, 0], fom[:, 1], s=22, marker="D", color=MUTED, edgecolor="white", linewidth=0.4,
                   label="named solver", zorder=2)
        if "spec" in d:
            sp = np.array([[q[0], q[1]] for q in d["spec"]])
            ax.scatter(sp[:, 0], sp[:, 1], s=20, marker="v", color=C_FOM, edgecolor="white", linewidth=0.4,
                       label="transform / spectral", zorder=2)
        pts = np.array([[q[1], q[2]] for q in d["span"]])
        ax.plot(pts[:, 0], pts[:, 1], color=C_SPAN, marker="s", ls="-", label="model, by width", zorder=3)
        if "spec_exact" in d:
            ax.axvline(d["spec_exact"][0], color=C_FOM, lw=1.0, ls=":")
            ax.text(d["spec_exact"][0], 0.04, " exact transform", color=C_FOM, fontsize=7.5, rotation=90,
                    va="bottom", ha="left", transform=ax.get_xaxis_transform())
        n_unst = len(d.get("fom_unstable", []))
        if n_unst:
            ax.text(0.98, 0.96, f"{n_unst} unstable solver settings\nnot shown", transform=ax.transAxes, fontsize=7.5,
                    color=MUTED, ha="right", va="top")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(titles[key], loc="left"); panel(ax, letter)
    fig.supxlabel("online time per query (ms)", fontsize=plt.rcParams["axes.labelsize"])
    axs[0].set_ylabel("largest case error (%)")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4, columnspacing=1.2, handletextpad=0.3)
    save(fig, "fig-bench-tunability")


def fig_mesh():
    """The reduced solve against the mesh (Burgers 2D): flat solve time and iteration count."""
    sc = load("quad-mesh-scaling.json")["timing"]["h_cost_n"]
    its = load("mesh-iterations.json")["runs"]
    fig, (c, d) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6))
    meshes = [256, 1024, 4096]; xb = np.arange(3)
    for R, col, mk, ls in ((384, C_WIDTH[512], "D", "-"), (256, C_WIDTH[256], "s", "--"), (128, C_WIDTH[128], "o", ":")):
        t_ = sc[f"R{R}|BE|frozen"]["descriptive_seconds"]["t_evolve"]
        c.plot(xb, [1e3 * t_[str(m)] for m in meshes], color=col, marker=mk, ls=ls, label=f"width {R}")
    c.set_xticks(xb, [f"${m}^2$" for m in meshes]); c.set_ylim(0, 125); c.set_ylabel("reduced solve (ms)"); c.set_xlabel("mesh")
    c.set_title("Burgers: solve time", loc="left")
    c.legend(loc="upper center", ncols=3, fontsize=7.5, columnspacing=0.8, handlelength=1.5); panel(c, "a")
    for R, col, mk, ls in ((384, C_WIDTH[512], "D", "-"), (256, C_WIDTH[256], "s", "--"), (128, C_WIDTH[128], "o", ":")):
        arr = np.array([next(r for r in its if r["mesh"] == m and r["R"] == R and r["scheme"] == "BE")["iterations_per_query"]
                        for m in meshes], float)
        med = np.median(arr, 1)
        d.errorbar(xb + (R - 256) / 128 * 0.08, med, yerr=[med - arr.min(1), arr.max(1) - med], color=col, marker=mk, ls=ls,
                   capsize=2.5, elinewidth=1.0)
    d.set_xticks(xb, [f"${m}^2$" for m in meshes]); d.set_ylim(0, 65); d.set_ylabel("iterations per query"); d.set_xlabel("mesh")
    d.set_title("Burgers: iterations", loc="left"); panel(d, "b")
    save(fig, "fig-mesh")


FIGURES = {f.__name__[4:].replace("_", "-"): f for f in
           [fig_bench_tunability, fig_mesh, fig_quadrature,
            fig_burgers_tests, fig_burgers_width, fig_burgers_derivatives]}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        FIGURES[n]()
