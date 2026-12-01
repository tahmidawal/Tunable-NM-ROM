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
C_HEAD, C_SPAN, C_POD, C_FOM = "#257de0", "#f47230", "#00b894", "#6a4ce2"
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
def fig_burgers_tests():
    d = load("burgers-tests-full6.json")
    Ms = [256, 512, 1024, 2048]
    cases = sorted(d["cases"], key=int)
    t = np.linspace(0, 0.25, 51)
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45), width_ratios=[1.25, 1])
    for M in (256, 2048):
        err = 100 * np.array([d["cases"][c]["arms"][str(M)]["error"] for c in cases])
        band(a, t, err, C_TESTS[M], f"$M={M}$", ls="-" if M == 2048 else "--")
    floor = 100 * np.array([d["cases"][c]["arms"]["2048"]["projection_error"] for c in cases])
    a.plot(t, np.median(floor, 0), color=INK, ls=":", lw=1.3, label="projection error", zorder=5)
    a.set_yscale("log"); a.set_xlabel("time $t$"); a.set_ylabel("field error (%)")
    a.set_xlim(0, 0.25); a.legend(loc="upper right"); panel(a, "a")

    agg = d["aggregate"]
    x = np.arange(len(Ms))
    series = [("maximum_error_worst", "largest case error", INK, "s", "-"),
              ("maximum_error_median", "median case error", C_TESTS[1024], "o", "-"),
              ("evolution_distance_worst", "largest in-space drift", C_SPAN, "^", "--")]
    for key, lab, col, mk, ls in series:
        b.plot(x, [100 * agg[str(M)][key] for M in Ms], color=col, marker=mk, ls=ls, label=lab)
    b.set_xticks(x, [str(M) for M in Ms]); b.set_xlabel("number of tests $M$")
    b.set_ylabel("error (%)"); b.set_ylim(0, 6.9); b.legend(loc="upper right"); panel(b, "b")
    save(fig, "fig-burgers-tests")


def fig_burgers_width():
    w = load("burgers-width-final.json")
    floors = load("burgers-width-w00-raw.json")["aggregates"]
    fresh = load("burgers-fresh-width.json")
    t = np.array(load("burgers-width-plotted.json")["times"])
    agg = w["aggregates"]
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.5))
    a, b, c, e = axs.ravel()

    # (a) worst-case error against width
    R = [128, 256, 512]
    x = np.arange(3)
    a.plot(x, [100 * agg[f"R{r}-M2048"]["maximum_error_worst"] for r in R], color=C_SPAN, marker="o",
           ls="--", label="tests fixed, $M=2048$")
    enr = {128: 2048, 256: 4096, 512: 8192}
    a.plot(x, [100 * agg[f"R{r}-M{enr[r]}"]["maximum_error_worst"] for r in R], color=C_WIDTH[512],
           marker="s", label="tests enriched, $M=16R'$")
    a.plot(x, [100 * floors[str(r)]["worst_all_times"] for r in R], color=INK, ls=":", marker="D", ms=7,
           markerfacecolor="none", markeredgewidth=1.0, label="projection error", zorder=5)
    a.set_yscale("log"); a.set_xticks(x, [str(r) for r in R]); a.set_xlabel("width $R'$")
    a.set_ylabel("largest case error (%)"); a.legend(loc="upper right"); panel(a, "a")
    a.set_yticks([0.4, 1, 2, 4], ["0.4", "1", "2", "4"]); a.minorticks_off()

    # (b) histories for the three enriched settings
    for r in R:
        arr = 100 * np.array([w["cases"][f"R{r}-case{i}"]["arms"][str(enr[r])]["error"] for i in range(6)])
        band(b, t, arr, C_WIDTH[r], f"$R'={r}$, $M={enr[r]}$", ls={128: ":", 256: "--", 512: "-"}[r])
    b.set_yscale("log"); b.set_xlabel("time $t$"); b.set_ylabel("field error (%)"); b.set_xlim(0, 0.25)
    b.legend(loc="upper right", ncols=1); panel(b, "b")

    # (c) the largest regression at fixed tests
    reg = load("burgers-width-counterexamples.json")
    ce = max((x for x in reg["comparisons"] if x["comparison_kind"] == "common_M_width_change"),
             key=lambda x: x["maximum_increase"])
    i = ce["case"]
    assert (ce["previous_R"], ce["R"], ce["M"]) == (256, 512, 2048)
    for r, ls in ((256, "--"), (512, "-")):
        c.plot(t, 100 * np.array(w["cases"][f"R{r}-case{i}"]["arms"]["2048"]["error"]), color=C_WIDTH[r],
               ls=ls, label=f"$R'={r}$, $M=2048$")
    c.set_xlabel("time $t$"); c.set_ylabel("field error (%)"); c.set_xlim(0, 0.25)
    c.set_ylim(bottom=0); c.legend(loc="upper right"); panel(c, "c")

    # (d) held-out cases, paired
    lo = fresh["arms"]["R128-M2048"]["cases"]; hi = fresh["arms"]["R512-M8192"]["cases"]
    for p, q in zip(lo, hi):
        e.plot([0, 1], [100 * p["max_error"], 100 * q["max_error"]], color=MUTED, lw=0.8, zorder=1)
    e.scatter(np.zeros(len(lo)), [100 * p["max_error"] for p in lo], color=C_WIDTH[128], s=22, zorder=2,
              edgecolor="white", linewidth=0.6)
    e.scatter(np.ones(len(hi)), [100 * q["max_error"] for q in hi], color=C_WIDTH[512], s=22, zorder=2,
              marker="s", edgecolor="white", linewidth=0.6)
    e.set_yscale("log"); e.set_xlim(-0.4, 1.4)
    e.set_xticks([0, 1], ["$R'=128$\n$M=2048$", "$R'=512$\n$M=8192$"])
    e.set_ylabel("case error (%)"); e.grid(axis="x", visible=False); panel(e, "d")
    save(fig, "fig-burgers-width")


def fig_burgers_derivatives():
    d = load("burgers-width-plotted.json")
    t = np.array(d["times"])
    arm = d["arms"]["R512-M8192"]
    fig, ax = plt.subplots(figsize=(0.62 * TEXTWIDTH, 2.6))
    rows = [("error", "field", INK, "-"), ("upwind_advection_error", "advection", C_HEAD, "--"),
            ("gradient_error", "gradient", C_POD, "-."), ("laplacian_error", "Laplacian", C_SPAN, ":")]
    for key, lab, col, ls in rows:
        ln = band(ax, t, 100 * np.array(arm[key]), col, lab, ls=ls)
    ax.axhline(100, color=MUTED, lw=0.6)
    ax.set_yscale("log"); ax.set_xlabel("time $t$"); ax.set_ylabel("normalised error (%)")
    ax.set_xlim(0, 0.25); ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig-burgers-derivatives")


# ----------------------------------------------------------------------- Navier-Stokes
def _dev_runs(rows=584, dt=0.01, gtol="1e-09"):
    d = load("ns-dev-head-p03b.json")
    out = {"head_common": [], "span_common": []}
    for c in d["cases"]:
        for r in c["runs"]:
            if r["arm"] in out and r["rows"] == rows and abs(r["dt"] - dt) < 1e-12 and r["tag"].endswith("g" + gtol):
                out[r["arm"]].append(r)
    assert all(len(v) == len(d["cases"]) for v in out.values())
    return out


def fig_ns_head_span():
    dev = _dev_runs()
    fr = load("ns-fresh-phase-plotted.json")
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.3), width_ratios=[1, 1, 0.95])
    a, b, c = axs
    # (a) development histories
    t = np.arange(21) * 0.01
    for arm, col, lab, ls in (("span_common", C_SPAN, "span, $R=64$", "--"), ("head_common", C_HEAD, "head, $k=8$", "-")):
        arr = 100 * np.array([[m["relative_error"] for m in r["metrics"]] for r in dev[arm]])
        band(a, t, arr, col, lab, ls=ls)
    a.set_title("development, 16 cases", loc="left"); a.set_xlabel("time $t$"); a.set_ylabel("velocity error (%)")
    a.set_xlim(0, 0.2); a.set_ylim(0, 1.4); a.legend(loc="upper left"); panel(a, "a")
    # (b) held-out histories
    tf = np.array(fr["times"])
    for arm, col, ls in (("span_common", C_SPAN, "--"), ("head_common", C_HEAD, "-")):
        arr = 100 * np.array([[m["relative_error"] for m in cs["arms"][arm]["metrics"]] for cs in fr["cases"]])
        band(b, tf, arr, col, ls=ls)
    b.set_title("held-out, 32 cases", loc="left"); b.set_xlabel("time $t$"); b.set_xlim(0, 0.2); b.set_ylim(0, 1.4)
    b.tick_params(labelleft=False); panel(b, "b")
    # (c) paired case maxima
    xs = 100 * np.array([cs["arms"]["head_common"]["evolved_max_error"] for cs in fr["cases"]])
    ys = 100 * np.array([cs["arms"]["span_common"]["evolved_max_error"] for cs in fr["cases"]])
    xd = 100 * np.array([r["evolved_worst"] for r in dev["head_common"]])
    yd = 100 * np.array([r["evolved_worst"] for r in dev["span_common"]])
    lim = np.array([0.03, 2.0])
    c.plot(lim, lim, color=MUTED, lw=0.8); c.plot(lim, 5 * lim, color=MUTED, lw=0.8, ls=":")
    c.text(0.2, 0.15, "equal", color=MUTED, fontsize=8, ha="left", va="top")
    c.text(0.036, 0.21, r"$5\times$", color=MUTED, fontsize=8, ha="left", va="bottom")
    c.scatter(xd, yd, s=16, facecolor="white", edgecolor=INK, linewidth=0.8, label="development", zorder=3)
    c.scatter(xs, ys, s=18, marker="^", color=INK, edgecolor="white", linewidth=0.5, label="held-out", zorder=3)
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(0.03, 0.4); c.set_ylim(0.03, 2.0)
    c.set_xticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"]); c.set_yticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
    c.minorticks_off()
    c.set_xlabel("head error (%)"); c.set_ylabel("span error (%)")
    c.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2); panel(c, "c")
    save(fig, "fig-ns-head-span")


def fig_ns_mechanism():
    P = load("ns-dev-probes.json")["probes"]
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH + 0.5, 2.4))
    a, b, c = axs
    rr = np.array([p["span_residual"] / p["head_residual"] for p in P])
    er = np.array([p["span_error"] / p["head_error"] for p in P])
    a.scatter(rr, er, s=5, color=C_SPAN, alpha=0.55, linewidth=0)
    a.axhline(1, color=MUTED, lw=0.8); a.axvline(1, color=MUTED, lw=0.8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.08, 1.4); a.set_ylim(0.7, 12)
    a.set_xlabel("residual ratio, span/head"); a.set_ylabel("field-error ratio, span/head"); panel(a, "a")
    a.text(0.09, 9.5, "lower residual,\nhigher error", fontsize=8, color=MUTED, va="top")
    # (b) visibility: smallest and largest singular value of the tested Jacobian
    bins = np.logspace(0, 3, 46)
    b.hist([p["span_sigma_min"] for p in P], bins=bins, color=C_SPAN, alpha=0.85, label="span")
    b.hist([p["head_sigma_min"] for p in P], bins=bins, color=C_HEAD, alpha=0.85, label="head")
    b.set_xscale("log"); b.set_xlabel(r"visibility $\sigma_{\min}$"); b.set_ylabel("number of steps")
    b.legend(loc="upper center"); panel(b, "b")
    # (c) where the least visible span direction lies
    f1 = np.array([p["least_visible_outside_head"] for p in P]); f2 = np.array([p["step_outside_head"] for p in P])
    for arr, col, ls, lab in ((f2, MUTED, "--", "span displacement"), (f1, C_SPAN, "-", "least visible\nspan direction")):
        x = np.sort(arr)
        c.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=col, ls=ls, label=lab)
    c.set_xlabel("fraction outside tangent"); c.set_ylabel("fraction of steps"); c.set_xlim(0.88, 1.0)
    c.set_xticks([0.9, 0.95, 1.0]); c.set_ylim(0, 1.02); c.legend(loc="upper left"); panel(c, "c")
    save(fig, "fig-ns-mechanism")



def fig_ns_cost():
    sel = load("ns-cost-p04-selection.json")
    mv = load("measured-2026-11-18.json")["cost-p04"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.7), width_ratios=[1.15, 1])
    groups = [("fom_", "classical, any mesh", C_FOM, "o", 9), ("pod_span", "linear POD", C_POD, "s", 14), ("pod_head", "POD with head", C_POD, "P", 26),
              ("learned_span", "span, $R=64$", C_SPAN, "D", 22), ("learned_head", "head, $k=8$", C_HEAD, "*", 60)]
    hidden = 0
    for pre, lab, col, mk, sz in groups:
        pts = [(v["median_case_ms"], 100 * v["worst_evolved_error"]) for k, v in sel.items()
               if k.startswith(pre) and v["complete"]]
        hidden += sum(1 for _, e in pts if e > 3)
        x, y = zip(*[q for q in pts if q[1] <= 3])
        a.scatter(x, y, s=sz, marker=mk, color=col, label=lab, alpha=0.9 if pre != "fom_" else 0.6,
                  edgecolor="white", linewidth=0.4, zorder=3 if pre != "fom_" else 2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.03, 3); a.set_xlim(12, 110)
    a.set_xticks([15, 20, 30, 50, 100], ["15", "20", "30", "50", "100"]); a.minorticks_off()
    a.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    a.set_xlabel("time per query (ms)"); a.set_ylabel("largest case error (%)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncols=5, columnspacing=1.0, handletextpad=0.2)
    panel(a, "a")
    # (b) paired ratios for the cheapest head
    tgt = "learned_head_m292_dt0.02"
    rows = [("any_mesh_classical", "coarse-mesh\nclassical", C_FOM), ("pod", "POD\nwith head", C_POD),
            ("same_mesh_classical", "same-mesh\nclassical", C_FOM)]
    rng = np.random.default_rng(0)
    for i, (g, lab, col) in enumerate(rows):
        e = next(v for v in mv if v["target"] == tgt and v["group"] == g)
        r = np.array(e["individual_case_ratios"])
        b.scatter(r, i + rng.uniform(-0.13, 0.13, r.size), s=12, color=col, alpha=0.75, edgecolor="white",
                  linewidth=0.4, zorder=3)
        b.plot([np.median(r)] * 2, [i - 0.28, i + 0.28], color=INK, lw=1.4, zorder=4)
    b.axvline(1, color=MUTED, lw=0.8)
    b.set_yticks(range(3), [r[1] for r in rows]); b.set_ylim(-0.6, 2.6); b.set_xscale("log")
    b.set_xticks([0.8, 1, 1.5, 2, 2.5], ["0.8", "1", "1.5", "2", "2.5"]); b.minorticks_off()
    b.set_xlabel("comparator time / head time"); b.grid(axis="y", visible=False); panel(b, "b")
    b.text(1.03, 2.5, "head faster", fontsize=7.5, color=MUTED, ha="left", va="center")
    b.text(0.97, 2.5, "head slower", fontsize=7.5, color=MUTED, ha="right", va="center")
    save(fig, "fig-ns-cost")


def fig_quadrature():
    q = load("quad-ladders-per-case.json")
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6))
    spec = [(axs[0], "burgers", "2D", 1024, [("fibonacci", "lattice", C_HEAD, "o", "-"),
                                             ("gauss", "Gauss--Legendre", C_SPAN, "s", "--")], "a"),
            (axs[1], "burgers", "3D", 128, [("lattice", "lattice", C_HEAD, "o", "-"),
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
def fig_bench_ns_hard():
    """Harder Navier-Stokes family at 128^3: same content as the conference figure, redrawn."""
    recs = [load(f"bench-ns-hard-seed{i}.json") for i in range(3)]
    widths = [64, 96, 128, 192]
    for d in recs:
        assert d["cases"] == 128 and d["ladder_configurations"] == 450
    timed = [recs[i] for i in (0, 2)]
    assert all(m["timing"]["gate_passed"] for d in timed for m in d["meshes"].values())
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6))
    x = np.arange(len(widths))
    for kind, lab, col, mk, ls in (("span", "span", C_SPAN, "s", "--"), ("head", "head", C_HEAD, "o", "-")):
        err = np.array([[100 * d["meshes"]["128"]["arms"][f"r{r}_{kind}"]["stats"]["evolved_worst"] for r in widths] for d in recs])
        rat = np.array([[d["meshes"]["128"]["arms"][f"r{r}_{kind}"]["any_mesh_solve"]["ratio"] for r in widths] for d in timed])
        for ax, v in ((a, err), (b, rat)):
            med = np.median(v, 0)
            ax.errorbar(x, med, yerr=[med - v.min(0), v.max(0) - med], color=col, marker=mk, ls=ls, capsize=2.5,
                        elinewidth=1.0, label=lab)
    for ax in (a, b):
        ax.set_yscale("log"); ax.set_xticks(x, [str(w) for w in widths]); ax.set_xlabel("width of the bank")
    a.set_ylabel("largest case error (%)"); a.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    a.minorticks_off(); a.legend(loc="center right"); panel(a, "a")
    b.axhline(1, color=MUTED, lw=0.8); b.set_ylabel("matched solver time / model time")
    b.set_yticks([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"]); b.minorticks_off(); panel(b, "b")
    save(fig, "fig-bench-ns-hard")


def fig_bench_tunability():
    """Error against online time on four original benchmarks: same content as the conference figure, redrawn."""
    t = load("bench-tunability.json")
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.7))
    titles = {"poisson": "Poisson 2D, $1024^2$", "heat": "Heat 2D, $1024^2$", "burgers": "Burgers 2D, $1024^2$",
              "ns": "Navier--Stokes 3D, $96^3$".replace("--", "–")}
    for ax, key, letter in zip(axs.ravel(), ("poisson", "heat", "burgers", "ns"), "abcd"):
        d = t[key]
        fom = np.array([[q[0], q[1]] for q in d["fom"]])
        ax.scatter(fom[:, 0], fom[:, 1], s=22, marker="D", color=MUTED, edgecolor="white", linewidth=0.4,
                   label="named solver", zorder=2)
        if "spec" in d:
            sp = np.array([[q[0], q[1]] for q in d["spec"]])
            ax.scatter(sp[:, 0], sp[:, 1], s=20, marker="v", color=C_FOM, edgecolor="white", linewidth=0.4,
                       label="transform / spectral", zorder=2)
        for kind, lab, col, mk, ls in (("span", "span", C_SPAN, "s", "--"), ("head", "head", C_HEAD, "o", "-")):
            pts = np.array([[q[1], q[2]] for q in d[kind]])
            ax.plot(pts[:, 0], pts[:, 1], color=col, marker=mk, ls=ls, label=lab, zorder=3)
        if "spec_exact" in d:
            ax.axvline(d["spec_exact"][0], color=C_FOM, lw=1.0, ls=":")
            ax.text(d["spec_exact"][0], 0.04, " exact transform", color=C_FOM, fontsize=7.5, rotation=90,
                    va="bottom", ha="left", transform=ax.get_xaxis_transform())
        n_unst = len(d.get("fom_unstable", []))
        if n_unst:
            ax.text(0.98, 0.96, f"{n_unst} unstable solver settings\nnot shown", transform=ax.transAxes, fontsize=7.5,
                    color=MUTED, ha="right", va="top")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(titles[key], loc="left"); panel(ax, letter)
    for ax in axs[1]:
        ax.set_xlabel("online time per query (ms)")
    for ax in axs[:, 0]:
        ax.set_ylabel("largest case error (%)")
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4, columnspacing=1.2, handletextpad=0.3)
    save(fig, "fig-bench-tunability")


def fig_mesh():
    """Reduced solve against the output mesh: time, iterations per query, and time to form the output."""
    sc = load("quad-mesh-scaling.json")["timing"]["h_cost_n"]
    its = load("mesh-iterations.json")["runs"]
    meshes = [256, 1024, 4096]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.45))
    x = np.arange(3)
    for R, col, mk, ls in ((128, C_WIDTH[128], "o", ":"), (256, C_WIDTH[256], "s", "--"), (384, C_WIDTH[512], "D", "-")):
        d = sc[f"R{R}|BE|frozen"]["descriptive_seconds"]
        a.plot(x, [1e3 * d["t_evolve"][str(m)] for m in meshes], color=col, marker=mk, ls=ls, label=f"$R'={R}$")
        c.plot(x, [1e3 * d["t_decode"][str(m)] for m in meshes], color=col, marker=mk, ls=ls)
        arr = np.array([next(r for r in its if r["mesh"] == m and r["R"] == R and r["scheme"] == "BE")["iterations_per_query"]
                        for m in meshes], float)
        med = np.median(arr, 1)
        b.errorbar(x + (R - 256) / 128 * 0.08, med, yerr=[med - arr.min(1), arr.max(1) - med], color=col, marker=mk,
                   ls=ls, capsize=2.5, elinewidth=1.0)
    for ax in (a, b, c):
        ax.set_xticks(x, [f"${m}^2$" for m in meshes]); ax.set_xlabel("mesh")
    a.set_ylabel("reduced solve (ms)"); a.set_ylim(0, 105); panel(a, "a")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncols=3, columnspacing=1.5)
    b.set_ylabel("iterations per query"); b.set_ylim(0, 65); panel(b, "b")
    c.set_ylabel("forming six output fields (ms)"); c.set_yscale("log"); panel(c, "c")
    save(fig, "fig-mesh")


FIGURES = {f.__name__[4:].replace("_", "-"): f for f in
           [fig_bench_ns_hard, fig_bench_tunability, fig_mesh, fig_ns_head_span, fig_ns_mechanism, fig_ns_cost, fig_quadrature,
            fig_burgers_tests, fig_burgers_width, fig_burgers_derivatives]}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        FIGURES[n]()
