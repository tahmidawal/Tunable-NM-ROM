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
              ("maximum_error_median", "median case error", C_HEAD, "o", "-"),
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
    """(a) error over time on the held-out cases; (b) every case, head against span."""
    dev = _dev_runs()
    fr = load("ns-fresh-phase-plotted.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.7), width_ratios=[1, 1.35])
    tf = np.array(fr["times"])
    for arm, col, lab, ls in (("span_common", C_SPAN, "span, 64 functions", "--"), ("head_common", C_HEAD, "head, 8 coordinates", "-")):
        arr = 100 * np.array([[m["relative_error"] for m in cs["arms"][arm]["metrics"]] for cs in fr["cases"]])
        band(a, tf, arr, col, lab, ls=ls)
    a.set_xlabel("time $t$"); a.set_ylabel("velocity error (%)"); a.set_xlim(0, 0.2); a.set_ylim(0, 1.15)
    a.legend(loc="upper left"); panel(a, "a")
    xs = [100 * cs["arms"]["head_common"]["evolved_max_error"] for cs in fr["cases"]] + [100 * r["evolved_worst"] for r in dev["head_common"]]
    ys = [100 * cs["arms"]["span_common"]["evolved_max_error"] for cs in fr["cases"]] + [100 * r["evolved_worst"] for r in dev["span_common"]]
    held = [True] * len(fr["cases"]) + [False] * len(dev["head_common"])
    order = np.argsort(ys)
    for rank, j in enumerate(order):
        b.plot([rank, rank], [xs[j], ys[j]], color=GRID, lw=1.6, zorder=1)
        fc = lambda col: col if held[j] else "white"
        b.scatter([rank], [ys[j]], s=16, marker="s", facecolor=fc(C_SPAN), edgecolor=C_SPAN, linewidth=0.9, zorder=3)
        b.scatter([rank], [xs[j]], s=16, marker="o", facecolor=fc(C_HEAD), edgecolor=C_HEAD, linewidth=0.9, zorder=3)
    b.scatter([], [], s=16, marker="s", color=C_SPAN, label="span"); b.scatter([], [], s=16, marker="o", color=C_HEAD, label="head")
    b.scatter([], [], s=16, marker="o", facecolor="white", edgecolor=MUTED, linewidth=0.9, label="development case")
    b.set_yscale("log"); b.set_yticks([0.05, 0.1, 0.2, 0.5, 1], ["0.05", "0.1", "0.2", "0.5", "1"]); b.minorticks_off()
    b.set_xticks([]); b.set_xlabel(f"{len(order)} cases, ordered by span error"); b.set_ylabel("case error (%)")
    b.grid(axis="x", visible=False); b.legend(loc="upper left", ncols=3, fontsize=7.5, columnspacing=0.8, handletextpad=0.2)
    b.set_ylim(0.035, 2.6); panel(b, "b")
    save(fig, "fig-ns-head-span")


def fig_ns_mechanism():
    """One span step from a head state: (a) residual and error relative to the head step; (b) visibility."""
    P = load("ns-dev-probes.json")["probes"]
    cases = sorted({p["case"] for p in P})
    def per_case(f):
        return np.array([np.median([f(p) for p in P if p["case"] == c]) for c in cases])
    rr = per_case(lambda p: p["span_residual"] / p["head_residual"])
    er = per_case(lambda p: p["span_error"] / p["head_error"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(0.86 * TEXTWIDTH, 2.6))
    x = np.arange(2); wd = 0.36
    a.bar(x - wd / 2, [1, 1], wd, color=C_HEAD, label="head step")
    allm = lambda f: float(np.median([f(p) for p in P]))
    vals = [allm(lambda p: p["span_residual"] / p["head_residual"]), allm(lambda p: p["span_error"] / p["head_error"])]
    bs = a.bar(x + wd / 2, vals, wd, color=C_SPAN, label="span step",
               yerr=[[vals[0] - rr.min(), vals[1] - er.min()], [rr.max() - vals[0], er.max() - vals[1]]],
               error_kw=dict(ecolor=INK, elinewidth=1.0, capsize=2.5))
    for r_, v in zip(bs, vals):
        a.annotate(f"{v:.2f}", (r_.get_x() + r_.get_width() / 2, 0), xytext=(0, 4), textcoords="offset points",
                   ha="center", va="bottom", fontsize=8, color="white")
    a.set_xticks(x, ["tested residual", "field error"]); a.set_ylabel("relative to the head step")
    a.grid(axis="x", visible=False); a.legend(loc="upper left"); a.set_ylim(0, 3.6); panel(a, "a")
    sp = per_case(lambda p: p["span_sigma_min"]); hd = per_case(lambda p: p["head_sigma_min"])
    vals = [allm(lambda p: p["span_sigma_min"]), allm(lambda p: p["head_sigma_min"])]
    bb = b.bar([0, 1], vals, 0.5, color=[C_SPAN, C_HEAD],
               yerr=[[vals[0] - sp.min(), vals[1] - hd.min()], [sp.max() - vals[0], hd.max() - vals[1]]],
               error_kw=dict(ecolor=INK, elinewidth=1.0, capsize=2.5))
    for r_, v in zip(bb, vals):
        b.annotate(f"{v:.1f}" if v < 10 else f"{v:.0f}", (r_.get_x() + r_.get_width() / 2, r_.get_height()), xytext=(14, 2),
                   textcoords="offset points", ha="left", va="bottom", fontsize=8)
    b.set_yscale("log"); b.set_ylim(1, 1500); b.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"]); b.minorticks_off()
    b.set_xticks([0, 1], ["span", "head"]); b.set_xlim(-0.6, 1.8)
    b.set_ylabel(r"smallest singular value $\sigma_{\min}$"); b.grid(axis="x", visible=False); panel(b, "b")
    save(fig, "fig-ns-mechanism")


def fig_ns_cost():
    """Time of a complete query for the fastest head setting and its three matched comparators."""
    conf = load("ns-cost-p04.json")["confirmation"]
    rows = [("fom_m40_rk4_s10", "classical solver,\ncoarser mesh ($40^3$)", C_FOM),
            ("learned_head_m292_dt0.02", "head on the\nlearned bank", C_HEAD),
            ("pod_head_m292_dt0.02", "head on a\nPOD basis", C_POD),
            ("fom_m64_cnab2_s50", "classical solver,\noutput mesh ($64^3$)", C_FOM)]
    fig, ax = plt.subplots(figsize=(0.8 * TEXTWIDTH, 2.5))
    for i, (k, lab, col) in enumerate(rows):
        v = conf[k]; cs = v["cases"]; ms = [c_["median_ms"] for c_ in (cs.values() if isinstance(cs, dict) else cs)]
        ax.barh(i, v["median_case_ms"], 0.6, color=col, xerr=[[v["median_case_ms"] - min(ms)], [max(ms) - v["median_case_ms"]]],
                error_kw=dict(ecolor=INK, elinewidth=1.0, capsize=2.5))
        ax.text(max(ms) + 2.0, i, f"{v['median_case_ms']:.1f} ms   (largest error {100 * v['worst_evolved_error']:.2f}%)",
                va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r_[1] for r_ in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("time of a complete query (ms)"); ax.grid(axis="y", visible=False)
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
    """The reduced solve against the mesh, on two problems: flat solve time and iteration count; growing input/output."""
    stg = load("stage-timing.json")["navier_stokes_hard"]
    sc = load("quad-mesh-scaling.json")["timing"]["h_cost_n"]
    its = load("mesh-iterations.json")["runs"]
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.9))
    a, b, c, d = axs.ravel()
    # (a) Navier-Stokes: stages of one query
    ns = ["64", "96", "128", "192", "256"]; x = np.arange(len(ns)); arm = stg["r96_head"]
    full = [arm[n]["FULL"] for n in ns]; solve = [arm[n]["SOLVE"] for n in ns]; io = [arm[n]["ENC"] + arm[n]["DEC"] for n in ns]
    a.plot(x, full, color=INK, marker="s", ls=":", label="whole query")
    a.plot(x, io, color=MUTED, marker="^", ls="--", label="input and output")
    a.plot(x, solve, color=C_HEAD, marker="o", ls="-", lw=2.0, label="reduced solve")
    a.annotate("whole query", (x[3], full[3]), xytext=(-8, 10), textcoords="offset points", ha="right", va="center", color=INK, fontsize=8)
    a.annotate("input and output", (x[2], io[2]), xytext=(9, -11), textcoords="offset points", ha="left", va="center", color=MUTED, fontsize=8)
    a.annotate("reduced solve", (x[1], solve[1]), xytext=(0, -11), textcoords="offset points", ha="center", va="center", color=C_HEAD, fontsize=8)
    a.set_yscale("log"); a.set_yticks([1, 10, 100], ["1", "10", "100"]); a.minorticks_off(); a.set_ylim(1, 300)
    a.set_xticks(x, [f"${n}^3$" for n in ns]); a.set_ylabel("time (ms)"); a.set_title("Navier–Stokes: one query", loc="left"); panel(a, "a")
    # (b) Navier-Stokes: solve time of three settings, linear axis from zero
    for key, lab, col, mk, ls in (("r192_head_fast", "width 192", C_WIDTH[512], "D", "-"), ("r128_head_fast", "width 128", C_WIDTH[256], "s", "--"),
                                  ("r96_head", "width 96", C_WIDTH[128], "o", ":")):
        b.plot(x, [stg[key][n]["SOLVE"] for n in ns], color=col, marker=mk, ls=ls, label=lab)
    b.set_xticks(x, [f"${n}^3$" for n in ns]); b.set_ylim(0, 12.5); b.set_ylabel("reduced solve (ms)")
    b.set_title("Navier–Stokes: solve time", loc="left"); b.legend(loc="lower right", ncols=3, fontsize=7.5, columnspacing=0.8, handlelength=1.5); panel(b, "b")
    # (c) Burgers: solve time of three widths
    meshes = [256, 1024, 4096]; xb = np.arange(3)
    for R, col, mk, ls in ((384, C_WIDTH[512], "D", "-"), (256, C_WIDTH[256], "s", "--"), (128, C_WIDTH[128], "o", ":")):
        t_ = sc[f"R{R}|BE|frozen"]["descriptive_seconds"]["t_evolve"]
        c.plot(xb, [1e3 * t_[str(m)] for m in meshes], color=col, marker=mk, ls=ls, label=f"width {R}")
    c.set_xticks(xb, [f"${m}^2$" for m in meshes]); c.set_ylim(0, 125); c.set_ylabel("reduced solve (ms)"); c.set_xlabel("mesh")
    c.set_title("Burgers: solve time", loc="left")
    c.legend(loc="upper center", ncols=3, fontsize=7.5, columnspacing=0.8, handlelength=1.5); panel(c, "c")
    # (d) Burgers: iterations per query
    for R, col, mk, ls in ((384, C_WIDTH[512], "D", "-"), (256, C_WIDTH[256], "s", "--"), (128, C_WIDTH[128], "o", ":")):
        arr = np.array([next(r for r in its if r["mesh"] == m and r["R"] == R and r["scheme"] == "BE")["iterations_per_query"]
                        for m in meshes], float)
        med = np.median(arr, 1)
        d.errorbar(xb + (R - 256) / 128 * 0.08, med, yerr=[med - arr.min(1), arr.max(1) - med], color=col, marker=mk, ls=ls,
                   capsize=2.5, elinewidth=1.0)
    d.set_xticks(xb, [f"${m}^2$" for m in meshes]); d.set_ylim(0, 65); d.set_ylabel("iterations per query"); d.set_xlabel("mesh")
    d.set_title("Burgers: iterations", loc="left"); panel(d, "d")
    b.set_xlabel("mesh"); a.set_xlabel("mesh")
    save(fig, "fig-mesh")


def fig_unified():
    """(a) Span error over head error against the number of tests; (b) the span with the rule on held-out cases."""
    ur, uc = load("unified-rule.json"), load("unified-confirm.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.7), gridspec_kw=dict(width_ratios=[1.0, 1.3]))
    sw = [r for r in ur["s1_test_sweep"] if r["M"] != 159012]
    x = np.arange(len(sw)); y = [r["span_over_head584_median"] for r in sw]
    bars = a.bar(x, y, 0.62, color=C_SPAN)
    bar_labels(a, bars, fmt="{:.2f}")
    a.axhline(1.0, color=C_HEAD, lw=1.2); a.set_xlim(-0.6, len(sw) + 0.25)
    a.text(len(sw) + 0.2, 1.12, "head", color=C_HEAD, fontsize=8, va="bottom", ha="right")
    a.set_xticks(x, [f"{r['M']}\n({100 * r['energy_min']:.0f}%)" for r in sw])
    a.set_xlabel("tests $M$ (least-seen bank function)"); a.set_ylabel("span error / head error")
    a.set_ylim(0, max(y) * 1.18); a.grid(axis="x", visible=False); panel(a, "a")
    h = ur["heldout"]; c3 = uc["item3"]["unified"]; b3 = uc["item7"]["heldout"]
    rows = [("N–S\n32 cases", h["ns"]["median_ratio"], h["ns"]["worst_ratio"]),
            ("N–S\n64 cases", c3["median_ratio"], c3["worst_ratio"]),
            ("Burgers 2D\n8 cases", h["burgers"]["median_ratio"], h["burgers"]["worst_ratio"]),
            ("Burgers 3D\n8 cases", b3["median_ratio"], b3["worst_ratio"])]
    xb = np.arange(len(rows)); w = 0.36
    m1 = b.bar(xb - w / 2, [r_[1] for r_ in rows], w, color=C_SPAN, label="median over cases")
    m2 = b.bar(xb + w / 2, [r_[2] for r_ in rows], w, color="#f9b48f", label="largest error")
    for bars_ in (m1, m2):
        for r_ in bars_:
            b.text(r_.get_x() + r_.get_width() / 2, r_.get_height() / 2, f"{r_.get_height():.2f}", ha="center", va="center",
                   fontsize=7.5, rotation=90, color=INK)
    b.axhline(1.0, color=INK, lw=0.8); b.axhline(1.1, color=MUTED, lw=0.8, ls="--")
    b.text(len(rows) - 0.45, 1.11, "1.10", color=MUTED, fontsize=8, va="bottom", ha="right")
    b.set_xticks(xb, [r_[0] for r_ in rows]); b.set_ylim(0, 1.3); b.set_ylabel("error / better variant's error")
    b.grid(axis="x", visible=False); b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8); panel(b, "b")
    save(fig, "fig-unified")


FIGURES = {f.__name__[4:].replace("_", "-"): f for f in
           [fig_bench_ns_hard, fig_bench_tunability, fig_mesh, fig_ns_head_span, fig_ns_mechanism, fig_ns_cost, fig_quadrature,
            fig_burgers_tests, fig_burgers_width, fig_burgers_derivatives, fig_unified]}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        FIGURES[n]()
