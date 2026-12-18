"""Build Markdown, handoff and SVGs from the local fits and pinned shear JSON."""
import json
from pathlib import Path
import sys
from figures import draw,overview,landau_comparison

DASH = "—"


def fmt(v, digits=3):
    if v is not None and 1000<=abs(v)<1e6:
        return f"{float(f'{v:.{digits}g}'):,.0f}"
    return DASH if v is None else f"{v:.{digits}g}"


def pct(v):
    return fmt(v*100)+"%" if v is not None else DASH


def interval(obj, unit=""):
    if obj["point"] is None:
        return DASH
    bounds = obj["ci"]
    ci = f" [{fmt(bounds[0])}, {fmt(bounds[1])}]" if bounds else ""
    return fmt(obj["point"])+unit+ci


def note(panel, provisional, count=None):
    flags = []
    if panel=="sh" or count==2:
        flags.append("descriptive")
    if provisional:
        flags.append("provisional")
    return " · "+" · ".join(flags) if flags else ""


def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)]
                     +["| "+" | ".join(map(str,row))+" |" for row in rows])


def label(key,cfg):
    return cfg["family"]+(" (descriptive)" if key=="sh" else "")


def summary(data):
    rows = []
    for key, cfg in data["plan"]["panels"].items():
        p = data["panels"][key]
        m,f = (p["groups"][k] for k in ("model","full"))
        def cost(g,metric):
            t = g[metric]
            return interval(t["factor"],"×")+note("",t["provisional"],len(t["keys"]))
        rows.append([label(key,cfg),interval(m["width"])+note("",m["provisional"],sum(not r["failed"] for r in m["rows"].values())),
                     cost(m,"time"),cost(f,"time"),cost(m,"iterations"),cost(f,"iterations")])
    return table(["Family","Width order $p$","Model time factor","Full time factor","Model update factor","Full update factor"],rows)


def floors(data):
    rows = []
    for key,cfg in data["plan"]["panels"].items():
        m = data["panels"][key]["groups"]["model"]
        levels = [m["rows"][k] for k in m["order"]]
        valid = [r for r in levels if not r["failed"]]
        if not valid:
            rows.append([label(key,cfg),"No valid levels"]+[DASH]*5)
            continue
        best = min(valid,key=lambda r:r["error"])
        flags = note("",m["provisional"] or any(m[k].get("provisional") for k in ("double","finer")))
        stops = ", ".join(str(r["width"]) for r in valid if r.get("ratio",0)>.95) or "none"
        rows.append([label(key,cfg)+flags,pct(valid[0]["error"]),pct(best["error"])+f' at {best["width"]}',
                     pct(levels[-1]["error"]) if not levels[-1]["failed"] else DASH,stops,
                     pct(m["double"].get("gap")),pct(m["finer"].get("gap"))])
    return table(["Family","First valid peak","Best peak at width","Last peak","Plateau widths","Step change","Rule change"],rows)


def reading(data):
    landau = data["panels"]["vl"]
    g = landau["groups"]["model"]
    one,two = (g["rows"][k] for k in g["order"][:2])
    shared = landau["common"]
    low,high,e,tm,tf = landau_comparison(landau)
    return (f'**Landau illustrates why the distinction matters.** The first increase in width drops median '
            f'error from {pct(one["error"])} to {pct(two["error"])}. This jump helps explain the model’s '
            f'{fmt(g["time"]["factor"]["point"])}× fitted multiplier. At the shared {pct(shared["start"]/2)} '
            f'target the model takes {fmt(1000*shared["model"]["seconds"][1])} ms and the full solver '
            f'{fmt(1000*shared["full"]["seconds"][1])} ms. Across both pairs of shared targets, including '
            f'the descriptive comparison at higher accuracy below, the model takes {fmt(low)}× to '
            f'{fmt(high)}× as long.\n\n'
            f'Between targets the gap can be larger. The {fmt(1000*tf)} ms full-solver setting used in '
            f'that second pair actually reaches {100*e:.5g}% error. The cheapest model setting meeting '
            f'that error takes {fmt(1000*tm)} ms, or {fmt(tm/tf)}× as long. This is a descriptive example '
            'from the plotted configurations.')


def hard_support(data):
    hard = data["panels"]["n3"]
    m = hard["groups"]["model"]
    lo,hi = [m["rows"][k]["error"] for k in (m["order"][-1],m["order"][0])]
    missing = m["time"]["factor"]["missing"]
    draws = data["plan"]["bootstrap"]
    return (f'**NS 3D barely supports a halving.** The observed model error range is {fmt(hi/lo)}×. '
            f'{missing} of {draws:,} bootstrap draws lacked a twofold range. The model’s halving intervals are '
            f'conditional percentile ranges over the remaining {draws-missing:,} draws. '
            'They should not be read as confidence intervals.')


def support(data):
    provisional = data["panels"]["b3"]["groups"]["model"]
    final = provisional["rows"][provisional["order"][-1]]
    return (hard_support(data)+f' For Burgers 3D, {final["ref_close"]} of {data["plan"]["cases"]} cases at the widest level '
            'are within ten times the estimated reference uncertainty. The fitted time factors are provisional.')


def matched(data):
    pairs = [p["common"] for p in data["panels"].values() if p["common"]["start"] is not None]
    faster = sum(pair["full"]["seconds"][1]<pair["model"]["seconds"][1] for pair in pairs)
    model = sum(pair["model"]["seconds"][0]<pair["full"]["seconds"][0] for pair in pairs)
    return (f'**The full solver was faster at the tighter shared error target in {faster} of {len(pairs)} '
            f'eligible panels**, including the provisional Burgers 3D comparison. The model was faster '
            f'at the looser target in {model} of {len(pairs)}. The original shear bank did not span a halving.')


def shear_context(source):
    widths = source["widths"]
    errors = source["pod_lspg"]
    best = widths[errors.index(min(errors))]
    old,new = source["original_projection"],source["pod_projection"]
    return (f'**Separate shear study.** This lane used the original learned bank. '
            f'On its own {source["cases"]} held-out cases, `{source["branch"]}` replaced that bank with '
            f'a training-data POD bank. At width {widths[-1]} the median peak projection error fell from '
            f'{old*100:.4f}% to {new*100:.4f}% ({old/new:.2f}× lower). The median peak LSPG rollout error '
            f'fell by a factor of {source["original_lspg"]/errors[-1]:.2f} at that width. '
            f'The pronounced increase with width disappeared. At widths {", ".join(map(str,widths))}, '
            f'the replacement bank’s rollout medians were {", ".join(map(pct,errors))}. '
            f'They were nearly flat after the minimum at width {best}. The classical strip solver was faster '
            f'in all {source["strip_wins"]} matches in that study. Source — `{source["report"]}` at '
            f'commit `{source["commit"][:10]}` and the [extract of its committed JSON](checks/ns2d-width.json).')


def overlap(data,mode="common"):
    rows = []
    for key,cfg in data["plan"]["panels"].items():
        p = data["panels"][key]
        obj = p[mode]
        v = obj["start"]
        flags = note(key,any(g["time"]["provisional"] for g in p["groups"].values())) if v else ""
        def price(group):
            return " → ".join(fmt(x*1000) for x in obj[group]["seconds"]) or DASH
        cheaper = " → ".join("Model" if m<f else "Full" if f<m else "Tie"
                            for m,f in zip(obj["model"]["seconds"],obj["full"]["seconds"],strict=True))
        rows.append([label(key,cfg),pct(v)+" → "+pct(v/2)+flags if v else "No shared halving",
                     price("model"),price("full"),cheaper or DASH,interval(obj["model"],"×"),
                     interval(obj["full"],"×"),obj["model"]["missing"]])
    return table(["Family","Shared targets","Model ms","Full ms","Cheaper solver","Model ratio","Full ratio","Missing draws"],rows)


def models(key,g):
    rows = []
    for k in g["order"]:
        r = g["rows"][k]
        how = "excluded" if r["failed"] else "front" if k in g["time"]["keys"] else "dominated"
        rows.append([r["level"],r["width"],r["M"],r["m"],r["steps"],pct(r["error"])+note(key,r["provisional"]),
                     pct(r["worst"]),fmt(1000*r["seconds"]),f'{r["iterations"]:g}',fmt(r.get("adjacent_p")),
                     fmt(r.get("ratio"))+"/"+fmt(r.get("time_ratio")),
                     f'{r["outliers"]}/{r["timing_outliers"]}',r["failed"],r["ref_close"],how])
    return table(["Level","$R'$","$M$","$m$","Steps","Peak","Worst","ms","Updates","Local $p$","Error / time ratios","Outliers",
                  "Failed","Close","Time status"],rows)


def classical(key,g):
    rows = []
    for name in g["time"]["keys"]:
        r = g["rows"][name]
        rows.append([name,pct(r["error"])+note(key,r["provisional"]),pct(r["worst"]),fmt(1000*r["seconds"]),
                     f'{r["iterations"]:g}',f'{r["outliers"]}/{r["timing_outliers"]}',r["ref_close"]])
    return table(["Full time front","Peak","Worst","ms","Updates","Outliers","Close"],rows) if rows else "No eligible full solver."


def laws(key,panel):
    records = []
    for who in ("model","full"):
        g = panel["groups"][who]
        for cost in ("time","iterations","steps"):
            f = g[cost]
            n = len(f["keys"])
            if cost=="iterations" and not n and all(r["iterations"]==0 for r in g["rows"].values()):
                continue
            unit = {"time":"seconds","steps":"steps","iterations":"iterations"}[cost]
            endpoints = [g["rows"][k] for k in f["keys"][::max(1,n-1)]]
            errors = " → ".join(pct(r["error"]) for r in endpoints) or DASH
            costs = " → ".join(fmt(r[unit]*1000) if cost=="time" else f'{r[unit]:g}' for r in endpoints) or DASH
            flag = " · uninformative" if (key,who,cost)==("n3","full","steps") else ""
            records.append([who+" "+cost,n,errors,costs,interval(f["slope"])+note(key,f["provisional"],n)+flag,
                            interval(f["factor"],"×"),str(f["slope"]["missing"])+"/"+str(f["factor"]["missing"])])
    return table(["Cost","Points","Peak range","Cost range","Descriptive $s$","Fitted factor","Missing slope / factor"],records)


def limitations(key,m):
    text = []
    valid = [m["rows"][k] for k in m["order"] if not m["rows"][k]["failed"]]
    if valid:
        best = min(valid,key=lambda z:z["error"])
        text.append(f'The lowest model median was {pct(best["error"])} at $R\'={best["width"]}$'+note(key,best["provisional"])+".")
    stops = []
    for k in m["order"]:
        r = m["rows"][k]
        if r.get("ratio",0)>.95:
            stops.append(f'$R\'={r["width"]}$ ({fmt(r["ratio"])}× the preceding median, '
                         f'{r["worse"]} cases worsened)'+note("",r["provisional"]))
    if stops:
        text.append("The plateau rule flagged "+", ".join(stops)+".")
    elif len(valid)==len(m["order"]):
        text.append("Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor.")
    else:
        text.append("A missing or invalid level interrupts the ladder.")
    t,q = m["double"],m["finer"]
    if "gap" in t and "gap" in q:
        text.append(f'At the widest bank, doubling to {t["steps"]} steps changed the trajectory by {pct(t["gap"])} of its error (new median {pct(t["error"])})'+note(key,t["provisional"])+f'. The finer rule `{q["rule"]}` changed it by {pct(q["gap"])} (new median {pct(q["error"])})'+note(key,q["provisional"])+".")
        if max(t["gap"],q["gap"])<.1:
            text.append("Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits.")
        else:
            cause = [label for label,z in (("step size",t),("quadrature",q)) if z["gap"]>=.1]
            text.append("The final solution remains sensitive to "+" and ".join(cause)+". This prevents isolating a representation floor.")
    else:
        text.append(f'The two checks had {t["failed"]} and {q["failed"]} invalid cases. A valid anchor and both probes are required to diagnose the floor.')
    context = {
        "b2": "The [earlier Burgers study](../conv-complexity/REPORT.md) found the same reversal with a finer time schedule. Adding columns changes the projected evolution and its tests. A nested span can still produce a worse trajectory.",
        "n2": "The [earlier vortex study](../conv-ns2d/REPORT-v2.md) also found that projection errors on training snapshots flattened at high width. Limited improvement in the learned basis is a plausible contributor.",
        "sh": "In the [earlier shear study](../conv-ns2d/REPORT.md), the best aligned projection error stayed nearly flat as the evolved error rose. That points to an evolution problem on top of a representation limit.",
        "n3": "As in the [earlier hard study](../conv-ns3d/REPORT.md), changing width also changes the learned coefficient map and tests. The width fit compares whole packages."
    }
    if key in context:
        text.append(context[key])
    return " ".join(text)


def panel(key,p,cfg,context=""):
    m, f = p["groups"]["model"],p["groups"]["full"]
    job,ref,d = p["job"],p["reference"],p["decision"]
    mesh = str(cfg["mesh"])
    details = ", ".join(k+" "+fmt(v[0])+" to "+fmt(v[1]) for k,v in ref["diagnostics"].items())
    rejected = [f'`{r["key"]}` ({r["failed"]})' for r in f["rows"].values() if r["failed"]]
    title = "## "+label(key,cfg)
    n = cfg["frames"]
    text = [
        title,
        f'Output side {mesh}, horizon {cfg["T"]}, {n} evolved frames. Development seed {cfg["devseed"]}, held-out seed {cfg["seed"]}. The step multiplier was {d["multiplier"]}×. Base and doubled schedules had {d["failures"][0]} and {d["failures"][1]} invalid development trajectories, with a geometric error ratio of {fmt(d["ratio"])} over {d["pairs"]} pairs.',
        f'Reference checks failed on {ref["failed"]} cases. Median and maximum estimated uncertainty were {pct(ref["median"])} and {pct(ref["max"])}. Diagnostic ranges in raw units were {details}.'+(" All accuracy comparisons here are provisional." if ref["failed"] else ""),
        f'![Joint refinement and the time needed for a given error in {cfg["family"]}](figures/{key}.svg)',
        models(key,m),limitations(key,m),context,laws(key,p),
        f'Unavailable bootstrap draws for the width fit numbered {m["width"]["missing"]}. Of {len(f["rows"])} full configurations, {len(rejected)} failed on at least one case.'+(" Exclusions with failed case counts were "+", ".join(rejected)+"." if rejected else ""),
        classical(key,f),
        f'Job [{job["job"]}](runs/{job["attempt"]}/archive/output/result.json) used {job["gpu"]}, commit `{job["commit"][:12]}`. [Frozen decision](runs/{job["attempt"]}/archive/output/decision.json) · [Source hashes](runs/{job["attempt"]}/MANIFEST.sha256) · [Output hashes](runs/{job["attempt"]}/archive/OUTPUTS.sha256).'
    ]
    return "\n\n".join(filter(None,text))


def exclusions(data):
    prior = next(j for j in data["jobs"] if j["attempt"]=="n3_1")
    p = data["panels"]["n3"]
    audit, job = p["audit"], p["job"]
    retry = job["retry"]
    row = p["groups"]["full"]["rows"][prior["key"]]
    return (f'The first hard NS run [job {prior["job"]}](runs/{prior["attempt"]}/archive/logs/{prior["job"]}.err) '
            f'stopped on the first held-out case. The absolute score gap for `{prior["key"]}` was '
            f'{fmt(prior["drift"])}. We discarded that entire attempt. Both raw scores for that call were lost at the abort. '
            f'Job {job["job"]} repeated the panel from the same seeds. We matched the development parameters, '
            f'schedule choice and {retry["hashes"]} checkpoint hashes. The development ratio changed by '
            f'{fmt(retry["ratio_delta"])}. The same configuration failed on {row["failed"]} cases in the retry. '
            f'Across its timed menu the retry logged {audit["nonfinite"]} nonfinite calls and '
            f'{audit["rejected"]} finite calls above unit error in both reductions. '
            f'The latter had a maximum gap relative to the peak of {fmt(audit["largest_relative"])}. '
            'These diagnostics are unscored. The original absolute agreement gate applies to every score. '
            'See amendment A3 in the registration. No fitted result from the failed job was retained.')


def evidence(data):
    rows = []
    records = list(data["panels"].items()) + [("A5 "+k,v) for k,v in data["dual"].items()]
    for key,p in records:
        a = p["audit"]
        for who in ("model","full"):
            c = a["held_controls"][who]
            rows.append([key+" "+who,a["checks"] if who=="model" else "",a["replays"] if who=="model" else "",
                         fmt(a["max"]) if who=="model" else "",f'{c["rejected"]}/{c["count"]}',
                         fmt(c["swap"]),fmt(c["shift"])])
    return table(["Panel and path","Checks","Replays","Max gap","Rejected / tried","Swap min","Shift min"], rows)


def reference_sensitivity(data,brief=False):
    dual = data["dual"]
    a,b = dual["original"],dual["corrected"]
    j = a["job"]
    host = j["affinity_errors"]>0
    rows = []
    for name,p in (("Finest grid",a),("Extrapolated",b)):
        m,f = (p["groups"][k] for k in ("model","full"))
        ref = p["reference"]
        def time(g):
            t = g["time"]
            return interval(t["factor"],"×")+note("",t["provisional"] or host)
        rows.append([name,pct(ref["median"]),pct(ref["max"]),ref["failed"],
                     interval(m["width"])+note("",m["provisional"]),time(m),time(f)])
    text = [
        "### Burgers 3D reference sensitivity · descriptive",
        f'This separate repeat [job {j["job"]}](runs/{j["attempt"]}/archive/output/result.json) followed amendment A5 after the original reference-proximity flags. Each row uses the very same timed calls, with a different reference. All case parameters and the development schedule matched. The registered estimates above remain provisional.',
        r'With coarse, middle and fine nested solution fields $u_c,u_m,u_f$, we compare $u_f$ with $v_f=(4u_f-u_m)/3$. The second diagnostic is the unscaled peak difference between $v_f$ and $v_m=(4u_m-u_c)/3$, normalized by the initial field. This assumes a common leading second-order term. Agreement of the corrections cannot certify the error against the continuum.',
    ]
    if host:
        text.append(f'The [log](runs/{j["attempt"]}/archive/logs/{j["job"]}.err) records {j["affinity_errors"]} failed attempts to bind host threads to CPUs. The GPU preflight passed. Because host scheduling may affect elapsed time, both repeat time fits are provisional. Only the difference between references within this repeat is informative here.')
    text.append(table(["Reference","Median uncertainty","Maximum uncertainty","Failed checks","Width order $p$","Model time","Full time"],rows))
    m,n = (p["groups"]["model"] for p in (a,b))
    level = m["order"][-1]
    g,h = (1-z["rows"][level]["ratio"] for z in (m,n))
    text.append(f'At the last width increase, median error fell by {pct(g)} against the finest grid '
                f'(provisional) and {pct(h)} against the extrapolation. Only the latter change meets the plateau criterion. '
                'The exact floor diagnosis depends on the reference. Both comparisons show diminishing gains at high cost.')
    if not brief:
        records = []
        for key in a["groups"]["model"]["order"]:
            u,v = (p["groups"]["model"]["rows"][key] for p in (a,b))
            records.append([u["width"],pct(u["error"])+note("",u["provisional"]),u["ref_close"],
                            pct(v["error"])+note("",v["provisional"]),v["ref_close"]])
        text += [table(["Width","Finest peak","Close","Extrapolated peak","Close"],records),
                 "The two reductions were also checked against the triangle inequality for every frame. Both sets of calls and diagnostic controls are included below."]
    return "\n\n".join(text)


def sensitivity(data):
    rows = []
    for key,cfg in data["plan"]["panels"].items():
        for group in ("model","full"):
            g = data["panels"][key]["groups"][group]
            base,alt = g["time"],g["sensitivity"]
            rows.append([label(key,cfg),group,f'{len(base["keys"])} → {len(alt["keys"])}',
                         interval(alt["slope"])+note("",alt["provisional"]),interval(alt["factor"],"×"),
                         alt["factor"]["missing"]])
    return table(["Family","Solver","Points","Screened $s$","Screened time factor","Missing factors"],rows)


def jobs(data):
    return table(["Attempt","Job","GPU","Commit","State","GPU-hours"],
                 [[f'[{x["attempt"]}](runs/{x["attempt"]}/accounting.txt)',x["job"],x.get("gpu",DASH),
                   "`"+x["commit"][:12]+"`",x["state"],f'{x["elapsed"]/3600:.4f}'] for x in data["jobs"]])


def glossary():
    return r"""## Glossary

* A **case** is one sampled initial condition and its physical parameters. A **seed** reproduces the draws. **Development** cases choose the schedule. **Held-out** cases are generated only after that choice.
* A **bank** is an ordered set of spatial functions. **Width** $R'$ is the number used. A **span** is a linear combination of those functions. A **head** maps a short numerical code to coefficients. **Decode** evaluates the resulting field. **Projection** fits the initial state in the chosen space.
* A **level** jointly sets width, the number $m$ of quadrature points used to approximate integrals, and **steps**, the number of time intervals before startup subdivisions. $M$ counts smooth spatial tests before any projection or parity compression. **Time step** is the horizon divided by steps. A **frame** is a requested output field. A **trajectory** contains all frames for a case.
* **NS** means incompressible Navier–Stokes flow. **Shear** is the thin double shear family. **Landau** and **two-stream** denote a damped and a growing kinetic perturbation. A **perturbation** is the difference from equilibrium. The dimension counts spatial and, for Vlasov, velocity coordinates.
* **POD** is proper orthogonal decomposition, which extracts a basis from training snapshots. **LSPG** is least-squares Petrov–Galerkin, a method for choosing the coefficients at each step by minimizing a residual. A **rollout** evolves the model from the initial state. The **strip solver** uses the periodic symmetry of the shear layer to solve on a smaller domain.
* A **full solver** advances the grid state directly. Its name gives the scheme, grid side or spatial × velocity sides, then steps. **CNR** uses Crank–Nicolson with two initial intervals replaced by four implicit half steps. **CNAB2** treats diffusion with Crank–Nicolson and advection with two-step Adams–Bashforth. **RK4** is fourth-order Runge–Kutta. **Strang** alternates transport directions in a symmetric split. Spectral methods use Fourier series.
* **Error / time ratios** are the factors by which the previous level’s error and query time change. **Shared targets** are two error limits reachable on both time fronts. The arrows show looser then tighter limits, costs and the **cheaper solver** at each. **Model ratio** and **full ratio** divide each solver’s tighter cost by its looser cost.
* **Peak** is the median of the per-case largest evolved relative errors. **Worst** is their maximum. **ms** is median query time in milliseconds. **Updates** are median nonlinear iterations over a trajectory. **Outliers** gives case errors over triple the median, then individual times over twice their case median. **Failed** counts invalid cases. **Close** counts cases within ten times estimated reference uncertainty.
* **First valid peak**, **best peak** and **last peak** refer to the first eligible width, the most accurate eligible width and the widest tested bank. **Plateau widths** list levels improving by less than the registered threshold. **Step change** and **rule change** measure how much the widest prediction moves, relative to its error, under additional time or quadrature refinement.
* A **reference** is a finer numerical solution. **Space**, **time** and **velocity** diagnose changes under separate refinements. **Tail** measures energy near the spatial frequency cutoff. **Order** in the reference checks compares successive differences on nested grids. **Provisional** flags a failed reference check or at least one close case. A **plateau** is a small improvement or reversal along the measured ladder. A **floor** is a persistent accuracy limit.
* **Time status** distinguishes the **front** of new best errors as cost rises, **dominated** points with a cheaper or equally cheap alternative at least as accurate, and **excluded** failures. **Points** counts configurations on a given cost front. $p$ is the fitted width order and **local** $p$ uses neighboring levels. $s$ is the cost exponent on a front. A **factor** multiplies cost when the target error halves.
* **Peak range** and **cost range** give endpoints in order of increasing cost. Cost is time in milliseconds, nonlinear iterations or time steps. A **screened** front drops small gains in accuracy and its points column shows the counts before and after that test. A **solver** is a numerical method for approximating the evolving state.
* A **bootstrap draw** samples whole cases with replacement. **Missing** counts draws without a fit, supported halving or common target. A **conditional** range uses only draws where the estimate exists. **Descriptive** slopes summarize observed settings. The shear panel, two-point fits and post-data checks are also descriptive. A dash means unavailable.
* **Checks** counts independently rescored calls across both paths, including development and sensitivity. **Replays** counts independent model decodes. **Max gap** is the largest normalized field or absolute score discrepancy. **Rejected / tried** counts held-out corruption pairs where both tests failed the agreement gate. **Swap min** and **shift min** are the smallest absolute score discrepancies from substituting a different reference case and rotating output times.
* **Attempt** identifies an isolated job directory. **Job** is its scheduler ID, **GPU** the graphics processor, **commit** the source revision and **state** the scheduler outcome. **GPU-hours** are elapsed allocated hours on one device per job, including setup and checks."""


def reports(data,shear):
    plan = data["plan"]
    panels = data["panels"]
    hours = f'{data["elapsed"]/3600:.4f}'
    clean = sum(p["reference"]["failed"]==0 for p in panels.values())
    status = (f'{len(data["jobs"])} Tufts jobs used {hours} GPU-hours in `joint-refinement`. '
              f'{clean} of {len(panels)} panels passed every reference check. '
              'Individual rows also flag proximity to reference uncertainty.')
    audits = [p["audit"] for p in (*panels.values(),*data["dual"].values())]
    checks = sum(a["checks"] for a in audits)
    reps = sum(a["replays"] for a in audits)
    largest = max(a["max"] for a in audits)
    verified = (f'Independent verification covered {checks} score checks and {reps} replays from saved model coefficients. '
                'The dual-reference repeat counts each held-out comparison and replay separately. '
                f'The largest discrepancy was {fmt(largest)}. Both case swaps and cyclic shifts broke agreement '
                'on real held-out data for each model and full solver.')
    history = ("The original local launch guard counted agent prompts. The coordinator replaced it with the shared scope lock. "
               "An initial Burgers smoke lacked a staged decoder source. Both Burgers smoke runs then approached the local time limit and were stopped. "
               "The smaller smoke fixtures passed replay and control checks. Their coarse reference errors, including the invalid Landau smoke trajectories, carry no scientific weight. "
               "The production ladders stayed frozen.")
    caveats = ("The fits are local to these finite menus and the sampled families. The shear results are descriptive. "
               "Timing intervals resample cases on a single device per panel. They omit cross-device uncertainty. "
               "A plateau alone cannot identify the missing spatial directions or prove that a wider bank would help.")
    low,high = panels["n3"]["groups"]["full"]["steps"]["slope"]["ci"]
    ns3 = (hard_support(data)+f' The full solver’s step-slope interval [{low:.2f}, {high:.0f}] is '
           '**uninformative**. In some draws, increasing the step count barely changes error, so fitting '
           'the slope against that tiny change makes the exponent unstable.')
    context = {"n3":ns3,"sh":shear_context(shear)}
    description = ("These halving multipliers summarize descriptive slopes fitted over each solver’s own "
                   "observed error range. The ranges differ, so the factors do not give a like-for-like "
                   "comparison of costs. Use the shared-target times above to compare solvers. Brackets "
                   "show the middle 95% of eligible case-bootstrap draws. A dash means a halving was "
                   "unsupported or the solver performs no nonlinear updates.")
    intro = [
        "# Which solver costs less at the same trajectory error?",
        matched(data),
        "## Absolute time at shared targets",
        "The arrows run from the looser target to half that error. Each time is the lowest measured median in milliseconds for a complete configuration meeting that target on the same GPU, including field decoding. Results are final for these menus except where flagged. The ratios show how much each solver’s measured cost changed. Brackets show the middle 95% of eligible case-bootstrap draws.",
        overlap(data),support(data),
        "![Absolute times at the tighter shared target and descriptive multipliers over each solver’s own range](figures/overview.svg)",
        "We start at the looser endpoint of the shared range. An unchanged cost means the same configuration already met the tighter target. Each bootstrap draw recalculates both targets. Because the cheapest qualifying configuration can change between draws, a percentile range can miss the original estimate, as in the Burgers 2D full ratio. A separate search over all valid settings reproduced the prices.",
        "## Descriptive slopes over each solver’s own range",
        description,summary(data),reading(data),
        "## Where does more resolution stop helping?",
        floors(data),
        "A plateau width gave less than 5% improvement over the preceding level, including reversals. The last columns show the change in the widest trajectory relative to its error after doubling the steps or increasing quadrature alone. The vortex pair flattens at the top. Shear gets worse with every width increase for the original learned bank. Neither individual refinement explains these reversals. The separate shear study found nearly flat errors at larger widths with a replacement bank. Counts of individual cases that worsened are descriptive additions under amendment A4. The provisional Burgers 3D plateau classification changes under the reference check in amendment A5.",
        "## What the fits measure",
        f'Each panel has {plan["dev"]} development and {plan["cases"]} sealed test cases. [The registration](DESIGN.md) and [the menus](plan.json) fix the choices before production. A common step multiplier comes from development errors only. No bank was retrained. '
        'The output mesh is fixed. The exponent measures joint refinement along this particular path, with width as its horizontal axis.',
        r'For scalar fields and velocity, $e=\max_{i>0}\|u_i-u_i^*\|_2/\|u_0^*\|_2$. For Vlasov, $e=\max_i\|f_i-f_i^*\|_2/\|f_i^*-F\|_2$. The asterisk denotes the reference. The registered log–log least-squares fits are',
        r"$$e\propto (R')^{-p},\qquad C\propto e^{-s},\qquad C(e/2)/C(e)=2^s.$$",
        f'The width fit uses every eligible level. Each cost fit uses the nondominated points for its own cost. We resampled paired cases {plan["bootstrap"]} times with seed {plan["seed"]}, recomputing both fronts on each draw. A factor requires an observed error range of at least twofold. No forecast extends past a measured floor.',
        f'Each same-GPU comparison uses {plan["reps"]} synchronized repetitions per case in randomized configuration order after warm-up and a {plan["burn"]} s minimum burn before each block. Cost and error come from the same invocation. We take the median within case and then across cases. Projection, stepping, interpolation and field evaluation count. Compilation, reusable operators, scoring and host transfers do not. Burgers starts from exact initial samples at each method’s native mesh. Each other panel shares device inputs. Compare clocks only within a panel.',
        "Burgers uses the rotated weak span and central finite differences for the full solver. NS uses spectral full solvers, including the periodic strip for shear. In hard NS the bank and head change together, while the head code stays eight-dimensional. Its twelve initial iterations count in time, with three fixed updates per step in the iteration column. Vlasov uses a neural perturbation span and spectral Strang splitting. For NS and Vlasov the weak quadrature operators are assembled offline. Only the Burgers full solver performs nonlinear iterations.",
        "A configuration leaves the fronts if any case has nonfinite output, fails solver checks or exceeds unit peak error. The plateau flag means less than 5% improvement or a reversal. The widest-bank probes report the median across cases of the peak trajectory change divided by the original case error. Changes below 10% count as small. These probes never enter the fits.",
        "The per-family plots use logarithmic axes. Connected points on the right form the measured time fronts. The model tables include all levels, the full tables the time fronts. [Fitted JSON](checks/fits.json) retains all configurations, including excluded ones."
    ]
    main = intro + [panel(k,panels[k],cfg,context.get(k,"")) for k,cfg in plan["panels"].items()]
    main += ["## Sensitivity to near-ties in time fronts",
             "This descriptive analysis was added after examining the NS 2D panels. The strict front counted extremely small decreases among the vortex solver’s finest errors. A slower setting can then shift the estimated cost exponent despite little improvement. [Amendment A1](DESIGN.md) requires each new decrease to exceed both 1% of the last retained error and twice the median estimated reference uncertainty. The same screen runs on each case draw. Points show the change in front size. The registered tables above remain the primary analysis.",
             sensitivity(data),
             "### Same targets near the most accurate shared result",
             "This descriptive comparison was added after examining the NS 2D and Landau results. It uses the best median error both solvers can attain as the tighter target and twice that value as the looser target. It preserves the same eligibility and paired resampling rules. See amendment A2 in the registration.",
             overlap(data,"tight"),
             reference_sensitivity(data),
             "## Verification and execution", status,verified,
             r'The agreement threshold is $10^{-8}$. We reopened coefficients and reconstructed fields by host matrix multiplication for Burgers, independent Fourier evaluation for NS and a second neural evaluation for Vlasov. Full solver fields used a separate sum-of-squares reduction. Each negative control uses another case’s reference or shifts the evolved frames by one place.',
             evidence(data),jobs(data),
             "Every accepted job printed `jax_backend=gpu` and used 64-bit arithmetic with highest matmul precision. Input, log and result hashes, scheduler accounting and removal receipts are archived under [runs](runs/). The [independent fit check](crosscheck.py) uses separate medians, sorting, least squares and quantiles to verify the width and time estimates from the per-invocation arrays. The [coordinator’s independent calculation](coordination/verify/recompute.py) reproduced the shared-target times from the archived runs.",
             exclusions(data),history,"## Limits and open questions",caveats,glossary()]
    entry = ["## 2026-12-18","### Joint refinement at fixed output resolution",
             "Branch `exp/2026-12-18-joint-refinement`, lane `experiments/joint-refinement/`. "+status,
             matched(data),overlap(data),ns3,description,summary(data),reading(data),floors(data),context["sh"],
             reference_sensitivity(data,True).replace("### Burgers","#### Burgers"),
             "#### Joint refinement checks and limitations",jobs(data),verified,exclusions(data),history,caveats,
             "See `experiments/joint-refinement/DESIGN.md`, `REPORT.md` and `checks/fits.json` for the registration, interpretation and raw-result links."]
    # The coordinator pastes this entry into the project-root log.
    handoff = ("\n\n".join(entry)+"\n").replace("](runs/","](experiments/joint-refinement/runs/").replace("](checks/","](experiments/joint-refinement/checks/")
    return {"REPORT.md":("\n\n".join(main)+"\n").encode(),"LAB-LOG-ENTRY.md":handoff.encode()}


def main():
    data = json.loads(Path("checks/fits.json").read_text())
    builds = reports(data,json.loads(Path("checks/ns2d-width.json").read_text()))
    builds["figures/overview.svg"] = overview(data)
    for k,cfg in data["plan"]["panels"].items():
        builds[f"figures/{k}.svg"] = draw(k,data["panels"][k],cfg)
    for filename,blob in builds.items():
        path = Path(filename)
        if "--check" in sys.argv:
            assert path.read_bytes()==blob,filename
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(blob)
    print("Byte comparison passed" if "--check" in sys.argv else "Generated",len(builds),"artifacts")


if __name__=="__main__":
    main()
