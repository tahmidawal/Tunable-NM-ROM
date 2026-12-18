"""Regenerate the accepted v1 documents and the harder-family report from verified JSON."""
import argparse
import json
import math
from pathlib import Path
from curves import curves

HERE = Path(__file__).resolve().parent
def ok(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def f(x, d=2):
    return f'{x:.{d}f}' if ok(x) else '—'


def pct(x, d=3):
    return f'{100 * x:.{d}g}%' if ok(x) else '—'


def sci(x, d=2):
    return f'{x:.{d}e}' if ok(x) else '—'


def ci(c, d=3):
    return f'[{f(c[0], d)}, {f(c[1], d)}]' if c and ok(c[0]) and ok(c[1]) else '—'


def ms(x):
    return f'{1e3 * x:.3g}' if ok(x) else '—'

def tab(head, rows):
    esc = lambda c: str(c).replace('|', '\\|')
    out = ['| ' + ' | '.join(esc(c) for c in head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    for r in rows:
        assert len(r) == len(head), (head, r)
        out.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    return '\n'.join(out)


def series(a,fmt=str):
    return ", ".join(fmt(x) for x in a) or "—"


def estimate(z):
    if not z or not ok(z["slope"]):
        return "insufficient qualified points"
    return f'{f(z["slope"],4)} {ci(z["ci"],4)}'


def build(F):
    P = F["plan"]
    q1,q2,q3,q4,q5,q6 = [F[f"q{i}"] for i in range(1,7)]
    inv = F["inventory"]
    core,mesh,repeat = inv["core2"],inv["mesh1"],inv["mesh2"]
    confirm = F["confirmation"]
    def cost(method,stage,panel=q5,axis="n"):
        row = next((v for v in panel if v.get("stage")==stage and v["method"]==method and v["axis"]==axis),None)
        return estimate(row)+(" (descriptive)" if row and row["descriptive"] else "")
    flat = "flat" if q2["fit"]["flat"] else "flatness not established"
    decision = "time and solver checks passed" if q4["converged"] else "descriptive only, convergence check failed"
    summary = [
        f'**Full order.** The registered CN/AB time order was {estimate(q1["fit"])}. '
        f'The three finest qualified steps gave {estimate(q1["sensitivity"])} (post-data sensitivity). '
        f'The equal-step spectral errors at the two ends of the mode ladder were '
        f'{sci(q1["space"][0]["median"])} and {sci(q1["space"][-1]["median"])}.',
        f'**Output mesh.** The error slope in $h$ was {estimate(q2["fit"])} ({flat}). '
        f'The median errors were {series(q2["fit"]["median"],pct)} in increasing mesh order.',
        f'**Model time order.** For widths {series(P["widths"])}, the tight-solve orders were '
        + " / ".join(estimate(row) for row in q3 if row["level"]=="tight") + ".",
        f'**Width.** The all-width rate was {estimate(q4["fit"])} ({decision}). '
        f'The median errors at the finest step were {series(q4["fit"]["median"],pct)}.',
        f'**Query cost.** The fitted exponents in $n$ were {cost("fom","query")} for CN/AB, '
        f'{cost("model","evolve")} for reduced evolution, {cost("model","decode")} for decode and transfer, '
        f'and {cost("model","query")} for the complete model query. '
        f'The post-data CN/AB repeat gave {cost("fom","query",confirm["cost"])} in $n$ '
        f'and {cost("fom","query",confirm["cost"],"steps")} in step count.',
        f'**Quadrature.** Distance to the finest shifted rule had finite-range slope {estimate(q6["fit"])} in $m$.'
    ]
    jobs = ", ".join(f'{a} ({v["job"]}, {v["gpu"].split(",")[0]})' for a,v in inv.items())
    charge = f'{F["seconds"]} allocated GPU-seconds ({F["seconds"]/3600:.4f} GPU-hours)'
    failures = " ".join(f'Job {x["job"]} ({x["attempt"]}, {x["seconds"]} GPU-seconds) stopped when two norm calculations '
                        f'differed by {sci(x["gap"],4)} on an unidentified classical candidate. Its measurements are excluded. '
                        'Amendment A1 retained the same rejection threshold and allowed the retry to finish other candidates.'
                        for x in F["failed"])
    failures += (f' The retry excluded {sum(v["rejected"] for v in q1["comparators"])} comparator observations for score disagreement, '
                 f'{sum(v["nonfinite"] for v in q1["comparators"])} for nonfinite values and '
                 f'{sum(v["fail"]-v["rejected"]-v["nonfinite"] for v in q1["comparators"])} for reference uncertainty.')
    gate = (f'Independent reconstruction covered {sum(v["rollouts"] for v in inv.values())} saved model trajectories. '
            f'The largest model score discrepancy was {sci(max(v["model_gap"] for v in inv.values()),3)}. '
            f'Including classical comparisons that passed the arithmetic check, the maximum was {sci(max(v["worst"] for v in inv.values()),3)}. '
            f'The smallest discrepancies after swapping cases and shifting output times were '
            f'{sci(min(v["negative_min"][0] for v in inv.values()))} and '
            f'{sci(min(v["negative_min"][1] for v in inv.values()))}. '
            f'The largest absolute change from the archived matching development scores was {sci(max(core["reproduction"]))}.')
    caveats = (f'Across {len(inv)} accepted jobs, {sum(len(v["invalid"]) for v in inv.values())} saved model rollouts missed stationarity, '
               f'{sum(len(v["reference_failed"]) for v in inv.values())} model scores missed the reference check and '
               f'{sum(len(v["tolerance_failed"]) for v in inv.values())} paired solves missed the tolerance check. '
               f'{sum(x.get("descriptive",False) for x in q5)} primary timing fits and '
               f'{sum(x.get("descriptive",False) for x in confirm["cost"])} repeat fits are descriptive under the drift and accuracy rules.')
    limits = ("Only development cases were used. Output sampling holds the projected bank fixed. The shifted quadrature "
              "is assembled offline. Transfer to new families, rebuilding the bank per mesh and the cost of direct online "
              "point evaluation remain open. The harder family was outside this registration.")
    L = []
    w = L.append
    w("# Convergence and query cost for the original three-dimensional Navier–Stokes family")
    w("These results are final for the registered development study. Brackets give paired case-bootstrap intervals. "
      "Timing or convergence checks that limit a claim are identified beside the estimate.")
    w("\n".join("- "+s for s in summary))
    w("![Case medians for the six registered questions](curves.svg)")
    w("## What was held fixed")
    w(f'The unforced periodic two-vortex problem uses development seed {P["seed"]}, with {P["core"]["cases"]} cases for '
      f'the solver and quadrature study and the first {P["mesh"]["cases"]} for mesh and timing. '
      f'The frozen coordinate network trained on seed {P["training_seed"]} supplies an ordered bank on ${P["base"]}^3$. '
      f'The model fits the implicit midpoint residual jointly over the prefix coefficients and a moving frame. '
      f'The smallest set of solenoidal Fourier tests seeing at least {pct(P["eta"])} of each column is compressed '
      f'offline at relative singular-value cutoff {sci(P["compression"],0)}. The residual omits row scaling.')
    w(r'The error is $e=\max_{0<t\le T}\|u(t)-u_{\rm ref}(t)\|_2/\|u_{\rm ref}(0)\|_2$'
      +f' with $T={P["T"]}$. The time and width study uses every reduced step. Mesh comparisons use every '
      f'{P["T"]/P["steps"][0]:g} and timed queries use the five evolved fields. '
      f'Fits use least squares on log medians and log abscissae. Each 95% interval uses {F["bootstrap"]} paired '
      f'case resamples with seed {F["seed"]}. The primary fits were registered before production. '
      'The amendments identify post-data analyses. Intervals describe case variation on this sample.')
    w("## Q1. Fourier resolution and time order")
    w(f'The spatial comparison pads each dealiased Fourier solution to ${max(P["meshes"])}^3$ at the same '
      f'{P["mesh"]["ref"]} steps. The table shows errors by mode count without a spatial power fit.')
    w(tab(["$N$","largest frequency per axis","cases","median error","95% interval","worst error"],
          [[x["N"],x["cutoff"],x["n"],sci(x["median"]),series(x["ci"],sci),sci(x["worst"])] for x in q1["space"]]))
    w(f'The ${P["base"]}^3$ time reference used {P["core"]["ref"]} steps. Doubling them changed the solution by at most '
      f'{sci(q1["refmax"])}. The order in $\\Delta t$ was **{estimate(q1["fit"])}** using step counts {series(q1["steps"])}. '
      'Rows failing the reference check on any case are excluded from this fit.')
    w(tab(["steps","median error","95% interval","worst error","reference failures"],
          [[x["k"],sci(x["median"]),series(x["ci"],sci),sci(x["worst"]),x["fail"]] for x in q1["time"]]))
    if q1["sensitivity"]:
        w(f'The successive orders on the qualified points were {series(q1["fit"]["pair"],lambda x:f(x,3))}. '
          f'The large first drop makes the registered order sensitive to the coarsest step. '
          f'Using only {series(q1["steps"][-3:])} steps gives **{estimate(q1["sensitivity"])}** '
          '(post-data sensitivity, A2). The finer pairs are the more relevant evidence for second-order behavior.')
    w(f'The §7 comparison takes ${P["base"]}^3$ input, restricts it spectrally, then pads the result to that grid. '
      'The second-order solver is CN/AB on the same Fourier discretization. RK4 is the other integrator. '
      'There is no separate iterative full-order method in this problem. Each cell gives the median qualified error '
      'as a percentage. Parentheses count excluded cases, including any nonfinite trajectories.')
    for method,title in [("cnab2","Second-order CN/AB"),("rk4","Fourth-order Runge–Kutta")]:
        by = {(x["N"],x["k"]):x for x in q1["comparators"] if x["method"]==method}
        def cell(x):
            return pct(x["median"]) + (f' ({x["fail"]} excluded, descriptive)' if x["fail"] else "")
        w("### "+title)
        w(tab(["$N$"]+[f"{k} steps" for k in P[method]],[[n]+[cell(by[n,k]) for k in P[method]] for n in P["comparators"]]))
    w(f'Under post-data amendment A1, {sum(v["rejected"] for v in q1["comparators"])} comparator rows failed the score check. Nonfinite comparator trajectories totaled {sum(v["nonfinite"] for v in q1["comparators"])}. '
      'Per-configuration intervals, maxima and exclusions are in `checks/fits.json`.')
    w("Passing the arithmetic and reference checks does not guarantee a useful solution. Some trajectories diverged. "
      "The post-data count above unit relative error (A2) includes every such observation in the reported medians.")
    w(tab(["method","qualified","error above unity","worst qualified error","nonfinite","score mismatch","reference failures"],
          [[method,sum(v["n"] for v in rows),sum(v["above_one"] for v in rows),
            sci(max((v["worst"] for v in rows if v["n"]),default=None)),sum(v["nonfinite"] for v in rows),
            sum(v["rejected"] for v in rows),sum(v["fail"]-v["nonfinite"]-v["rejected"] for v in rows)]
           for method in ("cnab2","rk4") for rows in [[v for v in q1["comparators"] if v["method"]==method]]]))
    w("## Q2. Error against output resolution")
    w(f'The full-width tight solution with {P["steps"][0]} steps was sampled on each output grid. '
      f'Each reference was solved natively with {P["mesh"]["ref"]} steps and checked with twice as many. '
      f'The slope in $h=1/N$ is **{estimate(q2["fit"])}** on {q2["fit"]["n"]} common cases ({flat}). '
      'Flatness requires the entire interval inside $[-0.1,0.1]$.')
    w(tab(["$N$","initial median","evolved median","95% interval","worst","max step check","max tail"],
          [[v["N"],pct(v["initial"]),pct(v["median"]),series(v["ci"],pct),pct(v["worst"]),sci(v["gap"]),sci(v["tail"])] for v in q2["mesh"]]))
    w(('Both fine grids passed' if q2["tail_pass"] else 'At least one fine grid failed')+
      ' the spectral-tail check. The tail is the fraction in norm outside 80% of the retained per-axis cutoff, '
      'maximized over cases and times. Its threshold is $10^{-5}$. These are same-grid errors, including on the coarsest mesh.')
    s = q2["sensitivity"]
    w(f'The coarsest mesh has the largest reference tail. The slope on side lengths {series(P["meshes"][1:])} alone '
      f'was {sci(s["slope"],3)} [{series(s["ci"],sci)}] (post-data sensitivity, A3). The four-grid test remains primary.')
    w("## Q3. Time self-convergence")
    w(f'Step counts were {series(P["steps"])}. Stationarity tolerances were '
      + ", ".join(f'{k} {v:g}' for k,v in P["tolerances"].items())+
      r'. A pair qualifies when the median distance at common evolved times satisfies '
      r'$\tilde d\ge 10\max(\tilde s_{\rm coarse},\tilde s_{\rm fine})$. Each resample repeats this test. '
      'At least two qualifying pairs are needed. The order is empirical.')
    w(tab(["width","level","valid cases","qualified","median pair orders","fitted order [95%]","short draws"],
          [[v["r"],v["level"],v["n"],"".join("Y" if x else "–" for x in v["ok"]),
            series([f(z,3)+("" if v["ok"][i] and v["ok"][i+1] else "†") for i,z in enumerate(v["pair"])]),
            estimate(v),pct(v["short"])] for v in q3]))
    w("Each Y denotes a qualified pair in coarse-to-fine order. A dagger marks an order using an unqualified distance. "
      "Short draws have too few pairs. The interval uses the remaining draws.")
    w(tab(["width","level","median distances","ten times larger endpoint contamination"],
          [[v["r"],v["level"],series(v["median"],sci),series(v.get("threshold",[]),sci)] for v in q3]))
    w("## Q4. Width and the remaining error")
    w(f'The all-width log slope at {max(P["steps"])} steps is **{estimate(q4["fit"])}** on {q4["fit"]["n"]} cases '
      f'({decision}). Both the median error change and the median displacement after tightening the solve must be '
      'less than 1% of the finest tight error. All prefixes selected the same test count. The compression rank varied.')
    widths = core["setup"]["widths"]
    w(tab(["width","tests","retained rows","median error","change","anchor distance","solver share","passed"],
          [[v["r"],widths[str(v["r"])]["M"],widths[str(v["r"])]["rows"],pct(v["e"]),pct(v["change"]),
            sci(v["distance"]),pct(v["solver"]),"yes" if v["ok"] else "no"] for v in q4["anchors"]]))
    w(tab(["width","level","median error by increasing step count","worst error","valid cases"],
          [[r,l,series([v["median"] for v in block],pct),series([v["worst"] for v in block],pct),series([v["n"] for v in block])]
           for r in P["widths"] for l in ("prod","tight") for block in [[v for v in q4["total"] if v["r"]==r and v["level"]==l]]]))
    w("## Q5. Warm query cost")
    w(f'Primary times came from job {mesh["job"]} on one {mesh["gpu"].split(",")[0]}. Each query returns six fields to the host. '
      f'The mesh ladder uses {P["cost_steps"][-1]} CN/AB steps on native input and {P["cost_steps"][0]} model steps with fixed '
      f'${P["base"]}^3$ input. These slopes describe scaling under different input and step contracts. '
      f'The step ladder uses ${P["base"]}^3$ for both. We retain all {P["reps"]} repetitions and take the median of per-case medians.')
    for axis,desc,points in [("n","Grid points",P["meshes"]),("steps","Step count",P["cost_steps"])]:
        w("### "+desc)
        w(("Mesh side lengths" if axis=="n" else "Step counts")+" in order are "+series(points)+".")
        w(tab(["method","stage","cases","median times (ms)","slope [95%]","max drift","outliers / calls","reference failures","status"],
          [[v["method"],v["stage"],v["n"],series(v["median"],ms),estimate(v),f(max(v["drift"]),3),f'{v["outliers"]} / {v["calls"]}',
            v["ref_fail"],"descriptive" if v["descriptive"] else "qualified"] if v["n"] else [v["method"],"—",0,"—","—","—","—","—","no valid cases"]
           for v in q5 if v["axis"]==axis]))
    w('Input includes upload and projection. Decode includes host transfer. Query is the measured elapsed time. '
      'Drift compares the first and last round medians of complete queries as larger divided by smaller. '
      'Drift above 1.10 or any unresolved timed error makes the associated fit descriptive. '
      'Outliers exceed twice their case median. Each timed call supplied its own accuracy measurement.')
    w("The near-zero evolution slope reflects a fixed reduced solve. The larger fields still have to be formed and transferred. "
      "At the largest output size this accounts for most of the complete model latency. The different step counts and input "
      "resolutions preclude an equal-accuracy speedup claim from these ladders.")
    w("### Post-data confirmation with a finer reference (A3)")
    k = repeat["reference_steps"]
    w(f'The original reference check failed for every full-order call at {P["cost_steps"][-1]} steps. '
      f'Job {repeat["job"]} repeated the whole panel on a single {repeat["gpu"].split(",")[0]} with {k} reference steps '
      f'checked against {2*k}. The largest half-step discrepancy was {sci(max(x["gap"] for x in confirm["mesh"]["mesh"]))}. '
      f'The maximum absolute change in a model error was {sci(confirm["model_error_change"])}. '
      'Both fine-grid tail checks '+('passed' if confirm["mesh"]["tail_pass"] else 'did not pass')+
      '. Each timing slope uses only this repeat allocation.')
    w(tab(["axis","method","stage","cases","median times (ms)","slope [95%]","max drift","outliers / calls","reference failures","status"],
          [[v["axis"],v["method"],v["stage"],v["n"],series(v["median"],ms),estimate(v),f(max(v["drift"]),3),
            f'{v["outliers"]} / {v["calls"]}',v["ref_fail"],"descriptive" if v["descriptive"] else "qualified"]
           if v["n"] else [v["axis"],v["method"],"—",0,"—","—","—","—","—","no valid cases"] for v in confirm["cost"]]))
    w("## Q6. Shifted off-mesh quadrature")
    w(f'At full width with {P["steps"][0]} tight steps the fitted slope in $m$ was **{estimate(q6["fit"])}** '
      f'over {q6["fit"]["n"]} cases. The fixed compressed test space isolates changes in quadrature. '
      f'The finest rule has ${max(P["quad"])}^3$ shifted points. Its tested tensor agreed with the original grid tensor '
      f'to {sci(core["setup"]["tensor_gap"])} relative. The finite Fourier series is integrated exactly once the rule resolves '
      'all product modes. This slope describes only the sampled range.')
    w(tab(["points $m$","median to finest","worst to finest","median to next","successive slope"],
          [[int(x),sci(y),sci(z),sci(a["median"]),f(b,3)] for x,y,z,a,b in zip(q6["fit"]["x"],q6["fit"]["median"],
              q6["fit"]["worst"],q6["adjacent"],q6["fit"]["pair"]+[None])]))
    w("## Verification and limits")
    w(failures)
    w(f'The jobs used {charge}. '+gate)
    w(tab(["attempt","job","GPU","source","seconds","rollouts","scores","max replay gap","swap","time shift","Jacobian gap"],
          [[a,v["job"],v["gpu"].split(",")[0],v["commit"][:10],v["seconds"],v["rollouts"],v["scores"],sci(v["worst"]),
            *map(sci,v["negative_min"]),sci(v["jacobian"])] for a,v in inv.items()]))
    w(caveats+" The reference limit is $\\min(10^{-5},0.01e)$ and the solver check uses $\\min(10^{-6},0.01e)$. "
      "Checks compare all frames with independent Fourier reconstruction from saved coefficients and accumulated translations. "
      "The swapped-case and shifted-time controls must each exceed $10^{-9}$. "
      "Acceptance binds the git sources, input bank, GPU logs, job identities, result JSON and coefficient files by SHA256.")
    w(limits)
    w("## Glossary")
    w("\n".join("- **"+term+"** "+definition for term,definition in [
        ("Case and cohort","A case is one initial field and viscosity. The cohort is the set of cases tested together."),
        ("$N$, $n$, $h$","Points along one side, total grid points $N^3$, and grid spacing $1/N$."),
        ("Fourier cutoff","Largest retained frequency in each direction. Dealiasing removes frequencies whose products could wrap into the solution."),
        ("CN/AB and RK4","Crank–Nicolson diffusion with Adams–Bashforth advection, and fourth-order Runge–Kutta. FOM denotes the full grid solver."),
        ("Span and width","The solution is a linear combination of a prefix of the learned functions. Its width counts the functions."),
        ("Tests and retained rows","Smooth divergence-free fields measure the equation error. Compression keeps a smaller set of combinations of those measurements."),
        ("Step, anchor and level","A step advances time by $\\Delta t$. The anchors are the two finest step sizes. Prod, tight and control denote increasingly strict solver tolerances."),
        ("Stationarity and contamination","Stationarity checks the normalized gradient of the residual objective. Contamination is the change after a tighter solve at the same step."),
        ("Distance and solver share","Maximum relative field difference over aligned evolved times. Solver share divides the tight-to-control distance by the finest error."),
        ("Median, worst and interval","Middle and largest observed values. Brackets give the middle 95% of estimates obtained by resampling cases with replacement."),
        ("Order and slope","Change in log error, distance or time per unit change in the log of the stated variable. A pair order uses consecutive distances."),
        ("Timing stages","Evolution advances coefficients and shifts. Decode forms output fields. A warm call uses compiled code and prepared operators."),
        ("Quadrature and tensor","A weighted sum over shifted points integrates advection. Its quadratic coefficients form the stored tensor."),
        ("Replay and Jacobian gaps","Largest score discrepancy on reconstruction and relative derivative discrepancy against finite differences. Swap and time shift are deliberate mismatches."),
        ("Qualified and descriptive","A qualified estimate passes the stated checks. A descriptive fit is shown with its limitation and cannot support a performance claim."),
        ("Provenance","The attempt identifies a job directory, source identifies its git revision, and seconds measure allocated GPU time. A dash means no estimate.")
    ]))
    log = ["## 2026-12-17","### Original-family Navier–Stokes convergence and cost",
           f'Lane `exp/2026-12-17-conv-ns3d` under `experiments/conv-ns3d/`. Accepted Tufts `conv-ns3d` jobs were {jobs}. '
           f'The lane used {charge} including failed attempts.',
           "\n".join("- "+s for s in summary),failures,gate+" "+caveats,
           f'The {mesh["reference_steps"]}-step reference missed the accuracy check for the full-order timing ladder. '
           f'The post-data repeat used {k} reference steps checked against {2*k}. Its largest reference change was '
           f'{sci(max(x["gap"] for x in confirm["mesh"]["mesh"]))}. Primary and repeat times were fitted separately.',
           "The paper used a stored advection tensor. This study assembled it by shifted quadrature and checked its resolved limit. "
           "No paper measurement was retracted. "+limits,
           "The archives, generated `REPORT.md` and `checks/fits.json` are in the lane. The remote job directories were checksum-verified and removed."]
    return {"REPORT.md":"\n\n".join(L)+"\n","LAB-LOG-ENTRY.md":"\n\n".join(log)+"\n","curves.svg":curves(F)}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    from v2.render import render
    original=build(json.loads((HERE/"checks/fits.json").read_text()))
    reports=render(json.loads((HERE/"v2/checks/combined.json").read_text()))
    reports["REPORT-v1.md"]=original["REPORT.md"]
    reports["LAB-LOG-ENTRY-v1.md"]=original["LAB-LOG-ENTRY.md"]
    reports["LAB-LOG-ENTRY.md"]=original["LAB-LOG-ENTRY.md"]+"\n"+reports["LAB-LOG-ENTRY.md"]
    reports["curves.svg"]=original["curves.svg"]
    for name,text in reports.items():
        path = HERE/name
        if args.check:
            if path.read_bytes()!=text.encode():
                raise SystemExit(f"stale {name}")
            print("verified",name)
        else:
            path.write_bytes(text.encode())
            print("wrote",name)
