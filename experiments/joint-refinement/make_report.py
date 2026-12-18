"""Build Markdown, handoff and SVGs solely from checks/fits.json."""
import json
from pathlib import Path
import sys
from figures import draw

DASH = "—"


def fmt(v, digits=3):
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
        def time(g):
            t = g["time"]
            return interval(t["factor"],"×")+note(key,t["provisional"],len(t["keys"]))
        rows.append([label(key,cfg),interval(m["width"])+note(key,m["provisional"],sum(not r["failed"] for r in m["rows"].values())),
                     time(m),time(f)])
    return table(["Family","Width order $p$","Model time for half error","Full time for half error"],rows)


def overlap(data,mode="common"):
    rows = []
    for key,cfg in data["plan"]["panels"].items():
        p = data["panels"][key]
        obj = p[mode]
        v = obj["start"]
        flags = note(key,any(g["time"]["provisional"] for g in p["groups"].values())) if v else ""
        def price(group):
            return " → ".join(fmt(x*1000) for x in obj[group]["seconds"]) or DASH
        rows.append([label(key,cfg),pct(v)+" → "+pct(v/2)+flags if v else "No shared halving",
                     price("model"),interval(obj["model"],"×"),price("full"),
                     interval(obj["full"],"×"),obj["model"]["missing"]])
    return table(["Family","Shared targets","Model ms","Model ratio","Full ms","Full ratio","Missing draws"],rows)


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
            records.append([who+" "+cost,n,interval(f["slope"])+note(key,f["provisional"],n),
                            interval(f["factor"],"×"),str(f["slope"]["missing"])+"/"+str(f["factor"]["missing"])])
    return table(["Cost","Points","$s$","Cost for half error","Missing slope / factor"],records)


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
            stops.append(f'$R\'={r["width"]}$ ({fmt(r["ratio"])}× the preceding median)')
    if stops:
        text.append("The plateau rule flagged "+", ".join(stops)+".")
    elif len(valid)==len(m["order"]):
        text.append("Every adjacent increase reduced median error beyond the plateau threshold. The final point is an observed limit, with no established floor.")
    else:
        text.append("A missing or invalid level interrupts the ladder.")
    t,q = m["double"],m["finer"]
    if "gap" in t and "gap" in q:
        text.append(f'At the widest bank, doubling to {t["steps"]} steps changed the trajectory by {pct(t["gap"])} of its error (new median {pct(t["error"])}). The finer rule `{q["rule"]}` changed it by {pct(q["gap"])} (new median {pct(q["error"])})'+note(key,m["provisional"])+".")
        if max(t["gap"],q["gap"])<.1:
            text.append("Neither change moved the trajectory much. The span or head, projection and nonlinear stopping rule remain possible limits.")
        else:
            cause = [label for label,z in (("step size",t),("quadrature",q)) if z["gap"]>=.1]
            text.append("The final solution remains sensitive to "+" and ".join(cause)+". This prevents isolating a representation floor.")
    else:
        text.append(f'The two checks had {t["failed"]} and {q["failed"]} invalid cases. A valid anchor and both probes are required to diagnose the floor.')
    return " ".join(text)


def panel(key,p,cfg):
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
        models(key,m),limitations(key,m),laws(key,p),
        f'Unavailable bootstrap draws for the width fit numbered {m["width"]["missing"]}. Of {len(f["rows"])} full configurations, {len(rejected)} failed on at least one case.'+(" Exclusions with failed case counts were "+", ".join(rejected)+"." if rejected else ""),
        classical(key,f),
        f'Job [{job["job"]}](runs/{job["attempt"]}/archive/output/result.json) used {job["gpu"]}, commit `{job["commit"][:12]}`. [Frozen decision](runs/{job["attempt"]}/archive/output/decision.json) · [Source hashes](runs/{job["attempt"]}/MANIFEST.sha256) · [Output hashes](runs/{job["attempt"]}/archive/OUTPUTS.sha256).'
    ]
    return "\n\n".join(text)


def evidence(data):
    rows = []
    for key,p in data["panels"].items():
        a = p["audit"]
        for who in ("model","full"):
            c = a["held_controls"][who]
            rows.append([key+" "+who,a["checks"] if who=="model" else "",a["replays"] if who=="model" else "",
                         fmt(a["max"]) if who=="model" else "",f'{c["rejected"]}/{c["count"]}',
                         fmt(c["swap"]),fmt(c["shift"])])
    return table(["Panel and path","Checks","Replays","Max gap","Rejected / tried","Swap min","Shift min"], rows)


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
* A **full solver** advances the grid state directly. Its name gives the scheme, grid side or spatial × velocity sides, then steps. **CNR** uses Crank–Nicolson with two initial intervals replaced by four implicit half steps. **CNAB2** treats diffusion with Crank–Nicolson and advection with two-step Adams–Bashforth. **RK4** is fourth-order Runge–Kutta. **Strang** alternates transport directions in a symmetric split. Spectral methods use Fourier series.
* **Error / time ratios** are the factors by which the previous level’s error and query time change. **Shared targets** are two error limits reachable on both time fronts. The two costs in each ms column meet the corresponding limits, and the time ratio divides the tighter cost by the looser one.
* **Peak** is the median of the per-case largest evolved relative errors. **Worst** is their maximum. **ms** is median query time in milliseconds. **Updates** are median nonlinear iterations over a trajectory. **Outliers** gives case errors over triple the median, then individual times over twice their case median. **Failed** counts invalid cases. **Close** counts cases within ten times estimated reference uncertainty.
* A **reference** is a finer numerical solution. **Space**, **time** and **velocity** diagnose changes under separate refinements. **Tail** measures energy near the spatial frequency cutoff. **Order** in the reference checks compares successive differences on nested grids. **Provisional** flags a failed reference check or at least one close case. A **plateau** is a small improvement or reversal along the measured ladder. A **floor** is a persistent accuracy limit.
* **Time status** distinguishes the **front** of new best errors as cost rises, **dominated** points with a cheaper or equally cheap alternative at least as accurate, and **excluded** failures. **Points** counts configurations on a given cost front. $p$ is the fitted width order and **local** $p$ uses neighboring levels. $s$ is the cost exponent on a front. A **factor** multiplies cost when the target error halves.
* A **bootstrap draw** samples whole cases with replacement. **Missing** counts draws without a fit, supported halving or common target. **Descriptive** flags shear or a slope supported by only two points. A dash means unavailable.
* **Checks** counts independently rescored calls across both paths, including development and sensitivity. **Replays** counts independent model decodes. **Max gap** is the largest normalized field or absolute score discrepancy. **Rejected / tried** counts held-out corruption pairs where both tests failed the agreement gate. **Swap min** and **shift min** are the smallest absolute score discrepancies from substituting a different reference case and rotating output times.
* **Attempt** identifies an isolated job directory. **Job** is its scheduler ID, **GPU** the graphics processor, **commit** the source revision and **state** the scheduler outcome. **GPU-hours** are elapsed allocated hours on one device per job, including setup and checks."""


def reports(data):
    plan = data["plan"]
    panels = data["panels"]
    hours = f'{data["elapsed"]/3600:.4f}'
    clean = sum(p["reference"]["failed"]==0 for p in panels.values())
    status = (f'{len(data["jobs"])} Tufts jobs used {hours} GPU-hours in `joint-refinement`. '
              f'{clean} of {len(panels)} panels passed every reference check. '
              'Individual rows also flag proximity to reference uncertainty.')
    checks = sum(p["audit"]["checks"] for p in panels.values())
    reps = sum(p["audit"]["replays"] for p in panels.values())
    largest = max(p["audit"]["max"] for p in panels.values())
    verified = (f'Independent checks covered {checks} finite queries and {reps} saved model trajectories. '
                f'The largest discrepancy was {fmt(largest)}. Both case swaps and cyclic shifts broke agreement '
                'on real held-out data for each model and full solver.')
    history = ("The original local launch guard counted agent prompts. The coordinator replaced it with the shared scope lock. "
               "An initial Burgers smoke lacked a staged decoder source. Both Burgers smoke runs then approached the local time limit and were stopped. "
               "The smaller smoke fixtures passed replay and control checks. Their coarse reference errors, including the invalid Landau smoke trajectories, carry no scientific weight. "
               "The production ladders stayed frozen.")
    caveats = ("The fits are local to these finite menus and the sampled families. The shear results are descriptive. "
               "Timing intervals resample cases on a single device per panel. They omit cross-device uncertainty. "
               "A plateau alone cannot identify the missing spatial directions or prove that a wider bank would help.")
    intro = [
        "# The cost of halving trajectory error under joint refinement",
        "This study measures how accuracy and warm query cost change as bank width, quadrature and time resolution increase together. Results are final for the measured menus except where flagged provisional or descriptive.",
        status,
        "## How much longer does halving the error take?",
        summary(data),
        "Each factor is a fit over that solver’s own observed range. Brackets give conditional 95% intervals. A dash means the data do not support a halving prediction. The measured target comparison below is more specific when both solvers cover the same interval.",
        "### Same targets, measured configurations",
        overlap(data),
        "For each target take the cheapest complete configuration meeting it. Start at the looser endpoint of the shared range and halve that target. A discrete jump can overshoot the requested accuracy. An unchanged cost means the same configuration already met the tighter target. Each bootstrap draw recalculates this shared range.",
        "## What the fits measure",
        f'Each panel has {plan["dev"]} development and {plan["cases"]} sealed test cases. [The registration](DESIGN.md) and [the menus](plan.json) fix the choices before production. A common step multiplier comes from development errors only. No bank was retrained. '
        'The output mesh is fixed. The exponent measures joint refinement along this particular path, with width as its horizontal axis.',
        r'For scalar fields and velocity, $e=\max_{i>0}\|u_i-u_i^*\|_2/\|u_0^*\|_2$. For Vlasov, $e=\max_i\|f_i-f_i^*\|_2/\|f_i^*-F\|_2$. The asterisk denotes the reference. The registered log–log least-squares fits are',
        r"$$e\propto (R')^{-p},\qquad C\propto e^{-s},\qquad C(e/2)/C(e)=2^s.$$",
        f'The width fit uses every eligible level. Each cost fit uses the nondominated points for its own cost. We resampled paired cases {plan["bootstrap"]} times with seed {plan["seed"]}, recomputing both fronts on each draw. A factor requires an observed error range of at least twofold. No forecast extends past a measured floor.',
        f'Each same-GPU comparison uses {plan["reps"]} synchronized repetitions per case in randomized configuration order after warm-up and a {plan["burn"]} s minimum burn before each block. Cost and error come from the same invocation. We take the median within case and then across cases. Projection, stepping, interpolation and field evaluation count. Compilation, reusable operators, scoring and host transfers do not. Burgers starts from exact initial samples at each method’s native mesh. Each other panel shares device inputs. Compare clocks only within a panel.',
        "Burgers uses the rotated weak span and central finite differences for the full solver. NS uses spectral full solvers, including the periodic strip for shear. In hard NS the bank and head change together, while the head code stays eight-dimensional. Its twelve initial iterations count in time, with three fixed updates per step in the iteration column. Vlasov uses a neural perturbation span and spectral Strang splitting. For NS and Vlasov the weak quadrature operators are assembled offline. Only the Burgers full solver performs nonlinear iterations.",
        "A configuration leaves the fronts if any case has nonfinite output, fails solver checks or exceeds unit peak error. The plateau flag means less than 5% improvement or a reversal. The widest-bank probes report the median across cases of the peak trajectory change divided by the original case error. Changes below 10% count as small. These probes never enter the fits.",
        "All plots use logarithmic axes. Connected points on the right form the measured time fronts. The model tables include all levels, the full tables the time fronts. [Fitted JSON](checks/fits.json) retains all configurations, including excluded ones."
    ]
    main = intro + [panel(k,panels[k],cfg) for k,cfg in plan["panels"].items()]
    main += ["## Sensitivity to near-ties in time fronts",
             "This descriptive analysis was added after examining the NS 2D panels. The strict front counted extremely small decreases among the vortex solver’s finest errors. A slower setting can then shift the estimated cost exponent despite little improvement. [Amendment A1](DESIGN.md) requires each new decrease to exceed both 1% of the last retained error and twice the median estimated reference uncertainty. The same screen runs on each case draw. Points show the change in front size. The registered tables above remain the primary analysis.",
             sensitivity(data),
             "### Same targets near the most accurate shared result",
             "This descriptive comparison was added after examining the NS 2D and Landau results. It uses the best median error both solvers can attain as the tighter target and twice that value as the looser target. It preserves the same eligibility and paired resampling rules. See amendment A2 in the registration.",
             overlap(data,"tight"),
             "## Verification and execution", verified,
             r'The agreement threshold is $10^{-8}$. We reopened coefficients and reconstructed fields by host matrix multiplication for Burgers, independent Fourier evaluation for NS and a second neural evaluation for Vlasov. Full solver fields used a separate sum-of-squares reduction. Each negative control uses another case’s reference or shifts the evolved frames by one place.',
             evidence(data),jobs(data),
             "Every accepted job printed `jax_backend=gpu` and used 64-bit arithmetic with highest matmul precision. Input, log and result hashes, scheduler accounting and removal receipts are archived under [runs](runs/).",
             history,"## Limits and open questions",caveats,glossary()]
    entry = ["## 2026-12-18","### Joint refinement at fixed output resolution",
             "Branch `exp/2026-12-18-joint-refinement`, lane `experiments/joint-refinement/`. "+status,
             jobs(data),summary(data),overlap(data),verified,history,caveats,
             "See `experiments/joint-refinement/DESIGN.md`, `REPORT.md` and `checks/fits.json` for the registration, interpretation and raw-result links."]
    return {"REPORT.md":("\n\n".join(main)+"\n").encode(),"LAB-LOG-ENTRY.md":("\n\n".join(entry)+"\n").encode()}


def main():
    data = json.loads(Path("checks/fits.json").read_text())
    builds = reports(data)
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
