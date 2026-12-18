"""Generate the harder-family report and evidence tables from accepted JSON."""
import math

def num(x,d=3):
    return "—" if x is None else f"{x:.{d}f}"
def sci(x):
    return "—" if x is None else f"{x:.3g}"
def seq(xs,fmt=sci):
    return ", ".join(map(fmt,xs)) or "—"
def bounds(v,d=3):
    return f"{num(min(v),d)}–{num(max(v),d)}×"
def estimate(a,key="slope",d=3):
    if a is None or a[key] is None:return "unavailable"
    return f"{num(a[key],d)} [{seq(a['ci'],lambda x:num(x,d))}]"
def table(headers,rows):
    def line(items):return "| "+" | ".join(map(str,items))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(row) for row in rows])
def role(name):
    return ("fast" if "_fast" in name else "accurate")+("†" if name.endswith("_20") else "")
def solver(k):
    return k.replace("cnab2","CN").replace("rk4","RK4").replace("|"," / ") if k else "unmatched"
def cadence(b):return num(.2/b,2)

def figure(groups,P):
    o=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 755" role="img"><title>Matched speedups and bootstrap intervals</title>',
       '<rect width="100%" height="100%" fill="#f9fafb"/><g font-family="DejaVu Sans,sans-serif" fill="#1c2f46">']
    def txt(x,y,t,size=15,color="#1c2f46",anchor="start",weight=400):
        o.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{t}</text>')
    txt(30,36,"How often the solver returns a field changes the speedup",25,weight=700)
    txt(30,64,"Accurate settings   /   Points show classical time divided by model time. Lines show paired 95% intervals.",16)
    colors=["#067569","#ba5524"]
    for i,s in enumerate(["Median error","Worst error"]):
        x=705+183*i
        o.append(f'<circle cx="{x}" cy="91" r="5" fill="{colors[i]}"/>')
        txt(x+13,96,s,15,colors[i])
    txt(30,122,"Mesh",15,weight=700);txt(108,122,"Width",15,weight=700)
    for col,b in enumerate((5,20)):
        start=198+col*464
        xx=lambda a:round(start+68*math.log2(a/.25),2)
        txt(start,122,"Every "+cadence(b),17,weight=700)
        o.append(f'<rect x="{start}" y="140" width="136" height="524" fill="#f3ece6"/>')
        for v in [.25,.5,1,2,4,8,16]:
            x=xx(v)
            o.append(f'<path d="M{x} 140 V664" stroke="{("#536576" if v==1 else "#c6d0d8")}" stroke-width="{2 if v==1 else 1}"/>')
            txt(x,688,str(v)+"×",14,anchor="middle")
        for i,n in enumerate(P["N"]):
            base=164+i*176
            if not col:txt(30,base+66,str(n)+"³",19,weight=700)
            for j,r in enumerate(P["R"]):
                y=base+j*41
                z=[a for a in groups[n,b] if a["width"]==r and "_fast" not in a["arm"]]
                if not col:txt(109,y+5,str(r),16)
                for which,item in enumerate(z):
                    c=colors[which]; dy=y-6+12*which
                    lo,hi=map(xx,item["aug"]["ci"]);x=xx(item["aug"]["ratio"])
                    o.append(f'<path d="M{lo} {dy} H{hi}" stroke="{c}" stroke-width="3"/><circle cx="{x}" cy="{dy}" r="5" fill="{c}"/>')
            if i<2:o.append(f'<path d="M{start} {base+150} h408" stroke="#a7b9c9"/>')
    txt(30,719,"Shading marks a faster classical solve. Dense width 64 on the two largest meshes uses the 20-step extension.",14)
    txt(30,741,"Intervals condition on a match. Status is provisional under the original tail test and verified by the finer reference check.",14)
    return "".join(o)+"</g></svg>\n"

def render(C):
    P=C["config"];data=C["data"];d=data["dev"]; f=data["fine"];old=data["replay"]
    jobs=C["jobs"];panels=C["panels"]
    control=old["rows"]
    groups={}
    for key,panel in panels.items():
        n,b=map(int,key.split("_"))
        for row in panel["rows"]:
            h=panel["settings"][row["arm"]]
            row.update(width=h["rank"],steps=h["steps"],tests=h["M"],mesh=n,b=b)
        groups[n,b]=panel["rows"]
    def subset(b,stat,n=None,scope=False):
        return [x for (m,t),rows in groups.items() if t==b and (n is None or m==n)
                for x in rows if x["stat"]==stat and (not scope or
                any(w["arm"]==x["arm"] and w["table"] for w in control))]
    def speed(b,s,n=None,scope=False):return bounds([r["aug"]["ratio"] for r in subset(b,s,n,scope)])
    n=P["N"][-1]
    best=[x for x in groups[n,20] if x["arm"]=="r128_head"]
    med,worst=[x["aug"] for x in best]
    missed=[x for group in groups.values() for x in group if x["aug"]["lost"]]
    def agreement(stat,field):
        return bounds([x[field] for x in control if x["b"]==5 and x["stat"]==stat and x["table"]])
    q=d["q1"];t=d["q5"];w=f["q4"]
    charge=f'{len(jobs)} H200 jobs, {C["seconds"]:,} GPU-seconds ({num(C["seconds"]/3600,4)} GPU-hours)'
    archive=(f'All {len(control)} archived seed-zero matches reproduced, with maximum ratio difference {sci(max(x["ratio_gap"] for x in control))}. '
             f'The replay of {jobs["replay"]["states"]:,} trajectories differed in error by at most {sci(max(x["gap"] for x in control))}. '
             f'For the printed settings at the output times, median-matched speedups were {agreement("median","ratio")} in published E1 and {agreement("median","repeat")} in our native-grid repeat. '
             f'Worst-case-matched speedups were {agreement("worst","ratio")} in E1 and {agreement("worst","repeat")} in the repeat.')
    drift=[check[phase] for panel in panels.values() for check in panel["stability"].values()
           for phase in ("block","end")]
    slow=max(panel["slow"] for panel in panels.values())
    timing=(f'All {len(jobs)} v2 jobs ran on node `pax010`, each with its own H200 during its allocation. '
            'The three held-out timing jobs overlapped one another and, at different times, `dev_1`, `fine_1`, and `verify_1`. '
            'Each speedup compares timings from the same job. '
            'In each held-out panel, drift checks compared timings during and after the first group with its warm baseline. '
            f'The ratios spanned {num(min(drift))}–{num(max(drift))}, with at most {slow} slow calls per panel. '
            'We cannot rule out co-tenancy on the node as a source of timing noise.')
    headline=(f'On {P["heldcount"]} new cases at five evolved output times, the model was faster in every comparison. '
              f'The median-matched range was **{speed(5,"median")}** and the worst-matched range was **{speed(5,"worst")}** across all settings. '
              f'At every {cadence(20)} on ${n}^3$, **the classical solver was faster for every median match** ({speed(20,"median",n)}). '
              f'Worst matching on that grid gave {speed(20,"worst",n)}.')
    sparse=[x["aug"] for x in groups[n,5] if x["arm"]==best[0]["arm"]]
    example=(f'For the accurate width-{best[0]["width"]} head on ${n}^3$ at spacing {cadence(5)}, speedups were {estimate(sparse[0],"ratio")}× at the median and {estimate(sparse[1],"ratio")}× at the worst case. '
             f'At spacing {cadence(20)}, the same model took {num(best[0]["ms"],2)} ms. '
             f'The median match took {num(med["ms"],2)} ms, giving {estimate(med,"ratio")}×. '
             f'The worst match took {num(worst["ms"],2)} ms, giving {estimate(worst,"ratio")}×. '
             'The worst-match interval includes parity.')
    status=("The original spectral-tail check leaves these ratios provisional. The separate post-data check against a finer reference passed for every matched output mesh. "
            "The estimates use the frozen primary scores and include decoding and spectral mesh transfers.")
    lines=["# Harder Navier–Stokes family · convergence and accuracy-matched cost",
           headline+" "+status,example,
           "The [accepted smoother-family report](REPORT-v1.md) is unchanged. All amendment labels in this report refer to the [v2 design](DESIGN-v2.md). A1 corrected the inventory, A1b documented an implementation fix without changing the rules, and A2 and A3 added post-data checks. "
           "The [full match tables](v2/MATCHES.md) give every interval, solver choice, time and error. The [control tables](v2/CONTROL.md) give the published and repeated ratios.",
           "![Accurate head speedups with case-bootstrap intervals](v2/matched.svg)",
           "## Published control and new comparison",
           archive+" Hardware and block composition differ. This first replay timed the published winners at their native resolutions. It verifies the historical calculation without treating a repeat on another GPU as a new selection.",
           f'The fresh experiment uses seed {P["fresh"]} after replay of public seed {P["published"]}. Each mesh gets one GPU allocation. '
           'Both paths start with the same device field and viscosity and finish with synchronized fields on that mesh. '
           'Timed work includes the classical input restriction or padding, solve and output interpolation. The model locates the frame, fits the code, evolves it and decodes the requested fields. '
           'This device-resident comparison excludes host transfers. The separate cost ladders below include them.',
           timing,
           r'We score $e=\max_{0<t\leq T}\|u(t)-u_*(t)\|_2/\|u_*(0)\|_2$. '
           f'The horizon is {P["T"]}. Initial time is returned and excluded from the maximum. For each statistic, the winner is the fastest stable solver at or below the model error. '
           'Every candidate is timed. Fixed-grid steps must reach every requested instant exactly. A nonfinite value, a failed score or linear solve, or any error above unity disqualifies a candidate.',
           f'The intervals are paired case-bootstrap percentiles ({P["bootstrap"]:,} draws, seed {P["random"]}). The eight timed cases and the other eight cases are resampled separately. '
           'Every draw repeats the accuracy match and speed selection with the full-cohort stability filter. Ratios above unity favour the model. '
           f'For {len(missed)} worst matches at width {missed[0]["width"]} on grids {seq([x["mesh"] for x in missed],str)}, '
           f'{missed[0]["aug"]["lost"]} draws lacked a match. Their intervals condition on finding one.',
           "### Ranges across all settings",
           "Each cell gives the observed range and the number of model wins. Ranges describe variation across configurations. Confidence intervals are reported per configuration. "
           "All entries are provisional by the primary tail test and verified by A2. The spectral menu and the expanded menu gave identical winners and bootstrap results.",
           table(["Grid","Output spacing","Median match · wins","Worst match · wins","Stable / menu","Slow calls / total"],[
               [m,cadence(b),*[f'{speed(b,s,m)} · {sum(x["aug"]["ratio"]>1 for x in subset(b,s,m))}/{len(subset(b,s,m))}' for s in ["median","worst"]],
                f'{p["stable"]}/{p["stable"]+len(p["rejected"])}',f'{p["slow"]}/{p["calls"]}']
               for m in P["N"] for b in [5,20] for p in [panels[f"{m}_{b}"]]]),
           f'Across meshes, dense median matches gave {speed(20,"median")} and dense worst matches gave {speed(20,"worst")}. '
           f'The subset corresponding to E1’s printed rows gave worst matches of {speed(5,"worst",scope=True)} at spacing {cadence(5)} and {speed(20,"worst",scope=True)} at spacing {cadence(20)}, using only exact supported cadences. '
           'The all-settings dense comparison includes explicitly registered longer runs for ten-step heads. Some longer settings coincide with another head’s accurate configuration. Counts refer to settings and can include duplicates. '
           'Each time is the pooled median of nine repetitions on each timed case. The methods ran in randomized order within memory-limited groups. The stability checks sampled the first group. They cannot rule out timing drift in later groups.',
           "### Why the comparison changes",
           "Returning more fields adds decode work. The error target also changes because the denser scoring grid can expose errors missed at the output instants. "
           f'For the accurate width-{best[0]["width"]} head on ${n}^3$, median error rises from '
           f'{sci(next(x["target"] for x in subset(5,"median",n) if x["arm"]==best[0]["arm"]))} to {sci(best[0]["target"])}. '
           'A cheaper solver can then meet the target. Changing cadence therefore affects both sides of the ratio.']

    lines+=["## Reference checks and scope",
           f'Family B consists of two periodic vortices with random location, spacing, strength and viscosity. We use the published centred POD banks and nonlinear heads. '
           f'The development study uses {P["devcount"]} cases from seed {P["development"]}. The new comparison uses the separate sample above. No sealed source cohort was opened.',
           f'The primary dealiased Fourier reference used ${P["outputs"][-1]}^3$ and {P["refsteps"]} steps against {P["refsteps"]//2}. '
           f'The maximum outer-band relative norm was {sci(d["ref"]["tail"])} on development and {sci(panels["64_5"]["tail"])} on the new sample, above the registered $10^{{-5}}$ cutoff. '
           f'This affected {d["q2"]["refbad"]} development cases and up to {max(x["refbad"] for g in groups.values() for x in g)} fresh cases. '
           'A2 repeated the check at $384^3$ with twice the step counts. Each numbered column gives the largest change from the primary reference to the refined one projected on that output grid.',
           table(["Sample","Primary halving","A2 halving","A2 tail","Equal-step space gap"]+list(C["checks"]["fine"]["project"])+["Head change"],[
               [title,sci(half),sci(row["half"]),sci(row["tail"]),sci(row["space"]),*map(sci,row["project"].values()),sci(row["head"])]
               for title,row,half in [("Development",C["checks"]["fine"],d["ref"]["half"]),("Fresh",C["checks"]["verify"],panels["64_5"]["half"])]]),
           f'The fresh ${P["outputs"][-1]}^3$ projection remains above the threshold. It was not a matched output grid. All fresh comparisons use sizes through ${n}^3$. '
           'The refined tail, step change and relevant projection change were each below the cutoff and one percent of each model error. '
           f'The independent width-{best[0]["width"]} replay recovered primary scores within {sci(max(x["gap"] for x in C["checks"].values()))}.',
           "## Development results",
           "Log–log slopes use case medians, paired percentile intervals and the registered common population. A2 and A3 are post-data sensitivities. The full-order and model comparisons use the same initial-norm denominator.",
           "### Q1 · Spatial and temporal convergence"]
    q1=(f'CN/AB2 time order was {estimate(q["cn"]["fit"])} with an unstable coarse step. '
        f'The post-data stable-range estimate was {estimate(q["sensitivity"])}. '
        f'FD-CG gave spatial order {estimate(q["fd"])} and time order {estimate(q["fdtime"]["fit"])}.')
    lines+=[q1,
        f'The spatial comparison holds time fixed at {P["refsteps"]//2} steps. We retain the missing Fourier modes in the error after prolongation. '
        'The trend is reported against the largest retained per-axis mode without a spatial power fit. The finest rows are provisional as a continuum comparison because of the primary tail miss.',
        table(["Grid","Mode","Median error","Interval","Worst error"],[
            [m,math.ceil(int(m)/3)-1,sci(x["median"]),seq(x["ci"]),sci(x["worst"])] for m,x in q["space"].items()]),
        table(["Integrator","Steps","Valid cases","Median error","Worst error","Used"],[
            [title,k,row["n"],sci(row["median"]),sci(row["worst"]),"yes" if k in a["used"] else "no"]
            for title,a in [("CN/AB2",q["cn"]),("FD-CG",q["fdtime"])] for k,row in zip(a["steps"],a["errors"])]),
        f'CN/AB2 at the native grid had reference step-halving change {sci(q["cn"]["check"])}. FD-CG had {sci(q["fdtime"]["check"])}. '
        f'The former retained {seq(q["cn"]["used"],str)} steps in the original rule. The worst error at the coarsest retained step was {sci(q["cn"]["fit"]["worst"][0])}. '
        f'A2 restricts the fit to {seq([round(P["T"]/x) for x in q["sensitivity"]["x"]],str)} steps. The full registered estimate is descriptive because a finite but divergent run passed the reference-only criterion.',
        "#### Coarse and native comparisons",
        "Median errors on the common grid include the transforms at input and output. Parentheses count valid cases. Values above unity indicate divergence. The spatial FD-CG row uses the fine reference and the last step count.",
        table(["Scheme","Solver grid"]+list(map(str,P["steps"][:-1])),[
            [scheme,m]+[f'{sci(u["median"])} ({u["n"]})' for k in P["steps"][:-1] for u in [q["coarse"][f"{s}_{m}_{k}"]]]
            for s,scheme in [("cnab2","CN/AB2"),("rk4","RK4")] for m in [32,48,64]]+[
            ["FD-CG",k.split("_")[1],"—","—","—",f'{sci(v["median"])} ({v["n"]})'] for k,v in q["coarse"].items() if k.startswith("fdsp")])]
    q2=(f'Output error was flat by the registered band. The slope against $1/N$ was {estimate(d["q2"],d=4)} (provisional under the primary tail test) and {estimate(f["q2"],d=4)} with the finer A2 reference. '
        f'The A2 median was {sci(f["q2"]["median"][-1])} on the finest grid.')
    q3=(f'The original tight solves left no complete time ladders. A2 production estimates span {num(min(x["slope"] for k,x in f["q3"].items() if k.endswith("prod")))}–{num(max(x["slope"] for k,x in f["q3"].items() if k.endswith("prod")))}. '
        f'At width {best[0]["width"]} the A2 production order was {estimate(f["q3"]["128_prod"])}.')
    q4=(f'The original width fit was unavailable. The A2 tight width slope was {estimate(w["tight"])} on {w["tight"]["n"]} complete cases. '
        f'Median error fell from {sci(w["tight"]["median"][0])} to {sci(w["tight"]["median"][-1])}.')
    lines+=["### Q2 · Output mesh",q2,
        f'The input, operator, and {best[0]["steps"]}-step width-{best[0]["width"]} head stay fixed while the same fields are sampled on new meshes. The flatness band is $[-0.1,0.1]$. '
        'Projection to the coarsest output removes part of the error.',
        table(["Grid","Primary median · provisional","A2 median","A2 worst"],zip(P["outputs"],map(sci,d["q2"]["median"]),map(sci,f["q2"]["median"]),map(sci,f["q2"]["worst"]))),
        "### Q3 · Model time order",q3,
        f'The production head takes three fixed Gauss–Newton sweeps per step. Tight and control solve the same residual to {sci(P["tols"]["tight"])} and {sci(P["tols"]["check"])} normalized stationarity. '
        f'The initial LM rule failed on {d["invalid"]} development trajectories across the time and quadrature ladders. A2 widened the cost roundoff band only for tiny updates halving an already small gradient. '
        f'This used {f["repairs"]:,} repairs and left {f["invalid"]} failures. The stationarity thresholds were unchanged.',
        r'At common evolved instants, $d$ measures the distance to the half-step rollout. The qualification test is $\tilde d\ge10\max(\tilde s_{\rm coarse},\tilde s_{\rm fine})$ for distances $s$ to tighter solves. '
        f'At {seq(P["steps"],str)} steps the bootstrap repeats qualification at both endpoints. Each line below is post-data A2.',
        table(["Width","Level","Cases","Median distances","Thresholds","Pairs used","Order [95%]","Short draws"],[
            [*k.split("_"),z["n"],seq(z["median"]),seq(z["threshold"]),f'{sum(z["ok"])}/{len(z["ok"])}',estimate(z),round(z["short"]*P["bootstrap"])] for k,z in f["q3"].items()]),
        "### Q4 · Width floor",q4,
        f'The A2 production slope was {estimate(w["prod"])}. All median changes and solver shares were below one percent. Each width uses its own frozen head and tests. '
        'The effect combines width with those choices.',
        table(["Width","Production error","Tight error","Worst tight","Step change","Solver share"],[
            [r,*map(sci,vals)] for r,*vals in zip(P["R"],w["prod"]["median"],w["tight"]["median"],w["tight"]["worst"],w["change"],w["share"])])]
    q5=(f'Against grid points the model exponent was {estimate(t["n_head_query"])}, with evolution {estimate(t["n_head_evolve"],d=5)} and decode {estimate(t["n_head_decode"])}. '
        f'The stable-case A3 CN/AB2 exponent was {estimate(t["n_cn_query"]["sensitivity"])}. '
        f'Against steps, evolution gave {estimate(t["steps_head_evolve"])} and A3 CN/AB2 gave {estimate(t["steps_cn_query"]["sensitivity"])}.')
    q6=(f'The finite-range quadrature slope was {estimate(d["q6"])} on {d["q6"]["n"]} complete cases. The A2 estimate was {estimate(f["q6"])} on {f["q6"]["n"]} cases.')
    lines+=["### Q5 · Query cost",q5,
        f'This single-device host-to-host ladder returns six fields. Grid fits use $n=N^3$ for $N$ of {seq(P["outputs"],str)}. The full solver uses {P["steps"][-2]} steps and native inputs. '
        f'The model uses {best[0]["steps"]} steps and fixed input size {P["N"][0]}. The step fits use {seq(P["steps"][:-1],str)} steps. '
        'Stage medians need not sum to the query median. Initial reference flags for model costs cleared under A2.',
        table(["Axis","Path","Median ms in order","Exponent [95%]","Slow","Drift","Status"],[
            ["points" if k.startswith("n_") else "steps",k.split("_",1)[1].replace("_"," "),seq(v["median"],num),estimate(v,d=5),v["slow"],num(v["drift"]),
             "provisional · failures" if v["postfail"] else "descriptive · drift" if v["drift"]>1.10 else "A2 checked"] for k,v in t.items()]),
        f'CN/AB2 returned {t["n_cn_query"]["invalid"]} unstable or unverified case-size combinations in the grid fit and {t["steps_cn_query"]["invalid"]} in the step fit. These raw timings describe attempted solves. '
        'A3 uses only cases passing every returned-field and reference check across the indicated ladder.',
        table(["A3 axis","Values","Cases","Median ms","Exponent [95%]"],[
            [label,seq(v["x"],lambda x:str(int(x))),v["n"],seq(v["median"],num),estimate(v)] for label,k in [("Points","n"),("Steps","steps")] for v in [t[k+"_cn_query"]["sensitivity"]]]),
        "### Q6 · Off-mesh quadrature",q6,
        f'We changed the preassembled advection tensor by sampling the trigonometric bank and curl at shifted nodes. The finest rule agreed with the stored tensor to relative {sci(d["tensor"])}. '
        f'Distances use $m=p^3$ and compare with $p={P["quad"][-1]}$. This measures offline quadrature accuracy over a finite range. No online quadrature speed claim follows.',
        table(["Side p","Points m","Primary distance","A2 distance","A2 worst"],[
            [p,p**3,*map(sci,vals)] for p,*vals in zip(P["quad"][:-1],d["q6"]["median"],f["q6"]["median"],f["q6"]["worst"])])]

    verification=(f'The jobs reloaded {sum(j["states"] for j in jobs.values()):,} saved coefficient trajectories, rebuilt translations and fields independently in Fourier space, and reproduced the scores and fields within {sci(max(j["replay"] for j in jobs.values()))}. '
        f'All {sum(j["controls"] for j in jobs.values())} pairs of real negative controls failed the agreement test as required. Minimum discrepancies were {sci(min(j["swap"] for j in jobs.values()))} for case swaps and {sci(min(j["shift"] for j in jobs.values()))} for shifted times.')
    limits=("The older identifier check treated RK4 as a head because both names began with the same letter. The replay passed the stricter check. We corrected validation and selection before opening fresh cases. "
            "The separate iterative FD-CG comparator was missing from the initial inventory. A1 registered it before production. No primary number was replaced, no configuration was retuned, and no v1 finding was retracted.")
    lines+=["## Verification, failures and accounting",charge+". "+verification,
        f'Development full-order scores included {C["devfail"]["nonfinite"]} nonfinite results, {C["devfail"]["score"]} independent norm disagreements on divergent fields, and {C["devfail"]["above one"]} further errors above unity. '
        'The full-order timing fits retain attempted calls as marked. The matched comparisons exclude invalid candidates before selection. '+limits,
        "All runs used the Tufts GPU partition, one H200 per allocation, JAX GPU backend, double precision and highest matmul precision. Input and output hashes, exact configuration, software revision, GPU UUID, Slurm receipts, raw timings and coefficients are in [the job archives](v2/runs/). The checksum-verified directories were removed from the cluster.",
        table(["Attempt","Job","Seed","Commit","Seconds","Trajectories","Max replay","Swap","Shift"],[
            [v["attempt"],v["job"],v["seed"],v["commit"][:10],v["seconds"],v["states"],sci(v["replay"]),sci(v["swap"]),sci(v["shift"])] for v in jobs.values()]),
        "## Glossary",
        "**Case, seed and sample.** A case fixes initial velocity and viscosity. A seed reproduces the draw. Development cases measure convergence. Fresh held-out cases were reserved for testing after design freeze. E1 is the published harder-family comparison.",
        "**Grid, spacing and mode.** Grid size counts points along one edge of the periodic cube. Spacing in the match tables is time between returned fields. A mode counts oscillations across the domain. The tail is the relative norm near the high-frequency cutoff. Halving measures the effect of halving the time step. The space gap changes resolution at the same time step. Head change measures the change in scored error using finer truth.",
        "**Solvers.** CN/AB2 combines Crank–Nicolson diffusion and Adams–Bashforth advection. RK4 is fourth-order Runge–Kutta. Both use Fourier modes. FD-CG uses centred finite differences with conjugate gradients for the pressure and viscous systems.",
        "**Model.** POD, or proper orthogonal decomposition, extracts spatial patterns from training fields. Width counts retained patterns. The head maps a short code to their coefficients. Tests measure the equation residual against smooth fields. LM, or Levenberg–Marquardt, adjusts a nonlinear least-squares step. Stationarity means the normalized gradient is sufficiently small.",
        "**Errors and orders.** Median is the middle case value and worst is the largest. Order and exponent are log–log slopes against the indicated variable. Brackets give the middle 95% of resampled estimates. Valid cases pass the indicated numerical checks. Pairs used meet the displayed solver-contamination threshold. Short draws lack enough accepted pairs. Step change compares the last two error medians. Solver share divides the tighter-solve change by the final error.",
        "**Costs and matching.** A query produces all requested fields. Input includes projection, evolution advances the code and decode constructs fields. Time is in milliseconds. Stable counts candidates usable across cases. Wins count model times below the selected classical time. Slow calls exceed twice their case median. Drift is the larger first-to-last or inverse time ratio. A3 counts cases valid across the whole fit.",
        "**Quadrature and verification.** Quadrature replaces an integral with a weighted sum. A tensor stores the quadratic advection coefficients. A trajectory is one saved sequence. Replay compares reconstructed and returned fields and errors. Swap and shift are deliberate mismatches. Attempt identifies an isolated directory, job identifies an allocation, commit identifies source and seconds measure allocated GPU time. A dash means unavailable."]
    match=["# Fresh accuracy-matched comparisons",
           status+" Ratios and their paired 95% intervals are listed separately for the E1 spectral menu and for A1 with FD-CG. The reported solver and its cost coincide for both in every row. No extrapolation to unavailable output times.",
           f'The spectral menu has {len(P["solverN"])*(len(P["cnab2"])+len(P["rk4"]))} candidates before time restrictions. The expanded menu adds FD-CG. '
           'Relative errors use the maximum over the indicated times per case. Matching applies the indicated statistic across cases, with disqualification for instability across the full sample.',
           "## Candidate exclusions",
           "Counts of faults refer to case-candidate observations. A single bad case excludes the whole candidate. Stable counts refer to whole candidates. Both model and classical sentinels passed on every panel.",
           table(["Grid","Spacing","Stable spectral","Stable FD-CG","Nonfinite","Score disagreement","CG failure","Above one","Block / before","End / before"],[
              [m,cadence(b),p["stable"]-p["stablefd"],p["stablefd"],*[p["faults"].get(k,0) for k in ["nonfinite","score","CG","above one"]],*[seq([v[k] for v in p["stability"].values()],num) for k in ["block","end"]]]
              for (m,b) in sorted(groups) for p in [panels[f"{m}_{b}"]]])]
    for (m,b),group in sorted(groups.items()):
        match+=[f"## ${m}^3$ · every {cadence(b)} · provisional by primary test, A2 verified",
                table(["Width","Setting","Steps","Tests","Match","Head error","Solver error","Head ms","Solver ms","Solver / grid / steps","E1 menu × [95%]","A1 menu × [95%]","No match"],[
                [x["width"],role(x["arm"]),x["steps"],x["tests"],x["stat"],sci(x["target"]),sci(z["error"]),num(x["ms"]),num(z["ms"]),solver(z["solver"]),estimate(x["e1"],"ratio"),estimate(z,"ratio"),z["lost"]]
                for x in group for z in [x["aug"]]])]
    match+=["## Glossary",
        "Grid is the number of points per edge and spacing is time between returned fields. Width counts spatial patterns. Accurate and fast identify frozen head settings. A dagger marks a twenty-step extension of a ten-step model. Steps count updates. Tests count smooth residual projections. Head means the reduced model. Match specifies the median or largest error across cases. Error is relative to the initial field norm. Times are in milliseconds.",
        "CN and RK4 are Fourier solvers with Crank–Nicolson and Adams–Bashforth or Runge–Kutta time integration. FD-CG uses finite differences and conjugate gradients. A stable candidate passes every case. Nonfinite, score disagreement, CG failure and above one count invalid values, inconsistent norms, missed residual targets and large errors respectively. Block and end show timing relative to a warm baseline for a head and a solver, in that order.",
        "E1 uses the published spectral menu. A1 adds the iterative solver. A2 is a finer reference check. Ratios divide classical cost by model cost. Brackets span the central 95% of case resamples with eligible comparators. No match counts draws with no qualifying solver."]
    ctl=["# Published harder-family control · seed zero",archive,
         f'These are complete control results for the published sample of {P["oldcount"]} cases. The original and repeated timing blocks include only native-grid work for the classical solver. The repeat uses the same winners. '
         'All repeated stability checks passed. Timing changes include hardware and block composition. See the [fresh comparison](MATCHES.md) for output-grid interpolation and case intervals.',
         table(["Grid","Spacing","Width","Setting","Match","Target","Winner / grid / steps","Published ×","Repeat ×","Error gap"],[
             [x["n"],cadence(x["b"]),x["arm"].split("_")[0][1:],role(x["arm"]),x["stat"],sci(x["target"]),solver(x["solver"]),num(x["ratio"]),num(x["repeat"]),sci(x["gap"])]
             for x in sorted(control,key=lambda x:(x["n"],x["b"],int(x["arm"].split("_")[0][1:]),x["arm"],x["stat"]))]),
         "## Glossary",
         "Grid counts points per edge. Spacing is time between outputs. Width counts retained spatial patterns. Accurate and fast are the published settings. Match names the statistic across cases. Target is the model’s maximum-in-time relative error summarized by that statistic. Winner names the historical classical solver, its mesh and time steps. CN combines Crank–Nicolson and Adams–Bashforth. RK4 uses fourth-order Runge–Kutta. Published and repeat divide solver time by model time. Error gap is the maximum absolute difference in reproduced scores."]
    log=["## 2026-12-18","### Harder-family Navier–Stokes convergence and matched cost",
         f'Lane `experiments/conv-ns3d/` on Tufts `conv-ns3d`. {charge}. Jobs {seq([v["job"] for v in jobs.values()],str)}. All outputs and logs were verified and remote directories removed.',
         archive,headline+" "+status,example,timing,
         "\n".join("- "+text for text in [q1,q2,q3,q4,q5,q6]),verification,limits,
         "Open issues include the sparse sample for worst-case matching, dense-output slowdowns, LM stagnation and instability of the coarse full-order steps. The fresh finest projection missed the primary threshold outside the matched grid sizes. See `DESIGN-v2.md`, `REPORT.md`, `v2/CONTROL.md` and `v2/MATCHES.md`."]
    return {"REPORT.md":"\n\n".join(lines)+"\n","LAB-LOG-ENTRY.md":"\n\n".join(log)+"\n",
            "v2/CONTROL.md":"\n\n".join(ctl)+"\n","v2/MATCHES.md":"\n\n".join(match)+"\n",
            "v2/matched.svg":figure(groups,P)}
