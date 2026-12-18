"""Generate the v2 report, handoff and illustrations from gated JSON."""
from pathlib import Path
import json
import math
import sys
from make_report import tab,pc,ms,sci,rate,seq,f,ci,pct

KINDS="LT"


def label(a,k):
    return a[k]["meta"]["family"]


def fmt(x):
    return f"{x:.5g}" if x is not None else "—"


def setup(a,p):
    c=a["config"]
    L=a["L"]["meta"]
    g=p["validation"]
    T,N=c["horizon"],c["grid"]
    rows=[]
    for k in KINDS:
        meta=a[k]["meta"]
        rows.append([meta["family"]]+[f"$[{lo},{hi})$" for lo,hi in zip(meta["lo"],meta["hi"])]
                    +[meta["seeds"]["train"],meta["seeds"]["test"]])
    return fr"""We evolve electrons against a fixed neutralising background,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv.
$$

Both spatial periods are $2\pi/k$. Both velocity intervals are $[-{c['vmax']},{c['vmax']})$. Set
$$
F=H(v_1)H(v_2),\qquad f_0=F(1+a\cos(kx_1)+a\cos(kx_2)).
$$

With $G_\sigma$ a centred Gaussian density of standard deviation $\sigma$, Landau uses $H=G_1$. Two-stream uses $H(v)=[G_{{{c['thermal']}}}(v-{c['drift']})+G_{{{c['thermal']}}}(v+{c['drift']})]/2$. The product gives counterpropagating beams in each direction. This tests the growing stage of the instability. We make no claim of nonlinear saturation.

Draw $a$ and $k$ independently and uniformly by PCG64, {L['train']} training cases and {L['test']} disjoint held-out cases per family.

{tab(['Family','$a$','$k$','Train seed','Test seed'],rows)}

The horizon $T={T:g}$ spans {f(T*g['omega']/(2*math.pi))} periods at the pilot's measured frequency for $k={g['k']}$. The primary wave satisfies $kT\Delta v\le {L['hi'][1]*T*2*c['vmax']/N:.2f}<\pi/2$ radians between adjacent velocities on the reference grid. Coarse controls can violate this filamentation criterion. We check higher harmonics and velocity refinement separately.

Use uniform left endpoints, periodic Fourier translations and a symmetric Strang step. The split flows are explicit, so there is no iterative full-order solve. Drift in space for half a step, solve Poisson with the mean charge removed, accelerate at fixed position for a full step, then drift another half step. The derivative symbol vanishes at the unpaired Nyquist mode. The centred alternative uses the second-order centred symbol in both transport substeps and retains the Fourier Poisson solve."""


def references(a):
    c=a["config"]
    N,S=c["reference"]
    X,V=c["velocity"]
    q=[a[k]["q1"] for k in KINDS]
    times=[c['horizon']*i/c['frames'] for i in range(c['frames']+1)]
    rows=[[label(a,k),pc(z['velocity']),pc(z['time']),sci(z['tail']),sci(z['mass']),
           fmt(z['perturbation'][-1]),fmt(z['energy'][-1]),seq(z['energy_range'],fmt)] for k,z in zip(KINDS,q)]
    hist=[[fmt(t)]+[fmt(z[key][i]) for z in q for key in ['perturbation','energy']] for i,t in enumerate(times)]
    return fr"""The spectral reference uses ${N}^{c['dim']}$ and {S} steps. The velocity check compares every common node with ${X}^2\times{V}^2$ at the same step. This changes spatial resolution too. The spatial tail measures the relative perturbation norm in modes with index magnitude at least {c['mode_tail']} along either axis, taking the larger of the two checks. The conditional remaining time error is one third of the gap to {S//2} steps, assuming second order.

All cases passed. Refinement gaps and estimated time errors are below {pc(c['ref_limit'])}, and spatial tails are below {pc(c['tail_limit'])}. These diagnostics cover the sampled horizon. They do not bound velocity truncation or establish exact continuum error. The first four diagnostic columns below are maxima across held-out cases and output times. Final ratios divide by each case's initial value and then take the case median.

{tab(['Family','Velocity gap','Time estimate','Spatial tail','Mass drift','Final wave ratio','Final field energy ratio','Energy ratio min, max'],rows)}

The perturbation $g=f-F$ can retain fine velocity structure even as the electric field damps. The reference records the following median histories of $\|g(t)\|_2/\|g(0)\|_2$ and $\langle |E(t)|^2\rangle/\langle |E(0)|^2\rangle$.

{tab(['Time','Landau wave','Landau field energy','Two-stream wave','Two-stream field energy'],hist)}"""


def hari(a,p):
    c=a["config"]
    v=p["validation"]
    train=c["training"]
    return fr"""# Damping and counterstreaming in {c['dim']}D Vlasov–Poisson

Hari, this is the long-horizon setup for the [trained-bank study](REPORT.md). Reference checks are final for the [registered cases](DESIGN-v2.md).

## Problem and discretisation

{setup(a,p)}

## Reference checks

Divide refinement differences by the reference perturbation norm at the same time, then take the peak over the sampled times. The table shows ratios of the final wave norm and electric energy to their initial values.

{references(a)}

## Independent linear benchmark from the pilot

At $a={v['a']}$ and $k={v['k']}$ the fitted damping rate and angular frequency were {f(v['gamma'],7)} and {f(v['omega'],7)}, versus {seq(v['target'])}. The peak relative drifts in mass, total energy and distribution norm were {seq(v['drift'],sci)}. The measured step-halving orders were {seq(v['orders'],lambda z:f(z,4))}. [Fit window, mesh ladder and conservation checks](pilot/SETUP-FOR-HARI.md).

![Signed mode of the density and damped fit from the pilot](landau.svg)

## Reduced experiment

We train separate coordinate networks on {train[3]} snapshots per training case on ${train[0]}^2\times{train[1]}^2$ with {train[2]} steps. The trained velocity features interact with spatial Fourier modes. A weak projection advances coefficients using off-mesh integrals. Primary errors divide by the instantaneous perturbation norm. The timing comparison includes final evaluation on every ${c['grid']}^{c['dim']}$ point for both the reduced and interpolated coarse solvers.

## Glossary

- $a,k,T$ set initial amplitude, wave number and elapsed time. PCG64 generates the reproducible draws. A held-out case contributes no training data.
- Filamentation means progressively finer velocity oscillations. The Nyquist frequency is the highest representable frequency. The tail measures the fine-scale portion of a field.
- A wave ratio tracks the size of the departure from equilibrium. Field energy measures the strength of the collective electric oscillation. Mass drift measures relative change in the spatially averaged particle count.
- A snapshot is one complete field at a selected time. A weak projection enforces averages of the equation against smooth functions. Off-mesh integrals use nodes chosen independently of the requested output grid.
"""


def yn(b):
    return "yes" if b else "no"


def training(a):
    c=a["config"]
    n,m,s,t=c["training"]
    M=c["spatial_lattice"]
    data=[]
    fixed=[]
    for k in KINDS:
        z=a[k]
        data.append([label(a,k)]+list(map(sci,z["loss"])))
        old=z["pilot"]
        fixed.append([label(a,k),pc(old["median"]),pc(old["worst"]),old["above"],pc(old["distribution"])])
    return fr"""### Learned coordinate bank

Each family has one shared velocity network trained with seed {a["L"]["meta"]["seeds"]["network"]}. Each trajectory contributes {t} snapshots on ${n}^2\times{m}^2$ at {s} steps. Each of the two hidden layers has {c['hidden'][0]} SiLU units. Their inputs are {c['fourier']} pairs of periodic sine and cosine features. The same learned map $z_\theta$ is evaluated on both velocity coordinates. With {c['harmonics']} spatial Fourier features $X_h$ of total degree at most {c['degree']}, the bank has the form

$$
B_j(x,v)=\sum_h X_h(kx)\, z_\theta(v_1)^{{\mathsf T}} C_{{jh}}z_\theta(v_2),
\qquad \widehat f=F+\sum_{{j\le R'}} c_j B_j .
$$

This separable architecture keeps the spatial harmonics fixed. Adam trains the hidden weights for {c['epochs'][0]} steps against leading velocity directions of normalized snapshot unfoldings. Then {c['epochs'][1]} steps minimize the projected joint reconstruction loss with the snapshot codes fixed. QR and singular value decomposition refit and order the dense output weights by relative training energy. The two loss scales differ. Each pair below gives the initial and last recorded objective in its own stage.

{tab(['Family','Velocity start','Velocity end','Joint start','Joint end'],data)}

```mermaid
flowchart LR
  S["Solver snapshots"] --> H["Train shared coordinate layers"]
  H --> B["Fit and order joint output weights"]
  B --> P["Select tests by prefix energy"]
  Q["Shifted quadrature"] --> W["Assemble weak operators"]
  P --> W
  W --> C["Project initial state and solve for coefficients"]
  C --> D["Decode dense field"]
  B --> D
  classDef train fill:#daebff,stroke:#225e9a,color:#123553
  classDef frozen fill:#f4efde,stroke:#97642b,color:#513c20
  classDef solve fill:#dff3ed,stroke:#147069,color:#174538
  class H,B train
  class P,Q,W frozen
  class C,D solve
```

For each prefix, rank Fourier test rows by summed energy and take the smallest multiple of four with $M\ge 4R'$ that captures {pc(c['eta'])} of every column on the training mesh. Integrate transport by parts and use thin QR on the tested bank for the span solve. With $g=f-F$, the field accelerates both $g$ and $F$. In coefficient form,

$$
\dot c=kLc+k^{{-1}}(Jc+H(c,c)),
$$

where $L$ represents drift, $J$ the forcing from the equilibrium gradient and $H$ quadratic field coupling. A shifted ${M}\times{M}\times b\times b$ lattice supplies the initial projection and these tensors offline. Use Crank–Nicolson with a fixed-point solve at relative residual tolerances {seq(c['tol'])} (main, tight). Unless varied, $b={c['rules'][-1]}$.

### Fixed-feature pilot arm on the long horizon

Refit the pilot's Fourier and Gaussian–Hermite output weights on the same training trajectories for the full distribution at $R'={c['pilot_width']}$ with order-{c['pilot_rule']} Gauss velocity quadrature. This comparison changes the equilibrium treatment and features together. The small perturbations magnify errors in the equilibrium, especially for separated beams. This arm misses the wave target on every case at the finest tight setting.

{tab(['Family','Median peak','Worst peak','Above target','Distribution median'],fixed)}"""


def methodology(a):
    c=a["config"]
    times=[fmt(c["horizon"]*(i+1)/c["frames"]) for i in range(c["frames"])]
    return fr"""For accuracy panels use the maximum over $t\in\{{{seq(times)}\}}$ of
$$
e(t)=\frac{{\|\widehat f(t)-f_{{\rm ref}}(t)\|_2}}{{\|f_{{\rm ref}}(t)-F\|_2}} .
$$
The secondary distribution score replaces the denominator with $\|f_{{\rm ref}}(t)\|_2$. Distances between rollouts use the same time-dependent wave denominator. The timed request returns a final dense field and is judged only at $T$. Counts above target use {pc(c['bar'])}. Medians and maxima are over complete held-out cases.

Fit log–log least squares to case medians. Brackets are {c['CI']}% percentile intervals from {c['B']:,} paired case resamples with seed {c['seed']}. These intervals condition on the trained weights and the measured timing repetitions. They measure uncertainty across this small cohort, with no adjustment for multiple comparisons. The worst case is the observed maximum. No claim extends to the entire parameter box."""


def convergence(a):
    c=a["config"]
    rows=[]
    mesh=[]
    time=[]
    for k in KINDS:
        z=a[k]
        name=label(a,k)
        for solver in ('fft','fd'):
            for axis in ('space','time','half'):
                v=z['q1'][solver+'_'+axis]
                rows.append([name,solver,axis,seq(v['median'],pct),rate(v),seq(v['pairwise'],lambda x:f(x,3))])
        v=z['mesh']
        mesh.append([name,seq(v['median'],pc),seq(v['worst'],pc),seq(v['above']),rate(v),yn(v['flat'])])
        for w,r in z['time'].items():
            time.append([name,w,rate(r),sum(r['qualified']),pc(r['insufficient']),
                         seq(r['median_case_order'],lambda x:f(x,3))])
    points=a["L"]["mesh"]["N"]
    return fr"""## Q1 · Full-order convergence

{references(a)}

At {c['q1_space_steps']} steps, space varies $N$ over {seq(c['space_points'])} against the spectral solution at {c['grid']} on coincident ${c['scale_side']}^{c['dim']}$ samples. Time varies steps over {seq(c['time_points'])} on ${c['q1_time_grid']}^{c['dim']}$ against {c['reference'][1]} steps of the same operator on the same sample lattice. Half compares each step count to twice that count. Fit space against $1/N$ and time and half against $\Delta t$.

{tab(['Family','Solver','Axis','Median errors or distances','Slope [CI]','Adjacent slopes'],rows)}

Successive step differences support second order. The finite-reference time slopes are steeper because the last comparison is close to its reference. Coarse velocity aliasing affects both space ladders. The spectral slope describes only the measured range. The centred fits vary substantially by family.

## Q2 · Does the output grid affect accuracy?

Hold $R'={c['widths'][-1]}$ and {c['steps'][-1]} tight steps fixed. Decode at $N={seq(points)}$, restricting the reference to every coincident node. The interval for the slope against $1/N$ must lie inside $[-{c['flat']},{c['flat']}]$. Landau fails this flatness check. Its error grows as more velocity structure becomes visible. The two-stream interval passes.

{tab(['Family','Median peaks','Worst peaks','Above target','Slope [CI]','Flat'],mesh)}

## Q3 · Time order of the learned span solve

Use {seq(c['steps'])} steps. For each halving, $d$ is the peak distance between main solves and $s$ the peak change on tightening the tolerance. A pair is eligible when median $d$ reaches {c['threshold']} times the larger endpoint median $s$. Repeat eligibility on each draw. Adjacent orders are medians of per-case $\log_2(d_i/d_{{i+1}})$.

{tab(['Family',"$R'$",'Time order [CI]','Eligible','Insufficient','Adjacent case orders'],time)}

All pairs passed. The fitted orders are close to second order even when the total error levels off. [Endpoint medians, thresholds, masks and all bootstrap summaries](checks/fits-v2.json) are under each family's `time` object.

<details>
<summary>Step-halving distances and tolerance contamination</summary>

{tab(['Family',"$R'$",'Median $d$ in step order','Median $s$ at every endpoint'],[[label(a,k),w,seq(r['median'],sci),seq(r['contamination'],sci)] for k in KINDS for w,r in a[k]['time'].items()])}

</details>"""


def width(a):
    c=a["config"]
    S=c["steps"][-2:]
    X=a["L"]["sensitivity"]["steps"]
    tables=[]
    rates=[]
    for more in (False,True):
        rows=[]
        for k in KINDS:
            z=a[k]
            arm=(z["sensitivity"] if more else z)["width"]
            for x in arm["rows"]:
                rows.append([label(a,k),x['w'],x['M'],pc(x['seen']),pc(x['median']),pc(x['worst']),
                             x['above'],pc(x['distribution']),pct(x['change']),pct(x['solver']),
                             pct(x['estimate']),yn(x['qualified'])])
            q=arm["qualified"]
            rates.append([label(a,k),"A2" if more else "Registered",seq(x['w'] for x in arm['rows'] if x['qualified']),
                          rate(q) if q["slope"] is not None else "unavailable",rate(arm["all"])])
        tables.append(tab(['Family',"$R'$",'$M$','Seen','Median peak','Worst peak','Above','Distribution',
                           'Change','Tolerance gap','Time estimate','Pass'],rows))
    return fr"""## Q4 · Error after step refinement

The width test compares tight solves at {seq(S)} steps. Require the change in median peak errors and the median main-to-tight distance each below {pc(c['bar'])} of the fine median error. The time estimate divides the median trajectory gap by three and by the fine median error. It assumes second order. A pass concerns time and solver tolerance only. The quadrature and reference can still contribute.

{tables[0]}

**A2, post-data.** The registered Landau slope has too few qualifying widths. Retesting at {seq(X)} steps with the same bank and lattice qualifies every width on both families.

{tables[1]}

{tab(['Family','Panel','Qualified widths','Qualified slope [CI]','All widths, descriptive [CI]'],rates)}

Intervals here condition on the listed widths. The large drop after the narrowest bank dominates the all-width slope. More functions can increase the error. Each prefix also changes which tests enter the projection. These data support no monotone width law."""


def quadrature(a):
    c=a['config']
    tabs=[]
    rates=[]
    for more in [False,True]:
        l,r=[(a[k]['sensitivity'] if more else a[k])['quad'] for k in KINDS]
        rows=[]
        for x,y in zip(l['rows'],r['rows']):
            assert (x['order'],x['m'])==(y['order'],y['m'])
            row=[x["order"],f"{x['m']:,}"]
            for z in (x,y):
                row.extend([pc(z.get('next')),pc(z.get('finest')),pc(z.get('median')),z['invalid']])
            rows.append(row)
        tabs.append(tab(['$b$','$m$','L next','L finest','L error','L invalid','T next','T finest','T error','T invalid'],rows))
        for k,z in zip(KINDS,(l,r)):
            heading='A2, post-data' if more else ('Registered' if z["registered"] else 'A1, valid rules only')
            rates.append([label(a,k),heading,z["rows"][-1]['order'],z["fit"]["label"],rate(z["fit"])])
    return fr"""## Q6 · Off-mesh quadrature

At $R'={c['widths'][-1]}$ and {c['quad_steps']} tight steps, vary $m={c['spatial_lattice']**2}b^2$. Next and finest measure distances to other rules. Error compares with the reference solver. Each value is a median peak relative to the perturbation.

{tabs[0]}

The registered all-rule Landau slope is **unavailable**. The smallest lattice diverged on every case. A1 describes only complete rules. Two-stream's smallest lattice passed the solve check with a large error. Neither sequence decreases monotonically throughout.

**A2, post-data.** The extended ladder uses its own finest rule. These checks leave all deployed queries unchanged.

{tabs[1]}

{tab(['Family','Panel','Finest $b$','Range','Distance slope vs $m$ [CI]'],rates)}

At the deployed $b={c['rules'][-1]}$, the distance to the extended finest rule was {pc(a['L']['sensitivity']['quad']['rows'][0]['finest'])} on Landau and {pc(a['T']['sensitivity']['quad']['rows'][0]['finest'])} on two-stream. Quadrature is a substantial source of Landau error. Consecutive differences eventually become small while error against the solver persists. Agreement with a finer rule alone cannot certify model accuracy."""


def scaling(a):
    c=a['config']
    s=a['scale']
    N=s['N']
    names=['fft','fd','evolve','decode','model']
    P=s['paths']
    rows=[]
    for i,n in enumerate(N):
        row=[n,f'{n**c["dim"]:,}']
        for name in names:
            x=P[name]
            row.append(ms(x['median'][i])+' ['+ms(x['low'][i])+', '+ms(x['high'][i])+']')
        rows.append(row)
    alpha=[[name,seq(P[name]['fit_N']) or '—',f(P[name]['slope'],4)] for name in names]
    checks=[[n]+[pc(P[name]["score"][i]) for name in ['fft','fd','model']] for i,n in enumerate(N)]
    step=[]
    for k in KINDS:
        for key,r in a[k]['match']["steps"].items():
            step.append([label(a,k),key,seq(r['median'],ms),seq(r['error']['median'],pc),rate(r)])
    return fr"""### Scaling on a single {a['jobs']['scaleL']['gpu']}

Use the first held-out Landau case, {c['scaling_steps']} steps and width {c['widths'][-1]} throughout. Time materialization on the whole native grid. Intervals in this table are the minimum and maximum repetition, in milliseconds. They are descriptive.

{tab(['$N$','$n$','Spectral','Centred','Evolve','Decode','Complete model'],rows)}

Fit $\mathrm{{time}}\propto n^\alpha$ against total points $n=N^{c['dim']}$ only on the contiguous largest sizes with at least three measurements, $N\ge {c['grid']}$, whose time per point stays within a factor {c['plateau']} of its minimum in that range. This empirical throughput plateau is a saturation proxy. We did not measure hardware occupancy. Evolution is grid-independent by construction. The complete model never met the fit condition.

{tab(['Path','Fitted $N$','$\\alpha$'],alpha)}

The solver cost grows almost linearly in grid points. Decoding also grows because returning a dense field requires writing all points. The complete query includes both stages. No timing in this panel establishes a matched speedup. For consistency only, score the timed outputs on the common ${c['scale_side']}^{c['dim']}$ samples against the reference. The model uses a relatively large step here. Its sample error exceeds the target, so the scaling results describe a different accuracy regime from the matched timings.

{tab(['$N$','Spectral sample error','Centred sample error','Model sample error'],checks)}

### Cost against step count

Within each registered matching job use {seq(a['L']['match']['steps']['fft']['x'],fmt)} steps on the full output grid. These slopes describe dependence on steps at a fixed mesh. Each row includes the final errors from those same timed requests.

{tab(['Family','Path','Median ms','Median errors','Slope vs steps [CI]'],step)}"""


def ratio(m):
    return f"{f(m['ratio'],3)}× {ci(m['ci'],3)}" if m['ratio'] is not None else "no match"


def ident(s):
    if s is None:
        return "—"
    arm,x,v,t=s.split('_')
    return f"{arm} {x}×{v} / {t}"


def match_table(a,panel):
    data=[]
    details=[]
    for k in KINDS:
        rows=a[k][panel]["rows"]
        for r in rows:
            arm=r['width'] or 'Fixed'
            x=r["matches"]
            data.append([label(a,k),arm,pc(r["median"]),pc(r["worst"]),r['above'],
                         ms(r["seconds"]),ratio(x['median']),ratio(x['worst']),ratio(x['both'])])
            for group,v in x.items():
                details.append([label(a,k),arm,group,ident(v['winner']),ms(v['seconds']),
                                pc(v['median']),pc(v['worst']),v['repeat_winner'],v['unmatched']])
    return '\n\n'.join([
        tab(['Family',"$R'$",'Median error','Worst error','Above','Model ms','Median match [CI]',
             'Worst match [CI]','Joint match [CI]'],data),
        '<details>\n<summary>Cheapest eligible solvers by error criterion, with selection counts</summary>',
        tab(['Family',"$R'$",'Criterion','Winner','Solver ms','Median error','Worst error','Reselected','Missing'],details),
        '</details>'])


def exception(a):
    missing={(k,r["width"],v["winner"]) for k in KINDS for r in a[k]["match"]["rows"]
             for v in r["matches"].values() if v["winner"] not in a[k]["challenge"]["classical"]}
    assert len(missing)==1
    k,w,key=missing.pop()
    assert k=="T" and w==0
    return (f"**A3 erratum.** The enumerated menu omitted the registered fixed-feature two-stream winner "
            f"({ident(key)}) in the post-data challenge. All trained-width winners were included.")


def matches(a):
    c=a["config"]
    tasks=len(a["L"]["match"]["classical"])
    more=len(a["L"]["challenge"]["classical"])
    grids=seq(c["grids"],lambda g:f'{g[0]}×{g[1]}')
    r=a['L']['challenge']['classical']
    challenge=[list(map(int,x.split('_')[1:])) for x in r if x.startswith('fft_')]
    challenger=sorted(set(s for n,v,s in challenge if n==min(x[0] for x in challenge)))
    new=sorted(set((n,v) for n,v,s in challenge if s in challenger and n==min(x[0] for x in challenge)))
    nx=sorted(set(n for n,v,s in challenge if s==challenger[-2]))
    nv=sorted(set(v for n,v in new))
    return fr"""## Q5 · Accuracy-matched time on the full grid

Time each family in a single job per menu. Fix the model at {c['deployment']} main-tolerance steps and score the returned field over **every** ${c['grid']}^{c['dim']}$ node. Each classical request includes initialization and periodic trigonometric interpolation in all refined axes. Each model request includes cold projection, evolution and dense final decode. Compilation, reusable geometry including sampled basis factors, offline training, operator assembly and transfers are excluded. Use {c['reps']} synchronized repetitions after warm-up and GPU burn-in, taking the median within each case and then across cases. Correctness and cost come from the same invocations.

For each width choose the lowest median time among solvers with no greater median error, no greater worst error, or both. Break ties by configuration identifier. A ratio is classical time divided by model time. A lower interval endpoint above unity is required for a speedup. Repeat the full selection in every resample. Intervals condition on finding a match.

### Registered menu

Use {tasks} classical candidates per family. Cross spectral (`fft`) and centred (`fd`) solvers with spatial × velocity sides {grids} and step counts {seq(c['cost_steps'])}. A winner is written as method $N_x\times N_v$ / steps, with two axes per side. The detailed tables include the cheapest configuration separately for every criterion.

{match_table(a,"match")}

### A3 · Post-data challenge to the classical menu

Re-time the same banks against {more} candidates per family. Retain every point-estimate winner for the trained widths and add spectral grids crossing $N_x={seq(nx)}$ with $N_v={seq(nv)}$ at {seq(challenger)} steps. The very small spatial grids exploit the weak fundamental waves. Full-grid scores still penalize omitted harmonics. This separate experiment tests the sensitivity to the candidate set. Clock readings never cross job boundaries.

{exception(a)} The fixed arm's challenge ratios apply only to the enumerated menu. The registered comparison for that arm remains available above.

{match_table(a,"challenge")}

Both menus are finite. Neither determines a globally optimal classical implementation. In particular, [dynamical low-rank Vlasov solvers](https://arxiv.org/abs/1801.01103) are a stronger structured comparator that was not timed. The symmetry and simple spatial spectra of these families may also benefit such methods."""


def evidence(a):
    c=a["config"]
    runtime=c['runtime']
    rows=[]
    stats=[]
    for panel,x in a['jobs'].items():
        fail=panel=='failed'
        link='logs/'+x['job']+'.err' if fail else 'output/result.json'
        rows.append([panel,'['+x['attempt']+'](runs/'+x['attempt']+'/'+link+')',x['job'],
                     x['gpu'],x['seconds'],x['commit'][:10]])
        if not fail:
            header=f"[{x['attempt']}](checks/accept-{x['attempt']}.json)"
            stats.append([header,f"{x['checked']:,}",sci(x['worst']),f"{x['caught']:,} / {x['tried']:,}"])
    warnings=seq(z["attempt"] for z in a["jobs"].values() if z.get("log_warning"))
    return fr"""## Provenance and failure record

{resource(a)} Each accepted job ran on Tufts `gpu` with JAX {runtime['jax']}, `jax_backend={runtime['jax_backend']}`, `{runtime['dtype']}` and `{runtime['precision']}` matmul precision. Each accepted result records configuration, seeds, cases, widths, meshes, full commit, hardware and precision, with repetition arrays for timed requests. Sibling files include coefficients, checksums, sources, scheduler accounting and logs. The failed attempt links to its error log.

{tab(['Panel','Attempt','Job','GPU','Seconds','Commit'],rows)}

**A1 failure.** Strict JSON serialization rejected a nonfinite score after the smallest Landau rule diverged. We exclude all scores from this failed attempt. The repeat used identical seeds and recorded invalid trajectories explicitly. Both archives independently show divergence on {a['cross']['invalid']} cases. Frozen weights used for registered timing agreed with the repeat to {sci(a['cross']['weight_change'])} in maximum absolute difference. CPU affinity warnings occurred in {warnings}. GPU preflights passed and those jobs contributed no timings.

**Independent checks.** NumPy rebuilt the nonlinear features, ordered bank and dense-score norms using saved coefficients, reference projections and orthogonal remainder norms. The checks verified test coverage, prefix orthogonality and minimum test counts. Classical matched panels retained independent host sums of squared differences by spatial row from the timed dense fields. The scaling panel retained common samples only. A second implementation sorted by cost before filtering and reproduced the paired winners, counts, ratios and intervals. The largest discrepancy in shared reference statistics or samples across panels was {sci(a['cross']['reference_gap'])}.

{verification(a)} Controls use swapped cases, time shifts and swapped classical error rows. Every applicable control group broke agreement. Some individual corrupted scalars remained within threshold. The single-case scaling job has no swap or time control.

{tab(['Check','Compared','Max scaled difference','Controls rejected / tried'],stats)}

A scaled difference divides the absolute discrepancy by the larger of unity and the magnitude of the recorded value. The limit is {sci(c['limit'])}. [Reproduction steps](README.md) include the byte check and bootstrap tests."""


def verification(a):
    jobs=[z for z in a['jobs'].values() if 'checked' in z]
    return (f"Across {sum(x['checked'] for x in jobs):,} checks, the largest scaled difference was "
            f"{sci(max(x['worst'] for x in jobs))}. Corruption checks flagged "
            f"{sum(x['caught'] for x in jobs):,} of {sum(x['tried'] for x in jobs):,} comparisons.")


def resource(a):
    return (f"The long-horizon study used {len(a['jobs'])} jobs including the failed attempt, "
            f"{a['seconds']:,} allocated GPU-seconds or {f(a['hours'],4)} of {a['config']['cap']} GPU-hours.")


GLOSSARY=r"""## Glossary

- **Family, case, held-out, PCG64** refer to an equilibrium type, one draw of amplitude $a$ and wave number $k$, exclusion from training and the random generator. L and T in tables or job names stand for Landau and two-stream.
- **Landau damping and two-stream growth** describe electric oscillations fading through mixing of velocities and an instability fed by counterpropagating beams. $F$ is the uniform equilibrium. Wave means the perturbation $f-F$. Field energy measures the spatial mean of squared electric field up to a constant.
- **Filamentation, tail and Nyquist mode** mean increasingly fine velocity structure, the relative norm in high spatial frequencies and the highest representable frequency. A velocity gap compares resolutions at shared nodes. Drift is relative change from the initial value. A final ratio divides the final norm or energy by its initial value.
- **$N$, $N_x$, $N_v$, $n$** mean nodes per axis, per position axis, per velocity axis and total grid points. $T$ is end time, $\Delta t$ is time per step and $\Delta v$ is the velocity spacing.
- **Spectral or fft, centred or fd, Strang** describe Fourier differentiation, centred finite differences and symmetric splitting of position and velocity updates. A coarse solve uses fewer points. Interpolation fills the requested grid between its nodes.
- **Peak, distribution, above, worst** mean maximum over sampled times, error scaled by the whole field norm, count of cases over target and largest case error. Median is the central value. Distances and errors use the Euclidean norm.
- **Network, bank, width $R'$, prefix** denote a trainable map from coordinates, the resulting ordered basis functions, how many are used and the subset starting at the first function. Fixed is the pilot architecture refitted on the new data. A snapshot is a training field at one time. SiLU is a smooth activation. Adam updates weights from loss gradients.
- **Span, tests $M$, seen, QR** refer to linear combinations of the bank, the number of smooth functions used to average the equation, minimum captured energy across bank columns and a matrix factorization into orthogonal and triangular parts. Singular value decomposition ranks training directions by their contribution. The weak solve fits averages of the governing equation.
- **Quadrature, $m$, $b$, next, finest, invalid** are integration by weighted sampling, total points, nodes per velocity axis, distance to the following rule, distance to the largest rule in that table and the number of failed cases. Off-mesh rules are independent of output resolution.
- **Crank–Nicolson, tolerance, main and tight** mean the implicit time step averaging both endpoint derivatives, the relative residual limit and the two levels of solver accuracy. $d$ is the step-halving distance and $s$ is the tolerance distance. Eligible counts pairs above the contamination limit. Insufficient is the fraction of resamples with too few pairs.
- **Slope, adjacent, CI** mean a fitted power exponent, an exponent between neighbouring settings and the confidence interval from resampling whole cases with replacement. Registered settings preceded production. Post-data checks followed observed results. A dash denotes a missing comparison or unavailable fit.
- **Floor, change, tolerance gap, time estimate, pass** refer to error remaining after refinement, the relative shift of median error, the relative effect of tightening the solve, the remaining time error inferred from step halving and whether the width meets the refinement criteria.
- **Query, evolve, decode, complete** mean one request after warm-up, advancing coefficients including initialization, evaluating the final field and their combined time. A throughput plateau is a range with comparable cost per grid point. The model timing label starting with w gives its width.
- **Match, winner, reselected, missing** mean satisfying the stated error condition, the cheapest eligible configuration, how many draws select the point-estimate winner again and how many draws lack a match. A joint match satisfies both error conditions.
- **Panel, attempt, job, GPU, commit** identify the measurement, archive folder, scheduler allocation, graphics processor and source revision. Compared counts numeric checks. Controls rejected counts deliberately corrupted comparisons above the limit. GPU-hours sum device allocation time, including failed work."""


def accuracy(a):
    c=a["config"]
    q=[a[k]['width']['rows'][-1] for k in KINDS]
    assert all(x["median"]<=c["bar"] for x in q)
    return (fr"At $T={c['horizon']:g}$, the width-{c['widths'][-1]} trained bank at {c['steps'][-1]} steps with the tight solver tolerance "
            fr"met the {pc(c['bar'])} perturbation target. Median peak error was **{pc(q[0]['median'])}** on Landau "
            fr"and **{pc(q[1]['median'])}** on two-stream. The worst cases were {pc(q[0]['worst'])} and {pc(q[1]['worst'])}, respectively.")


def scaling_summary(a):
    P=a['scale']['paths']
    N=a['scale']['N']
    return (fr"From ${N[0]}^{a['config']['dim']}$ to ${N[-1]}^{a['config']['dim']}$, "
            f"model evolution went from {ms(P['evolve']['median'][0])} to {ms(P['evolve']['median'][-1])} ms, "
            f"and decoding from {ms(P['decode']['median'][0])} to {ms(P['decode']['median'][-1])} ms. "
            f"On the throughput plateaus, exponents against total points were {f(P['fft']['slope'],4)} for spectral, "
            f"{f(P['fd']['slope'],4)} for centred and {f(P['decode']['slope'],4)} for decoding. "
            "The complete model had no qualifying plateau.")


def pilot(p):
    native=p["native"]
    return (fr"The [v1 pilot](pilot/REPORT.md) used fixed Fourier–Hermite features at $T={p['config']['T']}$. "
            f"Its {f(p['q5']['same_grid_ratio'],1)}× same-grid ratio compared unequal accuracies. "
            f"The interpolated coarse solver took {ms(native['seconds'][0])} ms versus {ms(native['seconds'][1])} ms for the model, "
            f"with distribution errors {pc(native['error']['median'][0])} and {pc(native['error']['median'][1])}. "
            "That ratio provides no evidence of an accuracy-matched speedup. The pilot data remain available.")


def winners(a,k,panel,criterion='both'):
    return [r['width'] for r in a[k][panel]['rows'] if r["width"] and r["matches"][criterion]['win']]


def headline(a):
    assert not any(winners(a,k,'challenge',g) for k in KINDS for g in ['median','worst','both'])
    assert not winners(a,'L','match')
    widths=winners(a,'T','match')
    assert widths
    return ("**No accuracy-matched speedup survived the expanded solver comparison.** "
            "Landau showed no speedup in either menu. The registered two-stream menu gave wins at widths "
            f"{seq(widths)}. Adding smaller spatial grids and intermediate step counts in the post-data "
            "challenge removed those wins. A win requires the entire interval for classical time divided by model time to exceed unity.")


def comparison(a):
    rows=[]
    for k in KINDS:
        for key,name in [('match','Registered'),('challenge','A3')]:
            rows.append([label(a,k),name]+[seq(winners(a,k,key,group)) or "none"
                                         for group in ['median','worst','both']])
    return tab(['Family','Menu','Median wins','Worst wins','Joint wins'],rows)


def report(a,p):
    c=a['config']
    out=[f"# {c['dim']}D Vlasov–Poisson with a trained coordinate bank",
         f"These results are final for the [v2 design](DESIGN-v2.md) with {a['L']['meta']['test']} held-out cases per family. The extended step, quadrature and solver comparisons are post-data checks.",
         accuracy(a),headline(a),comparison(a),example(a),
         "![Matched final field speed ratios by width and solver menu](matched-v2.svg)",
         f"Points compare median query times at matched median **and** worst-case final error. Width labels count bank functions. Bars give {c['CI']}% case-bootstrap intervals. The table lists winning widths for each criterion.",
         scaling_summary(a),pilot(p),
         "[Setup for Hari](SETUP-FOR-HARI.md) · [Fitted data](checks/fits-v2.json) · [Lab entry](LAB-LOG-ENTRY.md)",
         "## Problem and measurement",setup(a,p),methodology(a),training(a),convergence(a),width(a),
         matches(a),scaling(a),"![Grid cost and quadrature sensitivity](scaling-v2.svg)",
         "Both axes are logarithmic in each panel. The right panel uses the registered lattice sweep. The failed Landau rule is omitted.",
         quadrature(a),evidence(a),GLOSSARY]
    return "\n\n".join(out)+"\n"


def lab(a,p):
    jobs=seq(f"{x['attempt']} {x['job']}" for x in a['jobs'].values())
    c=a['config']
    return fr"""## 2026-12-17

### Vlasov–Poisson v2 · long-horizon trained coordinate bank

[Registration and amendments](DESIGN-v2.md) · [Generated report](REPORT.md) · [Setup for Hari](SETUP-FOR-HARI.md) · [Pilot lab entry](pilot/LAB-LOG-ENTRY.md)

Branch `exp/2026-12-17-vlasov4d`, lane `experiments/vlasov4d/`, Tufts `gpu` in `/cluster/tufts/paralab/tawal01/vlasov4d/`. {resource(a)} Jobs were {jobs}.

{accuracy(a)} Median final electric energy relative to its initial value was {fmt(a['L']['q1']['energy'][-1])} on Landau and {fmt(a['T']['q1']['energy'][-1])} on two-stream. Mesh slopes were {rate(a['L']['mesh'])} and {rate(a['T']['mesh'])}. Widest time orders were {rate(a['L']['time'][str(c['widths'][-1])])} and {rate(a['T']['time'][str(c['widths'][-1])])}. The registered width test left too few Landau widths for a rate. All widths passed with the post-data fine steps. The error dependence on width was nonmonotone.

{headline(a)} {example(a)}

{exception(a)}

{scaling_summary(a)}

{pilot(p)}

The first Landau training job failed to serialize divergent rollouts at $b={c['rules'][0]}$. Its scores were excluded. The repeat independently reproduced all {a['cross']['invalid']} failures. The all-rule Landau slope is unavailable. The registered two-stream slope was {rate(a['T']['quad']['fit'])}. {verification(a)} Archives were hash-checked and Tufts job directories removed.

Open questions include larger and less symmetric populations, timing a low-rank comparator, reducing lattice error and recovering offline costs. The post-data challenge does not establish a global classical optimum.
"""


def main():
    from plot2 import paired,scaling as cost
    a,p=[json.loads(Path("checks",fn).read_text()) for fn in ("fits-v2.json","fits.json")]
    outputs={"REPORT.md":report(a,p),"LAB-LOG-ENTRY.md":lab(a,p),"SETUP-FOR-HARI.md":hari(a,p),
             "matched-v2.svg":paired(a),"scaling-v2.svg":cost(a)}
    for name,content in outputs.items():
        dst=Path(name)
        if "--check" in sys.argv:
            if not dst.exists() or dst.read_bytes()!=content.encode():
                sys.exit("Stale "+name)
            print("Byte-identical",name)
        else:
            dst.write_text(content)


def example(a):
    rows=[next(x for x in a['T'][panel]['rows'] if x['width']==a['config']['pilot_width'])
          for panel in ['match','challenge']]
    b0=rows[-1]
    landau=next(r for r in a["L"]["challenge"]["rows"] if r["width"]==b0["width"])
    classical=landau["matches"]["both"]
    m,g=[r['matches']['both'] for r in rows]
    return (fr"For two-stream at $R'={b0['width']}$ and {a['config']['deployment']} steps, "
            f"the registered joint ratio was **{ratio(m)}**. In the post-data comparison it was **{ratio(g)}**. "
            f"In that check the model took {ms(b0['seconds'])} ms with {pc(b0['median'])} median and {pc(b0['worst'])} worst error. "
            f"The cheapest joint match ({ident(g['winner'])}) took {ms(g['seconds'])} ms with {pc(g['median'])} median "
            f"and {pc(g['worst'])} worst error. "
            f"That median error difference is smaller than the {pc(a['T']['q1']['time'])} maximum estimated "
            "reference time error. Close matches depend on the chosen reference. "
            f"On Landau at this width, the post-data joint match took {ms(classical['seconds'])} ms "
            f"versus {ms(landau['seconds'])} ms for the model, a ratio of {ratio(classical)}.")


if __name__=="__main__":
    main()
