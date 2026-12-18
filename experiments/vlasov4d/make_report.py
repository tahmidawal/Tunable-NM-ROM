"""Generated study artifacts. Formatting helpers from conv-complexity/make_report.py."""
import math, sys, json
from pathlib import Path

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


def nm(s):
    """Arm / configuration name for a table cell: components separated by ' · ' (no raw pipes)."""
    return str(s).replace('|', ' · ')


def tab(head, rows):
    esc = lambda c: str(c).replace('|', '\\|')
    out = ['| ' + ' | '.join(esc(c) for c in head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    for r in rows:
        assert len(r) == len(head), (head, r)
        out.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    return '\n'.join(out)



def seq(xs, fmt=str):
    return ', '.join(fmt(x) for x in xs)


def pc(x):
    return pct(x, 5)


def rate(x, d=4):
    return f"{f(x['slope'],d)} {ci(x['ci'],d)}"


def build(F):
    c, inv = F['config'], F['inventory']
    q1,q2,q3,q4,q5,q6 = [F['q'+str(i)] for i in range(1,7)]
    p, val = F['native'], F['validation']
    n, steps = q5['n'], q5['steps']
    dim, N, S, R = c['dimensions'], c['grids'], c['steps'], c['main_width']
    main = q4['rows'][-1]
    best = min(q4['rows'], key=lambda row: row['median'])
    grid = f"{N[-1]}^{dim}"
    coarse = f"{N[0]}^{dim}"
    typical = f"{c['timed_N']}^{dim}"
    size = c['cases']
    bar = pct(c['tolerance'])
    common = r'\times'.join(map(str,c['scoring']))
    total = sum(r['compared'] for r in inv.values())
    worst = max(r['worst'] for r in inv.values())
    failed = sum(x['failures'] for r in inv.values() for x in r['controls'].values())
    tried = sum(x['total'] for r in inv.values() for x in r['controls'].values())
    summary = (fr"At ${grid}$ and {c['timed_steps']} steps, the same-grid spectral solve took **{ms(n['fft']['median'][-1])} ms** and the complete model took **{ms(n['model']['median'][-1])} ms**. "
               fr"The ratio of median times was {f(q5['same_grid_ratio'],1)}×. The spectral solve was more accurate on the common lattice. "
               fr"Across the tested grids the cost exponents were {f(n['fft']['slope'],4)} for the spectral solver, {f(n['evolve']['slope'],4)} for model evolution, {f(n['decode']['slope'],4)} for decoding and {f(n['model']['slope'],4)} for the complete model.")
    comparison = (fr"In a separate **post-data** comparison on every ${grid}$ node, the ${coarse}$ spectral solver with interpolation took {ms(p['seconds'][0])} ms with {pc(p['error']['median'][0])} median error. "
                  fr"The model took {ms(p['seconds'][1])} ms with {pc(p['error']['median'][1])} median error. "
                  fr"Interpolation was faster in {p['coarse_faster']} of {size} cases and more accurate in {p['coarse_better']}. Both met the {bar} target in every case.")
    amplitude = (fr"At $R'={R}$ and {S[-1]} steps, the median maximum error on the common lattice was {pc(main['median'])} of the initial distribution norm, or {pc(q4['perturbation']['median'])} of the initial wave norm. "
                 fr"The lowest median was {pc(best['median'])} at $R'={best['w']}$.")
    out = []
    w = out.append
    w(f"# Grid cost and accuracy for {dim}D Vlasov–Poisson")
    w(fr"These results are final for the registered weak Landau family and {size} held-out cases. The extra whole-grid check is labelled post-data. [Design](DESIGN.md) · [Validation note](SETUP-FOR-HARI.md) · [Fit data](checks/fits.json)")
    w(summary)
    w(comparison)
    w(amplitude)
    w("![Warm query time versus grid size and model error versus quadrature size](scaling.svg)")
    w("Both axes are logarithmic. The right panel separates agreement with the finest quadrature rule from agreement with the full solver.")
    w("## What was measured")
    w(fr"""For electrons in a fixed uniform ion background we solve

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
-\Delta_x\phi=1-\int f\,dv,\qquad E=-\nabla_x\phi .
$$

Set $z=kx$ and give each periodic spatial direction length $2\pi/k$. Truncate each velocity to $[-{c['vmax']},{c['vmax']})$. The initial distribution is

$$
f_0=(1+a\cos z_1+a\cos z_2)\exp(-|v|^2/2)/(2\pi).
$$

Amplitude and wave number are independent uniforms on $[{c['a'][0]},{c['a'][1]})$ and $[{c['k'][0]},{c['k'][1]})$. PCG64 seeds {c['seeds']['train']} and {c['seeds']['test']} generated {c['cohort_size']} training and {size} disjoint test cases. Each training trajectory provided {c['training']['frames']} spectral snapshots on ${typical}$ with {c['training']['steps']} steps. At $T={c['T']}$ the largest primary phase increment on the coarsest velocity grid is {f(c['k'][1]*c['T']*(2*c['vmax']/N[0]),2)} radians, below $\pi/2$.

The coordinate network combines {c['features'][0]} fixed spatial Fourier features with {c['features'][1]} Gaussian–Hermite velocity products. Only the linear output weights are learned, by a singular value decomposition of projected snapshots. This gives an ordered continuous basis with a strong prior for a Maxwellian. The results test that particular architecture and a short, symmetric wave family.

At each prefix, pivoted QR and row energy select $M={c['test_multiplier']}R'$ smooth tests. We integrate transport by parts, neglect the velocity boundary flux for the decaying basis, form the field from the velocity integral, and project the tested equations by thin QR. The same tensor rule projects the initial field and assembles the linear and quadratic operators offline. A fixed-point solve advances Crank–Nicolson to relative residuals {seq(c['tolerances'],lambda x:f'{x:g}')} (main and tight). No output-grid array is used to advance the coefficients.""")
    w(r"""```mermaid
flowchart LR
  S["Training snapshots"] --> B["Ordered coordinate bank"]
  B --> O["Weak operators and input map"]
  Q["Off-mesh rule"] --> O
  O --> C["Solve for coefficients"]
  P["Amplitude and wave number"] --> C
  C --> D["Decode final field"]
  N["Requested grid"] --> D
  classDef fit fill:#ffedd5,stroke:#92400e
  classDef frozen fill:#e0f2fe,stroke:#075985
  classDef online fill:#dcfce7,stroke:#166534
  class S,B fit
  class Q,O frozen
  class C,D online
```""")
    w(fr"""Unless specified otherwise, each case contributes the maximum over {c['outputs']} equally spaced evolved times of $\|f-f_{{\rm ref}}\|_2/\|f_0\|_2$ on an ${common}$ lattice. The reference is the ${grid}$ spectral trajectory at {c['reference'][1]} steps. The wave denominator instead subtracts the unperturbed Maxwellian from $f_0$. Timed queries use final-time error alone.

Slopes fit log case medians against log resolution or cost variable. Brackets are {c['CI']}% percentile intervals from {c['B']} paired case resamples with seed {c['seed']}. Timing intervals capture variation across these cases on one GPU. They exclude hardware and training uncertainty. Adjacent slopes follow the displayed point order. All registered fits use all eligible points. No trajectory was excluded.""")
    w("## Q1. Spatial and temporal convergence")
    validation = fr"For $a={val['a']}, k={val['k']}$, damping was {f(val['gamma'],7)} and angular frequency {f(val['omega'],7)}, against {seq(val['target'])}. Peak relative mass, energy and norm drifts were {seq(val['drift'],sci)}. Halving gave orders {seq(val['orders'],lambda x:f(x,4))}."
    w(fr"""The spectral Strang solver uses exact Fourier shifts of the represented modes, with zero Nyquist derivative. The centred solver exponentiates the second-order difference symbol in each transport flow. Both invert Poisson spectrally. Neither needs an iterative full-grid solve.

{validation} [Signed trace and grid checks](SETUP-FOR-HARI.md).

Space varies $N$ through {seq(q1['N'])} at {q1['S'][-1]} steps against $N={N[-1]}$ at the same step. Time varies step count through {seq(q1['S'])} at $N={c['timed_N']}$ against each solver's own {c['reference'][1]}-step trajectory. The halving rows show distances to the next finer step and descriptive slopes. Power fits use $1/N$ or $\Delta t$.""")
    rows = []
    for solver,title in [('fft','Spectral'),('fd','Centred')]:
        for key,label in [('space','Space'),('time','Time'),('half','Halving')]:
            z = q1[solver][key]
            rows.append([title,label,seq(z['median'],sci),seq(z['worst'],sci),seq(z['above']),rate(z,5),seq(z['pairwise'],f)])
    w(tab(['Solver','Variable','Median','Worst','Cases above '+bar,'Slope [CI]','Adjacent'],rows))
    w(fr"""The spectral space slope describes rapid decay over this range. The last spatial difference ({sci(q1['fft']['space']['median'][-1])}) is comparable to the reference tail. Peak relative Fourier norms in the upper quarter of frequencies along $x,y,v_x,v_y$ were {seq(q1['tail'],sci)}. The median {S[3]}–{S[4]} step gap on ${grid}$ was {sci(q1['time_gap'])}. Assuming second order, one third of this gap estimates the fine time error at {sci(q1['uncertainty'])}. The finite time reference affects the finest direct comparisons, where the difference to the next step equals the difference to the reference. Successive halving gives the clearer order check.""")
    w("## Q2. Output resolution")
    w(fr"""Use $R'={R}$ and {S[-1]} tight steps. Evaluate the same coefficients on every node of each output grid against the restricted reference. The slope in $1/N$ was **{rate(q2,5)}**. It {'passes' if q2['flat'] else 'fails'} the registered flatness test requiring the entire interval within $\pm {c['flat']}$. Adjacent slopes were {seq(q2['pairwise'],lambda v:f(v,6))}. The largest change occurs on leaving the coarsest grid.""")
    w(tab(['$N$','Median','Worst','Cases above '+bar],[[x,pc(q2['median'][i]),pc(q2['worst'][i]),q2['above'][i]] for i,x in enumerate(q2['N'])]))
    w("## Q3. Model time order")
    w(fr"""For step counts {seq(S)}, $d$ compares consecutive rollouts at the main tolerance. At each end, $s$ compares the main and tight solves. Eligibility requires median $d$ at least {c['threshold']} times the larger endpoint median $s$. Every resample repeats this decision. The fit needs at least two eligible pairs. Adjacent orders here are medians of individual case orders.""")
    w(tab(["$R'$",'Median $d$','Endpoint medians $s$','Eligible / total','Adjacent orders','Order [CI]','Insufficient draws'],
          [[w0,seq(z['median'],lambda x:sci(x,1)),seq(z['contamination'],lambda x:sci(x,1)),
            f"{sum(z['qualified'])}/{len(z['qualified'])}",seq(z['median_case_order'],lambda x:f(x,3)),rate(z,5),pct(z['insufficient'])]
           for w0,z in q3.items()]))
    w("## Q4. Width floor")
    w(fr"""Tight steps increase from {S[-2]} to {S[-1]}. To qualify, both the absolute change in medians and the main-to-tight distance must be below {bar} of the finer median. The last column estimates the remaining time contribution as one third of the median anchor distance divided by the floor, conditional on second order.""")
    w(tab(["$R'$",'$M$','Median floor','Worst','Cases above '+bar,'Change / floor','Tolerance gap / floor','Qualified','Estimated time / floor'],
          [[z['w'],z['tests'],pc(z['median']),pc(z['worst']),z['above'],pct(z['change']),pct(z['solver']),'yes' if z['passed'] else 'no',pct(z['residual'])] for z in q4['rows']]))
    w(fr"""The all-width slope was **{rate(q4['rate'])}**, with adjacent rates {seq(q4['rate']['pairwise'],lambda v:f(v,3))}. All widths qualified. This rate includes the changing test counts. The slight increase at the widest prefix rules out monotone improvement here. With the wave denominator, {q4['perturbation']['above']} of {size} cases exceed {bar}.""")

    w("## Q5. Warm query cost")
    w(fr"""Job {inv['cost']['job']} on {inv['cost']['gpu']} measured all registered comparisons. We warmed each compiled path, ran a GPU burn-in before each block and retained {c['repetitions']} synchronized repetitions per case. The tables use medians over repetitions, then over cases. Each error comes from the timed output. The inputs and output stay on the GPU. Compilation, training, quadrature assembly, mesh-specific feature tables and transfers are outside the timer. The solver constructs the initial distribution. Model evolution includes its initial projection. The complete model timer spans evolution, synchronization and dense final decode. Stage medians need not add to the complete median.

### Varying grid size

At {c['timed_steps']} steps, fit time against $n=N^{dim}$, with $N$ increasing through {seq(N)}.""")
    names = dict(fft='Spectral', fd='Centred', model='Complete model', evolve='Evolution', decode='Decode')
    def costs(t):
        return tab(['Path','Median ms','Slowest case ms','Exponent [CI]','Adjacent'],
                   [[names[key],seq(z['median'],ms),seq(z['worst_case'],ms),rate(z),seq(z['pairwise'],lambda x:f(x,3))] for key,z in t.items()])
    w(costs(n))
    w(fr"""Evolution uses the same coefficient system across grids. Decode rose from {ms(n['decode']['median'][0])} to {ms(n['decode']['median'][-1])} ms. Writing a dense field requires work proportional to its size even when fixed costs mask that growth. The spectral solver wins at $N={N[0]}$ and the complete model is faster at the other measured sizes. This comparison fixes the step count. It gives no equal-error speedup guarantee.

### Varying step count

On ${typical}$, steps increase through {seq(c['solver_steps'])}. The final decode has fixed shape, so any trend in its latency should be treated cautiously.""")
    w(costs(steps))
    w("### Errors from timed queries")
    rows = []
    for label, panel in [('Grid',n),('Steps',steps)]:
        for name in ['fft','fd','model']:
            err = panel[name]['error']
            rows.append([label,names[name],seq(err['median'],pc),seq(err['worst'],pc),seq(err['above'])])
    w(tab(['Sweep','Path','Final median','Worst','Cases above '+bar],rows))
    w(fr"""In the registered job the ${coarse}$ spectral solver plus Fourier interpolation to ${grid}$ took {ms(q5['coarse']['seconds'])} ms. Its final median error was {pc(q5['coarse']['error']['median'])} on the common lattice. All those points coincide with coarse nodes. That score misses errors between nodes.

### Whole-grid sensitivity after seeing the data

Amendment A1 used job {inv['native']['job']} on {inv['native']['gpu']} with the same {c['timed_steps']} steps. Both queries in this table produce and score all {N[-1]**dim:,} nodes. Compare the times only within this table.""")
    w(tab(['Method','Median ms','Final median','Worst','Cases above '+bar],
          [[name,ms(p['seconds'][i]),pc(p['error']['median'][i]),pc(p['error']['worst'][i]),p['error']['above'][i]]
           for i,name in enumerate(['Coarse + interpolation','Complete model'])]))
    w(fr"""The coarse route was faster in {p['coarse_faster']} cases and won on both error and time in {p['coarse_both']}. The model had the lower error throughout. For a {bar} tolerance the coarse route remains the stronger measured alternative. A specialised low-rank tensor solver could provide a more demanding comparison. [Einkemmer and Lubich](https://arxiv.org/abs/1801.01103) evolve low-rank factors through lower-dimensional advection problems. We did not benchmark that method.""")
    w("## Q6. Off-mesh quadrature")
    q = q6['finest']
    w(fr"""At $R'={R}$ and {S[3]} tight steps, hold a shifted ${c['lattice']}\times{c['lattice']}$ spatial lattice fixed. Vary the Gauss–Legendre order $b$ per velocity axis so $m={c['lattice']}^2 b^2$. Each rule changes both the initial projection and the evolution operators. Point count is an offline assembly cost here. The solve uses precomputed tensors.""")
    rows = []
    for i,m in enumerate(q6['m']):
        ok_next = i < len(q6['m'])-1
        rows.append([q6['b'][i],m,pc(q6['error']['median'][i]),pc(q6['error']['worst'][i]),
                     q6['error']['above'][i],sci(q6['adjacent'][i]) if ok_next else '—',
                     sci(q['median'][i]) if ok_next else '—',sci(q['worst'][i]) if ok_next else '—'])
    w(tab(['$b$','$m$','Median error','Worst error','Cases above '+bar,'Median to next','Median to finest','Worst to finest'],rows))
    quadtext = fr"The registered descriptive slope of distance to the finest rule against $m$ was **{rate(q)}**. Adjacent slopes were {seq(q['pairwise'],f)}. At {q6['m'][0]:,} and {q6['m'][1]:,} points every case failed the {bar} accuracy target. At {q6['m'][2]:,} points every case passed."
    w(quadtext+" The wide spread of local slopes and the finite finest rule limit extrapolation. The finest rule itself has no finer quadrature check.")
    w("## Verification and limitations")
    w(fr"""Independent NumPy and SciPy checks used Hermite polynomials to rebuild the decoder from the archived weights. They re-scored solver samples, projected reference data including unresolved energy, and timed outputs. The coarse native check used an independently built interpolation matrix and its adjoint. The validation check also fitted the oscillation in amplitude and phase form. The worst score or statistic disagreement across {total:,} comparisons was {sci(worst)} against a {c['score_tolerance']:g} limit. Deliberately corrupting case or time alignment broke agreement in {failed:,} of {tried:,} comparisons.

The maximum absolute difference between common reference samples regenerated across jobs was {sci(F['refmax'])}. The largest absolute bank weight difference was {sci(F['bankmax'])}. Every log confirmed GPU execution with double precision and highest matmul precision. The validation log recorded a CPU affinity warning. Its GPU preflight and numerical checks passed. No timing conclusion uses that job.""")
    w(tab(['Panel','Attempt','Job','GPU','Commit','GPU seconds','Checked','Max difference','Control mismatches / total'],
          [[panel,f"[{z['attempt']}](runs/{z['attempt']}/output/result.json)",z['job'],z['gpu'],z['commit'][:10],
            z['seconds'],z['compared'],sci(z['worst']),', '.join(f"{k} {v['failures']}/{v['total']}" for k,v in z['controls'].items())]
           for panel,z in inv.items()]))
    resources = f"{len(inv)} completed jobs used {F['seconds']} allocated GPU-seconds ({f(F['hours'],6)} GPU-hours of {c['budget']}). All job directories were removed after checksum verification."
    w(resources+" No measurement was retracted. The coarse-lattice score is retained only for its sampled points. The study leaves longer horizons, other wave families, offline amortisation and specialised low-rank comparisons open.")

    w("## Glossary")
    w(fr"""- **Case, held-out, median and worst** refer to one parameter draw, a draw excluded from training, the central value and the largest value over cases. Counts above {bar} use the full initial norm unless explicitly marked.
- **Distribution and wave** mean the particle density over position and velocity, and its change from the unperturbed Gaussian. Landau damping is decay of the collective electric oscillation.
- **$N$, $n$, $T$, $\Delta t$** denote nodes per axis, total grid points, end time and time per step. A native score uses every requested point. A common score uses coincident samples.
- **Spectral, centred and Strang** refer to Fourier differentiation, centred finite differences, and the symmetric drift–kick–drift sequence. The Nyquist frequency is the highest frequency of an even grid. The tail measures energy near that limit as a relative norm.
- **Bank, prefix and width $R'$** mean ordered learned basis functions, the first functions in that order, and their count. Singular value decomposition orders directions by captured training energy. Hermite polynomials times a Gaussian describe velocity dependence.
- **Tests $M$ and QR** refer to the smooth functions used to average the equation and the orthogonal factorization used to combine those averages. Weak projection solves for coefficients using those averages. Crank–Nicolson averages the dynamics at both ends of each step.
- **$m$, $b$, quadrature** mean total integration nodes, nodes per velocity direction, and weighted sampling to approximate integrals. Off-mesh nodes are independent of the requested output. To next and to finest compare solutions from different rules. A dash means no comparison applies.
- **$d$, $s$, eligible, insufficient** describe the distance after halving the step, the change after tightening the solve, whether a distance clears the contamination threshold, and the fraction of bootstrap draws with too few eligible distances.
- **Floor, change, tolerance gap and estimated time** describe remaining error, change between fine-step medians, sensitivity to solver tolerance and the estimated error from finite time steps. Anchors are the finest two step sizes.
- **Slope, adjacent, CI** mean the fitted power exponent, the exponent between neighbouring settings and the case-bootstrap confidence interval formed by resampling complete cases. Registered choices preceded production. Post-data checks followed observation. Descriptive slopes summarize this range only.
- **Warm query, evolution and decode** mean a request after compilation, advancing the reduced coefficients including initialization, and evaluating the final distribution. The slowest case is the largest case median in milliseconds. GPU-seconds count allocated device time.
- **Panel, attempt, job and commit** identify the question, archived run directory, scheduler allocation and source revision. Checked counts comparisons. Max difference is the largest absolute disagreement. Control mismatches count errors caught by swapping cases or shifting times, including coefficient changes.
- **Adjoint** means the transpose of the linear interpolation map. A low-rank method stores separate factors in place of a dense field. PCG64 is the pseudorandom generator for the parameter draws.""")
    entry = fr"""## 2026-12-17

### Four-dimensional Vlasov–Poisson study

Final for [this design](DESIGN.md) on `exp/2026-12-17-vlasov4d` under `experiments/vlasov4d/`. The cluster namespace was `/cluster/tufts/paralab/tawal01/vlasov4d/`. [Generated report](REPORT.md) and [setup note for Hari](SETUP-FOR-HARI.md).

{seq([name+' '+v['job'] for name,v in inv.items()])}. {resources}

{validation} The centred space order was {rate(q1['fd']['space'])}. The model mesh slope was {rate(q2)} and the main time order was {rate(q3[str(R)])}. The conditional all-width slope was {rate(q4['rate'])}. {amplitude}

{summary}

{comparison}

{quadtext}

The independent checks covered {total:,} values with maximum absolute discrepancy {sci(worst)}. Case and time controls failed in {failed:,} of {tried:,} comparisons as intended. No result was retracted. The registered score misses coarse interpolation error between aligned nodes, which motivated amendment A1. The smallest width and coarse quadrature rules missed the accuracy target. Fixed hidden features, the short weak-wave family, the small cohort and the absence of a timed low-rank solver limit generalization. Longer horizons and offline cost recovery remain open.
"""
    return '\n\n'.join(out)+'\n',entry


def main():
    from plot import chart
    F = json.loads(Path('checks/fits.json').read_text())
    report, entry = build(F)
    for name, text in [('REPORT.md',report), ('LAB-LOG-ENTRY.md',entry), ('scaling.svg',chart(F))]:
        text = text.replace('](DESIGN.md)','](../DESIGN.md)').replace('](checks/','](../checks/').replace('](runs/','](../runs/')
        path = Path('pilot')/name
        if name=='scaling.svg':
            if '--check' in sys.argv:
                assert Path(name).read_bytes()==text.encode()
            else:
                Path(name).write_text(text)
        if '--check' in sys.argv:
            if not path.exists() or path.read_bytes()!=text.encode():
                sys.exit('Stale '+name)
            print('Byte-identical', path)
        else:
            path.write_text(text)
    import publish2
    publish2.main()


if __name__ == '__main__':
    main()
