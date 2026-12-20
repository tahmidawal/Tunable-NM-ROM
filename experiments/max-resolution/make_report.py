"""Regenerate the report, lab entry, tables and figures from verified jobs."""
import argparse
from collections import Counter
import tempfile
from pathlib import Path
from analyze import PLAN,META,LABEL,ROLES,load,ms,pct,seq,valid_split
from tables import number,table,csv_data,choice_table,pair_table,model_table,fit_table,classical_table,skipped,status
from figures import render


def attempts(stats):
    rows=[]
    for s in stats:
        tag=s['attempt']
        root=f'runs/{tag}'
        use=s.get('excluded','used' if s['status']=='COMPLETED' else 'rejected')
        rows.append([f"[{tag}]({root}/verified.json)",s['job'],s['status'],s['seconds'],use,
                     f"[{s['commit'][:10]}]({root}/archive/MANIFEST.sha256)",f"[logs]({root}/archive/logs)"])
    return table(['Attempt','Job','State','GPU seconds','Use','Commit','Evidence'],rows)


def summary(panels):
    rows=[]
    for p in panels:
        for name in p.models:
            valid=p.rows('model',name,True)
            last=valid[-1] if valid else None
            rows.append([p.name+' · '+LABEL[name],p.side_label(last['side']) if last else '—',
                         number(ms(last)),pct(last['error']) if last else '—',
                         pct(max(last['peaks'])) if last else '—',p.cross[name] or '—',
                         seq(p.wins(name,'faster')),seq(p.wins(name,'slower'))])
    return table(['Family and model','Last n','Total ms','Median*','Worst*','Decode first exceeds solve at n',
                  'Faster at n','Slower at n'],rows)


def decision(panels):
    matches=[a for p in panels if not p.tag.endswith("x") for k in p.models for a in p.pairs[k]]
    fast=sum(a['verdict']=='faster' for a in matches)
    slow=sum(a['verdict']=='slower' for a in matches)
    ties=sum(a['verdict']=='tie' for a in matches)
    return (f"**The model was faster in {fast} of {fast+slow+ties} eligible primary comparisons** against the fastest qualifying coarse solver including interpolation. "
            f"The standard solver was faster in {slow}. Each comparison covers a single family, model and output grid. "
            f"Both held-out median errors had to be at most {pct(PLAN['target'])}. Their actual errors can differ.")


def extent(panels):
    by_tag={p.tag:p for p in panels}
    def top(tag):
        p=by_tag[tag]
        return min(max(p.ranges[k]) for k in p.models)
    def size(n,d):
        return '$'+str(n)+'^'+str(d)+'$'
    return ('The largest validated outputs were '+size(top('b2'),2)+' and '+size(top('b3'),3)+
            ' for Burgers, '+size(min(top('easyx'),top('shearx')),2)+' and '+size(top('hard'),3)+
            ' for Navier–Stokes, and '+size(min(top('landau'),top('stream')),4)+' for both Vlasov–Poisson families. '
            'These are full device outputs. Accuracy was checked on a smaller lattice, so the extra points do not establish additional resolved physics.')


def coverage(panels):
    lines=[]
    for p in panels:
        if p.cfg.get('replication'):
            continue
        highest=[]
        for name in p.methods:
            ok=[r['side'] for r in p.rows('native',name,True) if r['qualifies']]
            highest.append(LABEL[name]+' '+(p.side_label(max(ok)) if ok else '—'))
        stop=next((s for s in p.data['skips'] if s.get('role')=='model'),None)
        size=stop['side'] if stop else '—'
        output=number(stop['memory']['bytes']['dense output']/1e9) if stop else '—'
        lines.append([p.name,', '.join(highest),size,output,stop['reason'] if stop else 'end of ladder'])
    return table(['Family','Last eligible native n by solver','First model stop n','Output alone GB','Reason'],lines)


def cost_driver(panels):
    primary=[(p,k) for p in panels if not p.tag.endswith('x') for k in p.models]
    last=[p.rows('model',k,True)[-1] for p,k in primary]
    count=sum(valid_split(r) and ms(r,'decode')>ms(r,'solve') for r in last)
    cube=next(p for p,k in primary if p.tag=='b3')
    r=cube.rows('model','Model',True)[-1]
    fit=cube.fit
    return (f"**Decoding took longer than solving at the largest grid for {count} of {len(last)} primary model series.** "
            f"In the Burgers cube at $n={r['side']}$ the solve took {number(ms(r,'solve'))} ms. "
            f"Evaluating the fields took {ms(r,'decode')/1000:.2f} seconds of the {ms(r)/1000:.2f} seconds per query. "
            f"The fitted exponents against grid count were {fit['Model solve']['alpha']:.4f} for the solve and "
            f"{fit['Model decode']['alpha']:.4f} for decoding. The cost of returning the full grid grew almost linearly with its point count.")


def comparison(p,k):
    text=[]
    for state,label in [('faster','was faster'),('slower','was slower'),('tie','tied')]:
        if sides:=p.wins(k,state):
            text.append(label+f" at $n$ = {seq(sides)}")
    line=f"**{LABEL[k]}** "+(' and '.join(text) if text else 'had no eligible comparison')+'.'
    misses=p.wins(k,'no qualifying comparator')
    if misses:
        line+=f" No coarse solver passed on evaluation at $n$ = {seq(misses)}."
        rows=[r for method in p.methods for r in p.rows('coarse',method,True) if r['side'] in misses]
        if rows:
            row=min(rows,key=lambda r:r['error'])
            line+=f" The best sampled median there was {pct(row['error'])}* for {LABEL[row['method']]}."
    missed=p.wins(k,'model missed target')
    if missed:
        line+=' The model missed the target at $n$ = '+seq(missed)+'.'
    valid=p.rows('model',k,True)
    if valid:
        r=valid[-1]
        if valid_split(r):
            line+=(f" At $n={r['side']}$ the solve took {number(ms(r,'solve'))} ms "
                   f"and decoding took {number(ms(r,'decode'))} ms.")
    return line


def verification(stats):
    return table(['Attempt','Admitted','Rejected','Samples','Job maximum','Local maximum','Swap minimum',
                  'Shift minimum','Affinity warnings'],
                 [[s['attempt'],s['accepted'],s['rejected'],s['replays'],
                   *[f"{s[k]:.3g}" for k in ('job_max','local_max','swap_min','shift_min')],s['affinity']]
                  for s in stats if 'replays' in s])


def check_summary(panels,stats):
    jobs=[s for s in stats if 'replays' in s]
    admitted=sum(s['accepted'] for s in jobs)
    rejected=sum(s['rejected'] for s in jobs)
    assert sum(len(p.data['rows']) for p in panels)==admitted+rejected
    samples=sum(s['replays'] for s in jobs)
    gaps=[r['gap'] for p in panels for r in p.test if r['accepted'] and r['model']]
    charts=1+sum(2*(1 if p.cfg.get('replication') else len(ROLES)) for p in panels)
    return (f"The {len(jobs)} retained jobs contributed {admitted+rejected:,} measured settings. "
            f"We admitted {admitted:,} and rejected {rejected}, including development screens. "
            f"Across {samples:,} saved returns the largest job replay discrepancy was {max(s['job_max'] for s in jobs):.3g}. "
            f"The largest independent local score difference was {max(s['local_max'] for s in jobs):.3g}. "
            f"The smallest score changes for the wrong case and wrong time were {min(s['swap_min'] for s in jobs):.3g} and {min(s['shift_min'] for s in jobs):.3g}. "
            f"The largest gap between the stage sum and the separately timed total was {pct(max(gaps))}. "
            f"The report contains {charts} figures.")


def exclusions(panels):
    rows=[]
    for p in panels:
        for dev in (True,False):
            bad=[r for r in p.data['rows'] if r['dev']==dev and not r['accepted']]
            if not bad:
                continue
            counts=Counter(map(status,bad))
            rows.append([p.name,'development' if dev else 'held-out',len(bad),
                         counts['nonfinite'],counts['error above unity'],counts['solver gate'],
                         counts['audit failed'],seq(sorted(set(LABEL[r['method']] for r in bad)))])
    return table(['Family','Cases','Rejected','Nonfinite','Error above unity','Solver failed',
                  'Audit failed','Methods affected'],rows)


def failed(stats):
    notes=[]
    for s in stats:
        if s.get('excluded')=='A1':
            notes.append(f"Job {s['job']} ({s['attempt']}) is excluded in full. At $n={s['failed_n']}$ the coarse Strang transfer logged repeated requests for {s['failed_bytes']/1e9:.4g} GB, the size of the contiguous two-frame field. The allocator did not identify the buffer by name. The replacement returns dense slabs.")
        elif s['status']!='COMPLETED':
            notes.append(f"Job {s['job']} ({s['attempt']}) ended {s['status']} and is excluded in full.")
    return '\n\n'.join(notes) or 'No jobs were discarded.'


def model_note(p):
    if p.cfg.get("replication"):
        return f"Post-data A3 replication. The original {p.cfg['dev']} cases were used for selection and the next {PLAN['cases']} for independent evaluation. This tests the coarse comparison separately after the primary choice missed on evaluation."
    if p.cfg.get("tiled"):
        return "Post-data A2 extension. This separate job rebuilds the same bank output in strips. Its times and fits stand alone. The overlapping sides are repeated measurements, excluded from the primary win count."
    if p.tag=='hard':
        meta=next(v['meta'] for v in p.data['setups'] if v['kind']=='Span')
        rule='relative to the available test space' if meta['relative'] else 'absolute'
        return (f"The bank-only span uses bank side {meta['bank_side']} and {meta['M']:,} tests compressed to {meta['rows']} rows. "
                f"The energy criterion was {rule}. The least-covered column retained {pct(meta['seen'])} of its full energy. "
                "The head uses the larger frozen grid and a learned coefficient map. This comparison changes both initialization and bank discretization.")
    if p.tag.startswith("shear"):
        return ('This secondary panel keeps the learned bank. On the smaller grids the Fourier decoder removes unresolved frequencies. '
                'The input projection can alias frequencies there. Treat those results as diagnostics.')
    if p.tag.startswith('b'):
        return ('The decoder evaluates the coordinate network in tiles inside each query. '
                'Earlier timings cached the full basis and excluded its build. Their decoder costs have a different meaning.')
    if p.d==4:
        return ('Error is relative to the perturbation from equilibrium. The comparison covers only the returned output times. '
                'All model and interpolated fields remain on the device, including those returned as slabs.')
    return 'The bank follows the vortex centers. The returned arrays contain both velocity components.'


def detail(p):
    c=p.cfg
    out=[f'## {p.name}',model_note(p)]
    for k in p.models:
        out.append(comparison(p,k))
        out.append(pair_table(p,k))
    reference='CC' if p.tag.startswith('b') else 'spectral Strang' if p.d==4 else 'spectral strip' if p.tag.startswith("shear") else 'spectral CN/AB2'
    out.append(f"Starred errors are provisional. The {reference} reference uses side {c['ref'][0]} with {c['ref'][1]} nominal steps. "
               f"Score side {c['score']} uses nested samples. The dagger marks an output with no finer reference. "
               f"Seed {c['seed']} gives {c['outputs']} positive outputs per case through $T={c['T']}$. The development anchor is $n={c['anchor']}$.")
    out.extend(['### Development choice',choice_table(p)])
    items=[f"{LABEL[name]} at $n={m}$ with {steps} nominal steps" for name,(m,steps) in p.data['coarse'].items()]
    out.append('The coarsest qualifying development settings were '+', '.join(items)+'.' if items else 'No coarse solver qualified on development.')
    out.extend(['### Model stages',model_table(p)])
    for role,title in ROLES.items():
        if c.get("replication") and role!="coarse":
            continue
        label=p.tag+'-'+role
        out.extend([f'### {title}',f'![{p.name} stages and {title.lower()} timings](figures/{label}.png)',
                    f'![{p.name} error-labelled time snapshots for {title.lower()}](figures/{label}-snapshots.png)',
                    classical_table(p,role)])
    out.extend(['### Growth with output size',fit_table(p),'### Missing and rejected configurations',skipped(p)])
    invalid=[r for r in p.test if not r['accepted']]
    out.append(f"{len(invalid)} held-out cells failed validation. Rejected times are diagnostics only. "
               "The [point table](points.csv) includes every development screen and measured held-out configuration.")
    return '\n\n'.join(out)


GLOSSARY=r'''## Glossary

- **Family, case and seed** describe a problem distribution, one initial condition and the number used to reproduce the draw. Development cases select settings. Held-out cases measure the frozen choices.
- **Side $n$, source, output and points** give the count per axis, the solver grid, the requested return grid and $N=n^d$ for dimension $d$. Burgers counts intervals and returns both walls. Components and times do not multiply the plotted count. A dagger means the reference is no finer.
- **Bank, width and span** mean the frozen list of learned fields, its retained length $R$ and all their linear combinations. A head is a learned map from a smaller vector into coefficients. Encoding finds initial coefficients. Solving advances them. Decoding turns them into full fields.
- **Rule, quadrature and tests** specify how the equations are integrated and compared against smooth functions. $m$ counts integration sites and $M$ counts tests. Fibonacci, Gauss and lattice specify point placements. A coverage rule retains enough tests to see a prescribed share of each field. Compression removes redundant test directions.
- **Weak solve and LSPG** mean fitting the equations after integrating against tests. Least-squares Petrov–Galerkin minimizes the resulting residual. A residual measures the mismatch in the equations. Fixed sweeps are prescribed updates without a convergence certificate.
- **CC and UB** are centered differences with Crank–Nicolson time stepping and upwind differences with backward Euler. CC replaces its opening pair of steps with four half steps. Newton updates a nonlinear equation. BiCGStab iteratively solves the linear system in each update.
- **NS, spectral, strip and CN/AB2** refer to Navier–Stokes, solving in Fourier waves, using only the repeated part of the shear flow, and Crank–Nicolson diffusion with Adams–Bashforth transport. Fourier modes are periodic waves. Aliasing means a fine wave looks like a different wave on a coarse grid.
- **FD-FFT, FD CG and FD MG-PCG** use finite differences and respectively a fast Fourier transform, conjugate gradients or conjugate gradients aided by a hierarchy of grids. Pressure and viscous counts are mean iterations per step, then median over cases. Direct indicates no iterative linear solve.
- **VP, Strang and centered Strang** mean Vlasov–Poisson, an alternating transport and electric field update, and that split with a centered finite-difference transport symbol. Equilibrium is the unperturbed particle distribution. The ripple is the deviation from it.
- **Steps, iterations, source solve and interpolation** count actual time advances, solver updates per advance, time on the source grid and time to evaluate the answer on the requested grid. The nominal count precedes any startup subdivision. An identity transfer costs zero. Median stage times need not sum to the median total.
- **ms, total and gap** are milliseconds, independently measured complete latency and relative difference between the stage sum and that total. A missing stack indicates a failed timing check. The log axis places equal factors equally far apart. Read boundaries, since segment heights on this axis are not time shares.
- **Median, worst, over, outliers and gate** give the middle peak error, largest peak error, count over target, count above three times the median and whether the cell passed validation and accuracy. Starred errors are sampled against a finite reference. A dash means unavailable. Nonfinite means a value was undefined or infinite.
- **Native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The fastest eligible solver is chosen among coarse paths meeting the held-out target.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.'''


def build(panels,stats):
    total=sum(s['seconds'] for s in stats)
    budget=f"{len(stats)} jobs used {total:,} GPU seconds ({total/3600:.4f} GPU-hours) of the {PLAN['budget']/3600:g} GPU-hour budget."
    caveat=('Starred errors are provisional because the reference and scoring lattice are finite. '
            'A dagger means the output side equals or exceeds the reference side. Empty lists use a dash. '
            'Last n is the largest measured, validated model output. Hardware limits may lie beyond it.')
    lead=[extent(panels),decision(panels),cost_driver(panels),budget,
          '![Within-job comparison at each output resolution](figures/overview.png)',caveat,summary(panels),
          'The primary count includes both family B models. It excludes the separate tiled extensions and the fresh-case replication. Each row stands alone. '
          'Tiled means that we returned the planar velocity fields in strips to reduce temporary memory. '
          'The crossover is the first measured side where decoding was slower than solving. If this occurs at the smallest size, the actual crossing may be earlier.',
          '## Where each solver stopped',coverage(panels),
          'A dash in the native column means no tested setting passed all gates. The final columns show the first omitted model output and its exact array size rounded to GB. '
          'A projected stop includes workspace. The per-problem tables itemize those reservations and separate them from time and search limits.']
    gate=(f"Each admitted cell reproduced its own saved scores and the model was independently decoded at the sample nodes. "
          f"The jobs and separate NumPy check required discrepancies below {PLAN['audit']:g}. "
          f"Every swapped-case and cyclic positive-time control had to change at least one score by more than {PLAN['negative']:g} per case. "
          "The minima below cover admitted cells only. Counts include development. The logs retain any host thread placement warnings.")
    provenance=("Every accepted run used an NVIDIA H200, `jax_backend=gpu`, float64 and highest matmul precision. "
                "Each attempt links to its commit manifest. The archived result JSON records the GPU identifier, parameters, grid, seed, model, iteration counts, all timing repetitions and scores. "
                "Samples and coefficients are stored locally in per-attempt evidence archives, with [SHA256 hashes](LARGE_FILES.sha256). "
                "The collector checked hashes before removing each remote directory. "
                "Repeated cases matched the original draw parameters and the SHA256 hashes of the saved reference arrays. The fresh cases had distinct reference hashes.")
    methodology=[
        '## How to read the comparisons',
        f"The [registered design](DESIGN.md) and [menus](plan.json) fix {PLAN['dev']} development cases per primary panel, {PLAN['cases']} separate evaluation cases and {PLAN['reps']} evaluation repetitions. "
        "We chose the cheapest qualifying model on the anchor grid and reused it at every size. For each standard solver we tried nominal step counts from fewest to most. The first passing choice has the largest tested step. The coarse path searched grids from smallest to largest first.",
        'The **native** curves measure the cost of running directly on the requested grid. **Coarse plus interpolation** measures the cost of delivering those same output sizes from a smaller solve. **Earlier step count** reruns the previous standard settings. Only the middle comparison determines the winner. An above-target result remains visible. A failed validation removes the point from the plots and fits.',
        r'For each case take the largest sampled error over positive output times, $e=\max_j\|y_j-r_j\|_2/D_j$. Here $r$ is the regenerated reference. Use $D_j=\|r_0\|_2$ for fluids and $D_j=\|r_j-F\|_2$ for the kinetic perturbation about equilibrium $F$. Every score uses the actual returned fields. There is no carried error.',
        f"Times are medians within case and then across cases, after warm-up and a {PLAN['burn']:g} s clock burn before each block. "
        f"Synchronize each stage and separately synchronize a complete invocation at its end. Hide the stack if the discrepancy exceeds {pct(PLAN['additivity'])}. "
        "The coarse total includes a barrier after the solve and another after interpolation. Geometry, compilation, transfers to the host and scoring are outside all measurements.",
        r'Fit $\log t=a+\alpha\log N$ over at least three validated sizes. '+
        f"The intervals cover the central {META['interval'][1]-META['interval'][0]:g}% of {PLAN['bootstrap']:,} paired case resamples. They are descriptive with so few cases. "
        "Stage fits also require the split check. Changing step counts, the switch to slabs and launch overhead can influence the fitted exponents.",
        'The [point table](points.csv) gives the numbers behind every panel, including single-call development screening for standard methods. Errors in that file are fractions. The tables here give percentages. The [regeneration instructions](README.md) cover independent checks and the full archive.',
        '## What was excluded or corrected',failed(stats),exclusions(panels),
        'The table counts each invalid setting once, even when it serves more than one curve. A nonfinite field takes precedence over the other checks. '
        'A single case with peak relative error above unity also rejects the entire setting, even when the median looks good. '
        'Finite errors above the target can still be plotted when they pass these broader checks.',
        'The previous total-time graphic used different accuracy levels and GPU types. It cannot support a common-target speed claim. Here every speed comparison stays within one allocation. Neither native times nor earlier configurations imply that both methods attained equal error.',
        '## Execution and verification',check_summary(panels,stats),provenance,attempts(stats),gate,verification(stats)]
    report=['# How far can the solvers go on one H200?',*lead,*methodology,*[detail(p) for p in panels],GLOSSARY]
    log=['## '+META['date'],f"### Maximum resolution on H200 · {META['branch']}",
         extent(panels),decision(panels),cost_driver(panels),budget,'The lane is `experiments/max-resolution/`. The Tufts namespace was `max-resolution`. '+provenance,
         attempts(stats),caveat,summary(panels),check_summary(panels,stats),gate,verification(stats),failed(stats),exclusions(panels),
         'The primary count includes both family B models and excludes the post-data extensions. The primary Burgers cube comparator missed on held-out cases. The fresh-case replication is a separate sensitivity check. '
         'The earlier mixed-accuracy total plot cannot substantiate a common-target speedup. The new Burgers decoder pays for on-demand feature evaluation. '
         'Open questions include denser scoring, larger held-out cohorts, and extending the native methods past their time and memory reservations. '
         'See [the generated report](REPORT.md) and [design](DESIGN.md) for every measured point and omission.']
    return {'REPORT.md':'\n\n'.join(report)+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(log)+'\n',
            'points.csv':csv_data(panels)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    panels,stats=load()
    artifacts=build(panels,stats)
    with tempfile.TemporaryDirectory(dir='.tmp') as work:
        dest=Path(work)
        render(panels,dest/'figures')
        for name,contents in artifacts.items():
            (dest/name).write_text(contents)
        files=sorted(p.relative_to(dest) for p in dest.rglob('*') if p.is_file())
        assert {p for p in files if p.suffix=='.png'}=={
            Path(s.split('](',1)[1][:-1]) for s in artifacts['REPORT.md'].splitlines() if s.startswith('![')}
        assert len(artifacts['points.csv'].splitlines())==1+sum(len(p.data['rows']) for p in panels)
        for p in files:
            if args.check:
                assert p.read_bytes()==(dest/p).read_bytes(),p
            else:
                p.parent.mkdir(exist_ok=True)
                (dest/p).replace(p)
        assert set(Path('figures').glob('*.png'))=={p for p in files if p.suffix=='.png'}
        print('Byte-identical' if args.check else 'Generated',len(files),'files')
    print(decision(panels))


if __name__=='__main__':
    main()
