"""Regenerate the report, lab entry, tables and figures from verified jobs."""
import argparse
from collections import Counter
import tempfile
from pathlib import Path
from analyze import PLAN,META,LABEL,ROLES,ms,pct,seq,valid_split,fit
import numpy as np
import json
import re
from menu import A4,schedules
from a4stats import load,point_csv,grid_errors,MODES,Panel
from verify import digest
import verify4
from figures import key
from audit4 import grids
from tables import number,table,classical_table,skipped,status,errors,counts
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

def verification(stats):
    return table(['Attempt','Admitted','Rejected','Samples','Double replay maximum','Local maximum','Swap minimum',
                  'Shift minimum','Affinity warnings'],
                 [[s['attempt'],s['accepted'],s['rejected'],s['replays'],
                   *[f"{s[k]:.3g}" for k in ('job_max','local_max','swap_min','shift_min')],s['affinity']]
                  for s in stats if 'replays' in s])


def exclusions(panels):
    rows=[]
    for p in panels:
        for dev in (True,False):
            bad=[r for r in p.data['rows'] if r['dev']==dev and not r['accepted']]
            if not bad:
                continue
            counts=Counter(map(status,bad))
            rows.append([p.name+(' · endpoint' if p.cfg.get('endpoint') else ''),'development' if dev else 'held-out',len(bad),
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


GLOSSARY=r'''## Glossary

- **Family, case and seed** describe a problem distribution, one initial condition and the number used to reproduce the draw. Development cases select settings. Evaluation cases check the choices and can trigger a fallback.
- **Side $n$, source, output and points** give the count per axis, the solver grid, the requested return grid and $N=n^d$ for dimension $d$. Burgers counts intervals and returns both walls. Components and times do not multiply the plotted count. A dagger means the reference is no finer.
- **Bank, width and span** mean the frozen list of learned fields, its retained length $R$ and all their linear combinations. A head is a learned map from a smaller vector into coefficients. Encoding finds initial coefficients. Solving advances them. Decoding turns them into full fields.
- **Rule, quadrature and tests** specify how the equations are integrated and compared against smooth functions. $m$ counts integration sites and $M$ counts tests. Fibonacci, Gauss and lattice specify point placements. A coverage rule retains enough tests to see a prescribed share of each field. Compression removes redundant test directions.
- **Weak solve and LSPG** mean fitting the equations after integrating against tests. Least-squares Petrov–Galerkin minimizes the resulting residual. A residual measures the mismatch in the equations. Fixed sweeps are prescribed updates without a convergence certificate.
- **CC and UB** are centered differences with Crank–Nicolson time stepping and upwind differences with backward Euler. CC replaces its opening pair of steps with four half steps. Newton updates a nonlinear equation. BiCGStab iteratively solves the linear system in each update.
- **NS, spectral, strip and CN/AB2** refer to Navier–Stokes, solving in Fourier waves, using only the repeated part of the shear flow, and Crank–Nicolson diffusion with Adams–Bashforth transport. Fourier modes are periodic waves. Aliasing means a fine wave looks like a different wave on a coarse grid.
- **FD-FFT, FD CG and FD MG-PCG** use finite differences and respectively a fast Fourier transform, conjugate gradients or conjugate gradients aided by a hierarchy of grids. Pressure and viscous counts are mean iterations per step, then median over cases. Direct indicates no iterative linear solve.
- **VP, Strang and centered Strang** mean Vlasov–Poisson, an alternating transport and electric field update, and that split with a centered finite-difference transport symbol. Equilibrium is the unperturbed particle distribution. The ripple is the deviation from it.
- **Steps, iterations, source solve and interpolation** count actual time advances, solver updates per advance, time on the source grid and time to evaluate the answer on the requested grid. The nominal count precedes any startup subdivision. An identity transfer costs zero. Median stage times need not sum to the median total.
- **ms, total and gap** are milliseconds, independently measured complete latency and relative difference between the stage sum and that total. A missing group of bars indicates a failed timing check. The log axis places equal factors equally far apart.
- **Median, worst, over, outliers and gate** give the middle peak error, largest peak error, count over target, count above three times the median and whether the cell passed validation and accuracy. Starred errors are sampled against a finite reference. Dev denotes development. A solver gate checks residuals, iteration status and replay. A dash means unavailable. Nonfinite means a value was undefined or infinite.
- **Historical native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The new comparison ranks all admissible schedules by time to the common grid.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.'''



GLOSSARY+=r'''
- **Transfer and direct** distinguish evaluating the bank on a smaller source with interpolation from evaluating it at the requested output size. In A4, decode included both bank evaluation and interpolation. In A7 these are timed separately. A tile or slab is a strip of the output array.
- **Own grid and charged input** mean the initial field is already on the solver's working grid or it has to be converted from the requested grid inside the clock. A persistence control returns the initial field at all times.
- **Aligned and shifted** refer to a regular subset of grid nodes and another subset displaced from the first. An anchor is the grid used to select settings. A source witness is a higher-resolution or longer-schedule development check. A bracket requires tested alternatives on both sides of the selected setting.
- **Fallback, ratio, margin and tie** mean switching to a replacement after an evaluation miss, standard time divided by model time, the percentage of standard time saved, and a difference inside the timing band. A negative margin means extra time spent. A case interval resamples the same evaluation cases across sizes.
- **Float64 and float32** denote double and single precision. Highest refers to the matrix multiplication setting. SHA256 is a file fingerprint. A cell ID locates the matching raw evidence within one job.
'''


def plot(slug,alt):
    return f'![{alt}](figures/{slug}.png)'

def score(r):
    if not r:
        return '—'
    if None in r['peaks']:
        return 'nonfinite'
    return pct(r['error'])+' / '+pct(max(r['peaks']))


def boundaries(panels,raw):
    lines=[]
    for p in panels:
        history=[raw[p.tag]]
        if p.tag in ('easy','shear'):
            history.append(raw[p.tag+'x'])
        highest=[]
        for k in p.methods:
            ok=[r['side'] for before in history for r in before.rows('native',k,True) if r['qualifies']]
            highest.append(LABEL[k]+' '+(p.side_label(max(ok)) if ok else '—'))
        n=p.sides[-1]
        stop=next((s for s in history[-1].data['skips'] if s.get('role')=='model' and s['side']>n),None)
        size=stop['side'] if stop else '—'
        gb=number(stop['memory']['bytes']['dense output']/1e9) if stop else '—'
        lines.append([p.name,p.side_label(n),', '.join(highest),size,gb,stop['reason'] if stop else 'end of ladder'])
    return table(['Family','Returned n','Largest native n meeting the original median target','Next n','Output alone GB','Stop'],lines)


def history_cube(p):
    lines=[]
    for r in p.rows('model','Model',True):
        n=r['side']
        for mode in ('coarse','native'):
            b=p.index.get((mode,'CC',n))
            if b and b['qualifies']:
                lines.append([p.side_label(n),number(ms(r)),score(r),mode,b['mesh'],number(ms(b)),score(b),
                              f'{ms(r)/ms(b):,.2f}×'])
    return table(['n','Direct ms','Model median / worst*','CC','CC n','CC ms','CC median / worst*','Direct / CC'],lines)


def fits(items):
    lines=[]
    for label,result in items:
        if not result:
            lines.append([label,'—','—','too few sizes'])
        else:
            lo,hi=result['interval']
            lines.append([label,seq(result['sides']),f"{result['alpha']:.4f}",f'{lo:.4f} to {hi:.4f}'])
    return table(['Series','Fitted n',r'$\alpha$','Case interval'],lines)


def historical(p):
    out=['### '+p.name]
    if p.cfg.get('replication'):
        out.append('Separate fresh-case replication after the original Burgers miss. It used the original cases for development. Its clocks remain separate.')
        out.append(history_cube(p))
        for r in ('coarse',):
            out.append(classical_table(p,r))
        return '\n\n'.join(out)
    if p.tag=='b3':
        out.extend(['These within-job comparisons use the original direct decoder and qualifying native CC runs.',
                    history_cube(p)])
    draws=np.random.default_rng(PLAN['seed']).integers(0,PLAN['cases'],(PLAN['bootstrap'],PLAN['cases']))
    for role in ('native','continuity'):
        out.append('#### '+ROLES[role])
        out.append(plot(p.tag+'-'+role,p.name+' historical '+role))
        out.append(plot(p.tag+'-'+role+'-snapshots',p.name+' historical '+role+' snapshots'))
        out.append(classical_table(p,role))
        lines=[]
        for k in p.methods:
            rows=p.rows(role,k,True)
            for label in (['below 192','192 and up'] if p.d==4 else ['all']):
                group=[r for r in rows if label=='all' or (r['side']<192)==(label=='below 192')]
                lines.append((LABEL[k]+' '+label,fit(group,'total',p.d,draws)))
        out.append(fits(lines))
    out.append(skipped(p))
    return '\n\n'.join(out)


def calibration(original):
    records=[]
    d=None
    for path in sorted(Path("runs").glob("cal_*/job.id")):
        s=json.loads((path.parent/'verified.json').read_text())
        records.append(s)
        if s['status']!='COMPLETED':
            continue
        f=path.parent/'archive/output/result.json'
        assert s['result_sha']==digest(f) and s['manifest']==digest(path.parent/'archive/ARCHIVE.sha256')
        assert d is None
        d=json.loads(f.read_text())
        assert d['job']==s['job'] and d['commit']==s['commit'] and d['parameters']==original.data['parameters']
        verify4.selection(d)
    assert d
    lines=[]
    ratios=[]
    for n in d['config']['sizes']:
        b,a=sorted([r for r in d['rows'] if r['side']==n],key=lambda r:r['mode'])
        ratio=ms(a,'decode')/ms(b,'decode')
        ratios.append(ratio)
        lines.append([n,number(ms(a,'decode')),number(ms(b,'decode')),f'{ratio:.3f}×',
                      number(ms(a)),number(ms(b)),score(a),score(b)])
    note=(f"In a paired check on job {d['job']}, the tiled vortex decoder was {min(ratios[-3:]):.3f}× to {max(ratios[-3:]):.3f}× faster "
          f"on the largest three common sizes. At $n={lines[-3][0]}$ decode fell from {lines[-3][1]} to {lines[-3][2]} ms. "
          "The old implementation scattered modes into a full complex grid for a two-dimensional inverse transform. "
          "The replacement uses a one-dimensional inverse transform and evaluates the other coordinate by matrix multiplication. "
          "Large fields are returned in strips. The change also reduces workspace. The old flat vortex decode fit is withdrawn.")
    tbl=table(['n','Old decode ms','Tiled decode ms','Speed factor','Old total ms','Tiled total ms',
               'Old median / worst*','Tiled median / worst*'],lines)
    return records,note,tbl,d,f


def training(panels):
    lines=[]
    for p in panels:
        c=p.cfg
        lines.append([p.name,c['seed'],seq(c['train']),seq(t['count'] for t in p.data['training']),
                      f"{min(t['minimum'] for t in p.data['training']):.4g}"])
    return table(['Family','Case seed','Training seeds checked','Rows per seed','Smallest parameter distance'],lines)


def audits(stats,panels):
    ok=[s for s in stats if 'replays' in s]
    admitted=sum(s['accepted'] for s in ok)
    rejected=sum(s['rejected'] for s in ok)
    samples=sum(s['replays'] for s in ok)
    gaps=[r['gap'] for p in panels for r in p.data['rows'] if r.get('gap') is not None and r['accepted']]
    return (f"Across the new jobs, {admitted:,} cells passed the numerical checks and {rejected:,} failed, counting development screens. "
            f"For {samples:,} saved returns the largest double-precision reconstruction discrepancy was {max(s['job_max'] for s in ok):.3g}. "
            f"The largest admitted float32 discrepancy was {max(s['float_max'] for s in ok if s.get('float_max') is not None):.3g}. "
            f"The largest independent score difference was {max(s['local_max'] for s in ok):.3g}. "
            f"Swapping the case or shifting the time changed scores by at least {min(s['swap_min'] for s in ok):.3g} and {min(s['shift_min'] for s in ok):.3g}, respectively. "
            f"The largest stage-sum gap among numerically accepted cells was {pct(max(gaps))}.")


def endpoints(panels):
    data=[]
    stats=[]
    for path in sorted(Path('runs').glob('*z_*/job.id')):
        folder=path.parent
        s=json.loads((folder/'verified.json').read_text())
        stats.append(s)
        assert s['job']==path.read_text().strip() and s['manifest']==digest(folder/'archive/ARCHIVE.sha256')
        if s['status']!='COMPLETED' or 'excluded' in s:
            continue
        f=folder/'archive/output/result.json'
        assert digest(f)==s['result_sha']
        d=json.loads(f.read_text())
        base=next(p for p in panels if p.tag==d['panel'])
        assert d['parameters']==base.data['parameters'] and d['config']['endpoint']
        assert d['commit']==s['commit'] and d['job']==s['job']
        verify4.selection(d)
        data.append(Panel(d,f))
    assert sorted(p.tag for p in data)==['landau','shear']
    return data,stats



def prior_runs():
    a4,stats,old,older=load()
    cal,note,calibration_table,d,f=calibration(next(p for p in old if p.tag=='easy'))
    _,ends=endpoints(a4)
    return a4,old,older+stats+cal+ends,note,calibration_table


def reassess(a4):
    """Reproduce A4 counts, then rescore timing equivalence without pooling latencies."""
    from freshstats import ranges,outcome,A7
    groups=[(p,k,n,*p.pair(k,n)) for p in a4 for k in p.models for n in p.sides if p.pair(k,n)[2]]
    blind=[v for v in groups if not v[0].fallback(v[3]) and not v[0].fallback(v[4])]
    spreads=np.concatenate([ranges(r,'total') for p,k,n,a,b,q,v in groups for r in (a,b)])
    c=Counter(v[-1] for v in groups)
    first=Counter(v[-1] for v in blind)
    threshold=A7['spread_factor']*np.percentile(spreads,90)
    bad=lambda r:max(r['peaks'])>PLAN['target']
    text=(f"The retired A4 headline counted {c['model']} model wins, {c['standard']} standard wins and {c['tie']} tie across {len(groups)} deliveries. "
          f"Those deliveries repeat the same problems. {len(groups)-len(blind)} used evaluation outcomes. Restricting the old count to pairs with neither side replaced leaves "
          f"{first['model']} model wins, {first['standard']} standard wins and {first['tie']} tie in {len(blind)} under the old timing rule. "
          f"The standard exceeded the worst-case target in {sum(bad(t[4]) for t in groups)} pairs, including {sum(t[-1]=='standard' and bad(t[4]) for t in groups)} of its wins. "
          f"The model exceeded it in {sum(bad(t[3]) for t in groups)} pairs.")
    old_band=(f"The original repeated totals had median spread {pct(np.median(spreads))} and 90th percentile {pct(np.percentile(spreads,90))}. "
              f"Using the registered retrospective band of {pct(threshold)}, the old Burgers cube comparison ties at every side. "
              "The table gives the old standard/model ratios. Fresh results use their own paired spreads.")
    cube=[]
    for p,k,n,a,b,q,v in groups:
        if p.tag=='b3':
            assert outcome(q,threshold)=='tie'
            cube.append([n,number(ms(a)),score(a),number(ms(b)),score(b),f'{q:.5g}×',outcome(q,threshold)])
    old_band+='\n\n'+table(['n','Bank ms','Median / worst','CC ms','Median / worst','Ratio','Revised A4'],cube)
    split=[]
    for p,k,n,a,b,q,v in groups:
        if n==p.sides[-1] and (p.tag=='shear' or k=='Span'):
            split.append([p.name+' · '+LABEL[k],n,a['mesh'],b['mesh'],number(ms(a,'interpolate')),number(ms(b,'interpolate')),
                          number(ms(a)),score(a),number(ms(b)),score(b)])
    source=('A4 multiplied dense matrices whose size depended on the source. In shear the difference in interpolation cost exceeded the entire lead. '
            'The bank-only flow used a larger source than its comparator. The new common-grid conversion prevents either side from hiding that work in the final return.')
    source+='\n\n'+table(['A4 family','n','Model source','Standard source','Model output ms','Standard output ms','Model total','Median / worst','Standard total','Median / worst'],split)
    vp=next(p for p in a4 if p.tag=='landau')
    n=vp.sides[-2]
    bank=vp.index['transfer','Model',n]
    direct=vp.index['direct','Model',n]
    warning=(f"**Withdrawal.** The first study's aligned-only coarse-source Vlasov errors are withdrawn as measures of the delivered field. "
             f"Sampling only original nodes can entirely miss interpolation error. A4 added shifted nodes but used an interpolated side-{vp.cfg['ref'][0]} reference. "
             f"At $n={n}$ the Landau bank decoded at side {bank['mesh']} scored {pct(bank['error'])}, versus {pct(direct['error'])} when evaluated directly. "
             f"A4 cannot reliably discriminate at {pct(PLAN['target'])} above side {vp.cfg['ref'][0]}. Its earlier fine-grid Landau verdicts are superseded.")
    return text,old_band,source,warning
