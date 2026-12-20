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
- **Native, coarse and continuity** mean solving directly on the output grid, solving on the coarsest qualifying development grid with interpolation charged, and using the earlier nominal step count. The fastest eligible solver is chosen among coarse paths meeting the held-out target.
- **Exponent $\alpha$ and case interval** describe a power fit against total grid count and the range of estimates when whole cases are resampled. These intervals cannot resolve hardware variation or represent the whole population.
- **Attempt, job, state, commit and GPU seconds** identify one isolated run, its scheduler ID, how it ended, the exact source revision and the time for which the graphics processor was allocated. GB uses decimal bytes. An estimated workspace includes temporary arrays. A projected stop is a planning limit.
- **Admitted, rejected, samples, maxima and minima** count validated cells, excluded cells and distinct archived returns used in verification. Maxima bound score or reconstruction differences. Minima measure the smallest score change after deliberately misassigning the case or output time. An affinity warning concerns CPU thread placement.'''



GLOSSARY+=r'''
- **Transfer and direct** distinguish evaluating the bank on a smaller source with interpolation from evaluating it at the requested output size. Source decode is the time before the lift, or transfer to a new grid. Decode includes both. A tile or slab is a strip of the output array.
- **Own grid and charged input** mean the initial field is already on the solver's working grid or it has to be converted from the requested grid inside the clock. A persistence control returns the initial field at all times.
- **Aligned and shifted** refer to a regular subset of grid nodes and another subset displaced from the first. An anchor is the grid used to select settings. A source witness is a higher-resolution or longer-schedule development check. A bracket requires tested alternatives on both sides of the selected setting.
- **Fallback, ratio, margin and tie** mean switching to a replacement after an evaluation miss, standard time divided by model time, the percentage of standard time saved, and a difference inside the timing band. A negative margin means extra time spent. A case interval resamples the same evaluation cases across sizes.
- **Float64 and float32** denote double and single precision. Highest refers to the matrix multiplication setting. SHA256 is a file fingerprint. A cell ID locates the matching raw evidence within one job.
'''


def plot(slug,alt):
    return f'![{alt}](figures/{slug}.png)'


def ratios(q):
    return [f'{q:.5g}×',f'{100*(1-1/q):+.4g}%'] if q else ['—','—']


def score(r):
    if not r:
        return '—'
    if None in r['peaks']:
        return 'nonfinite'
    return pct(r['error'])+' / '+pct(max(r['peaks']))


def marker(p,r):
    return '‡' if r and p.fallback(r) else ''


def pairs(p,k,mode):
    rows=[]
    for n in p.sides:
        a,b,q,v=p.pair(k,n,mode)
        rows.append([p.side_label(n),str(a['mesh'])+marker(p,a) if a else '—',number(ms(a)),score(a),
                     LABEL[b['method']]+marker(p,b) if b else '—',b['mesh'] if b else '—',
                     number(ms(b)),score(b),*ratios(q),v])
    return table(['Output n','Bank n',LABEL[k]+' ms','Model median / worst*','Standard','Source n',
                  'Standard ms','Standard median / worst*','Ratio','Margin','Faster'],rows)


def summary(panels,mode='transfer'):
    lines=[]
    for p in panels:
        for k in p.models:
            groups={v:[] for v in ['model','standard','tie','no result']}
            for n in p.sides:
                a,b,q,v=p.pair(k,n,mode)
                groups[v if q else 'no result'].append(n)
            lines.append([p.name+' · '+LABEL[k],*[seq(ns) for ns in groups.values()],p.cross[mode,k] or '—'])
    return table(['Family and model','Model faster at n','Standard faster at n','Ties','Outside comparison',
                  'Decode first exceeds solve'],lines)


def primary_tables(panels):
    lines=['## Which side was faster at each size?',
           'Each row compares the bank with the fastest standard solver meeting the sampled median target. '
           'Bank n and source n are the two sides before interpolation. A double dagger marks a replacement after a miss or a source too large for the requested output.']
    for p in panels:
        for k in p.models:
            lines.extend(['### '+p.name+' · '+LABEL[k],pairs(p,k,'transfer')])
    return '\n\n'.join(lines)


def limits(panels):
    """Distinguish the development search from the boundary used on fallback."""
    lines=[]
    for p in panels:
        winners={b['method'] for k in p.models for n in p.sides for a,b,q,v in [p.pair(k,n)] if q}
        for name in set(p.models)|winners:
            choice=p.by_id[p.data['rank'][name][0]]
            tests=[r for r in p.data['rows'] if r['dev'] and r['method']==name]
            same=[r for r in tests if all(r[v]==choice[v] for v in ('width','rule','steps'))]
            sides=[r['mesh'] for r in (same if choice['model'] else tests)]
            steps=[r['steps'] for r in tests if choice['model'] or r['mesh']==choice['mesh']]
            assert min(sides)<choice['mesh']<max(sides)
            assert min(steps)<choice['steps']<max(steps)
            if choice['model'] and name!='Head':
                widths=[r['width'] for r in tests]
                assert min(widths)<choice['width']<max(widths)
        for k in p.models:
            choices=[r for r in p.rows('transfer',k) if r['qualifies'] and p.fallback(r)]
            at_end=[r for r in choices if r['mesh']==max(p.cfg['decode'])]
            if at_end:
                lines.append([p.name,LABEL[k],at_end[0]['mesh'],seq(r['side'] for r in at_end)])
    message=('In the main development searches the chosen settings for the bank and the fastest qualifying standard solver '
             'have tested alternatives on both sides of the source grid and step count. Each adjustable bank width is also interior. '
             'For the model these checks concern the menu of width and schedule combinations. The learned head has a fixed width. '
             'The slower upwind method in the Burgers cube reaches the source cap. Plain conjugate gradients in the flow cube had no qualifying development setting. '
             'Some evaluation replacements use the highest bank grid tested. They are upper witnesses, with no search of every intermediate grid after an evaluation miss.')
    return message+'\n\n'+table(['Family','Model','Upper bank n','Output n using this replacement'],lines)


def native_worst(raw):
    examples=[]
    for tag in ('easy','hard'):
        p=raw[tag]
        r=max((r for r in p.rows('native','CNAB2',True) if r['qualifies']),key=lambda r:max(r['peaks']))
        examples.append(f"{p.name} at $n={r['side']}$ took {number(ms(r))} ms with median / worst {score(r)}*")
    return 'The median-only rule matters even for native spectral solves. '+'. '.join(examples)+'.'


def headline(panels,mode='transfer'):
    matches=[p.pair(k,n,mode) for p in panels for k in p.models for n in p.sides]
    c=Counter(v for a,b,q,v in matches if q)
    used=sum(c.values())
    return (f"Of {used} eligible comparisons, the model was faster in **{c['model']}** "
            f"and the standard solver in **{c['standard']}**. "
            f"**{c['tie']}** fell within the timing tie band. "
            f"{len(matches)-used} of the {len(matches)} requested comparisons lacked a qualifying pair.")


def maxima(panels):
    lines=[]
    for p in panels:
        for k in p.models:
            n=p.sides[-1]
            a,b,q,v=p.pair(k,n)
            lines.append([p.name+' · '+LABEL[k],p.side_label(n),number(ms(a)),score(a),
                          LABEL[b['method']] if b else '—',number(ms(b)),score(b),*ratios(q),v])
    return table(['Family','n','Model ms','Median / worst*','Standard','Standard ms','Median / worst*',
                  'Ratio','Margin','Faster'],lines)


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


def sensitivity(panels):
    lines=[]
    for p in panels:
        if p.d==4:
            continue
        for k in p.models:
            groups={}
            for n in p.sides:
                before=p.pair(k,n)[3]
                after=p.pair(k,n,'restriction')[3]
                if before!=after:
                    groups.setdefault((before,after),[]).append(n)
            for (before,after),ns in groups.items():
                lines.append([p.name,LABEL[k],seq(ns),before,after])
    return table(['Family','Model','n','Own-grid inputs','Charged conversion'],lines) if lines else (
        'Charging both methods for input conversion did not change any verdict.')


def delivery_cost(panels):
    lines=[]
    for p in panels:
        n=p.sides[-1]
        for k in p.models:
            for mode in ('transfer','direct','float32'):
                if mode not in p.modes:
                    continue
                a,b,q,v=p.pair(k,n,mode)
                lines.append([p.name+' · '+LABEL[k],p.side_label(n),
                              'Coarse + lift' if mode=='transfer' else 'Direct '+('float32' if mode=='float32' else 'float64'),
                              a['mesh'],number(ms(a,'decode')),number(ms(a)),score(a),ratios(q)[0],v])
    return table(['Family','n','Output method','Bank n','Decode ms','Total ms','Median / worst*','Ratio','Faster'],lines)


def split_notes(panels):
    failed=[f"{p.name} · {LABEL[r['method']]} · {MODES[r['mode']]} · $n={r['side']}$ ({pct(r['gap'])})"
            for p in panels for r in p.test if r['model'] and r['accepted'] and not valid_split(r)]
    note=(f"Stage sums must be within {pct(PLAN['additivity'])} of the independent total. "
          "When this fails, only the total counts. The component bars and the corresponding stage fit observations are omitted.")
    return note+(' Excluded splits include '+', '.join(failed)+'.' if failed else ' All splits passed.')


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


def changed_nodes(panels):
    """Use the actual two-lattice dev measurements, including rejected cells."""
    lines=[]
    for p in panels:
        for name in p.models+p.methods:
            rows=[(r,grid_errors(r)) for r in p.data['rows'] if r['dev'] and r['method']==name and
                  r['mesh']<r['side'] and r['error'] is not None]
            changed=[(r,e) for r,e in rows if len(e)==2 and e[0]<=PLAN['target'] and e[1]>PLAN['target']]
            if not changed:
                continue
            r,e=min(changed,key=lambda pair:pair[1][0])
            lines.append([p.name,LABEL[name],r['id'],r['mesh'],r['side'],r['steps'],pct(e[0]),pct(e[1]),status(r)])
    return table(['Family','Method','Cell','Source n','Output n','Steps','Aligned*','Shifted*','Gate'],lines)


def menus(p):
    lines=[]
    for name,rank in p.data['rank'].items():
        xs=[r for r in p.data['rows'] if r['dev'] and r['method']==name]
        if not rank:
            r=min((r for r in xs if r['accepted']),key=lambda r:r['error'],default=None)
            if r:
                lines.append([LABEL[name],r['id'],r['width'] or '—',r['rule'] or '—',r['steps'],r['mesh'],
                              score(r),number(ms(r)),'best miss, excluded'])
            else:
                lines.append([LABEL[name],'—','—','—','—','—','—','—','no qualifying choice'])
            continue
        r=p.by_id[rank[0]]
        same=[x for x in xs if (x['width'],x['rule'],x['steps'])==(r['width'],r['rule'],r['steps'])] if r['model'] else xs
        below=[x for x in same if x['mesh']<r['mesh']]
        above=[x for x in same if x['mesh']>r['mesh']]
        left=max((x['mesh'] for x in below),default=None)
        right=min((x['mesh'] for x in above),default=None)
        flags=[]
        if not left or not right:
            flags.append('source edge')
        if r['model']:
            mm=p.cfg['models'][name]
            widths=[z[0] for z in mm]
            if min(widths)==max(widths):
                flags.append('fixed width')
            elif r['width'] in (min(widths),max(widths)):
                flags.append('width edge')
            step=[z[-1] for z in mm]
        else:
            step=schedules(p.cfg,name)[0]
        if r['steps'] in (min(step),max(step)):
            flags.append('schedule edge')
        lines.append([LABEL[name],r['id'],r['width'] or '—',r['rule'] or '—',r['steps'],
                      f"{left or '—'} / {r['mesh']} / {right or '—'}",score(r),number(ms(r)),
                      ', '.join(flags) or 'interior'])
    controls=[r for r in p.data['rows'] if r['mode']=='control']
    note=''
    if controls:
        note=f"\n\nThe no-advance control scored {score(controls[0])}* (median / worst). It cannot pass the time-shift test."
    return table(['Solver','First choice','Width','Rule','Nominal steps','Lower / source / higher n',
                  'Dev median / worst*','Dev ms','Menu position'],lines)+note


def alternates(p):
    rows=[]
    for n in p.sides:
        for name,rank in p.data['rank'].items():
            ts=[r for r in p.data['rows'] if not r['dev'] and r['mode']=='transfer' and r['side']==n and r['method']==name]
            if not ts or (len(ts)==1 and not p.fallback(ts[0]) and ts[0]['qualifies']):
                continue
            for r in ts:
                pick=p.index['transfer',name,n] is r
                rows.append([p.side_label(n),LABEL[name],r['source'],r['mesh'],r['steps'],
                             number(ms(r)),score(r),status(r),'used' if pick else 'skipped'])
    return table(['n','Solver','Dev cell','Source','Steps','ms','Median / worst*','Gate','Decision'],rows) if rows else (
        'All available first choices passed on evaluation.')


def stages(p,mode):
    rows=[]
    for k in p.models:
        for n in p.sides:
            r=p.index.get((mode,k,n))
            if not r:
                continue
            e=grid_errors(r)
            rows.append([LABEL[k],p.side_label(n),r['width'],r['steps'],r['mesh'],
                         *[number(ms(r,key)) for key in ('encode','solve','synthesis','interpolate','decode','total')],
                         pct(r['gap']),counts(r),*[pct(v) for v in e],*(['—']*(2-len(e))),*errors(r),status(r)])
    return table(['Model','n','Width','Steps','Bank n','Encode','Solve','Source decode','Lift','Decode','Total',
                  'Gap','Iterations/step','Aligned*','Shifted*','Median*','Worst*','Over','Outliers','Gate'],rows)


def standard(p,mode):
    rows=[]
    for n in p.sides:
        for name in p.methods:
            r=p.index.get((mode,name,n))
            if not r:
                continue
            e=grid_errors(r)
            rows.append([p.side_label(n),LABEL[name],r['mesh'],r['steps'],counts(r),
                         *[number(ms(r,key)) for key in ('solver','interpolate','total')],
                         *[pct(v) for v in e],*(['—']*(2-len(e))),*errors(r),status(r)])
    return table(['n','Standard','Source n','Steps','Iterations/step','Solve','Lift','Total','Aligned*','Shifted*',
                  'Median*','Worst*','Over','Outliers','Gate'],rows) if rows else 'No eligible source.'


def fits(items):
    lines=[]
    for label,result in items:
        if not result:
            lines.append([label,'—','—','too few sizes'])
        else:
            lo,hi=result['interval']
            lines.append([label,seq(result['sides']),f"{result['alpha']:.4f}",f'{lo:.4f} to {hi:.4f}'])
    return table(['Series','Fitted n',r'$\alpha$','Case interval'],lines)


def detail(p):
    c=p.cfg
    name='CC' if p.tag.startswith('b') else 'spectral Strang' if p.d==4 else 'spectral strip' if p.tag=='shear' else 'spectral CN/AB2'
    nodes=[k for a,h,k in grids(c,p.sides[-1])]
    wall=int(p.tag.startswith('b'))
    fraction=sum(k**p.d for k in nodes)/(p.sides[-1]+wall)**p.d
    out=[f'## {p.name}',
         f"The {name} reference uses side {c['ref'][0]} and {c['ref'][1]} nominal steps. "
         f"The anchor is {c['anchor']}. At the largest output the two sampled lattices have sides {seq(nodes)} "
         f"and together cover {pct(fraction)} of the nodes. The aligned sample alone covers {pct((nodes[0]/(p.sides[-1]+wall))**p.d)}. "
         f"All {c['outputs']} positive output times through $T={c['T']}$ count. "
         f"Source, input and output settings are in [the job record]({p.evidence})."]
    if p.tag=='hard':
        meta=next(v['meta'] for v in p.data['setups'] if v['kind']=='Span' and v['entry'][0]==p.rows('direct','Span')[0]['width'])
        out.append(f"The span uses the bank on side {meta['bank_side']}. The head uses the larger bank. "
                   f"The span's first direct setting used {meta['M']:,} tests, compressed to {meta['rows']} rows. "
                   f"The least-covered column retained {pct(meta['seen'])} of its full energy. "
                   "The test threshold is relative to the available test space. The models also differ in how they initialize and advance coefficients.")
    if p.d<4:
        work=seq(f"{LABEL[k]} on side {next(r['work'] for r in p.test if r['method']==k)}" for k in p.models)
        out.append("The initial field is ready on each model's working grid ("+work+"). "
                   "Each standard solver receives its own source grid. In the charged comparison both begin at the requested output size.")
    if p.d==4:
        out.append('Both methods start from parameters. The stage costs switch to slab delivery at the registered boundary. Error is relative to the perturbation about equilibrium.')
    out.extend(['### Development choices',menus(p),'### Evaluation and replacements',alternates(p)])
    for mode in p.modes:
        out.append('### '+MODES[mode])
        for k in p.models:
            if mode!='transfer':
                out.append(pairs(p,k,mode))
            out.append(plot(key(p,mode,k),p.name+' · '+LABEL[k]+' · '+MODES[mode]))
        if mode=='transfer':
            out.append(plot(p.tag+'-transfer-snapshots',p.name+' time and error at fixed resolutions'))
        out.append(stages(p,mode))
        if mode in ('transfer','restriction'):
            out.append(standard(p,mode))
        out.append(fits([(LABEL[k]+' '+what+(' · '+span if p.d==4 else ''),v)
                         for (md,k,what,span),v in p.fit.items() if md==mode]))
    return '\n\n'.join(out)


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
    gaps=[r['gap'] for p in panels for r in p.test if r['model'] and r['accepted']]
    return (f"Across the new jobs, {admitted:,} cells passed the numerical checks and {rejected:,} failed, counting development screens. "
            f"For {samples:,} saved returns the largest double-precision reconstruction discrepancy was {max(s['job_max'] for s in ok):.3g}. "
            f"The largest float32 discrepancy was {max(s['float_max'] for s in ok if s.get('float_max') is not None):.3g}. "
            f"The largest independent score difference was {max(s['local_max'] for s in ok):.3g}. "
            f"Swapping the case or shifting the time changed scores by at least {min(s['swap_min'] for s in ok):.3g} and {min(s['shift_min'] for s in ok):.3g}, respectively. "
            f"The largest stage-sum gap in the comparison was {pct(max(gaps))}.")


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


def endpoint_text(extra):
    output=['## Checks at the two smallest unpaired grids',
            'The larger development grid left no eligible pair here. These separate jobs repeated selection at the requested output and scored every returned node. '
            'Each source had to fit that output, so an identity transfer can sit at the upper grid limit. These checks do not enter the main count or fits.']
    for p in extra:
        output.extend([f"### {p.name} · job {p.data['job']}",menus(p),alternates(p)])
        for mode in p.modes:
            output.extend(['#### '+MODES[mode],pairs(p,'Model',mode),stages(p,mode)])
            if mode in ('transfer','restriction'):
                output.append(standard(p,mode))
    return '\n\n'.join(output)


def endpoint_findings(extra):
    result=[]
    for p in extra:
        n=p.sides[0]
        a,b,q,v=p.pair('Model',n)
        result.append(f"**{p.name}, $n={n}$.** The bank took {number(ms(a))} ms at {score(a)}*.")
        if q:
            winner={'standard':'The standard solver was faster','model':'The bank was faster','tie':'The methods tied'}[v]
            result.append(f"{LABEL[b['method']]} took {number(ms(b))} ms at {score(b)}*. "
                          f"{winner} with a ratio of {ratios(q)[0]} and a model margin of {ratios(q)[1]}.")
        else:
            best=min((r for r in p.data['rows'] if r['dev'] and r['method'] in p.methods and r['accepted']),
                     key=lambda r:r['error'])
            result.append(f"No standard solver qualified. The lowest development median was {pct(best['error'])}*.")
    return ' '.join(result)


def build(panels,stats,old,prior,charts):
    raw={p.tag:p for p in old}
    cal,note,tbl,d,f=calibration(raw['easy'])
    extra_panels,endpoint_stats=endpoints(panels)
    jobs=stats+cal+endpoint_stats
    all_jobs=prior+jobs
    total=sum(s['seconds'] for s in all_jobs)
    extra=sum(s['seconds'] for s in jobs)
    assert total<=PLAN['budget']
    count=(f"The revision used {len(jobs)} H200 jobs and {extra/3600:.4f} GPU-hours. "
           f"Including the first study and all excluded attempts, {len(all_jobs)} jobs used {total/3600:.4f} of {PLAN['budget']/3600:g} GPU-hours. "
           f"There are {charts} figures.")
    used=sum(bool(q) and (p.fallback(a) or p.fallback(b)) for p in panels for n in p.sides
             for k in p.models for a,b,q,v in [p.pair(k,n)])
    caveat=(f"**Provisional sampled errors.** The {pct(PLAN['target'])} target applies to the median only. "
            "Tables show median / worst. A star denotes finite-reference error. A dagger means the output has no finer reference. "
            f"The {PLAN['cases']} evaluation cases were already used in the first study. "
            f"In {used} eligible comparisons a selected method used a replacement (‡). "
            "Fallback choices use evaluation outcomes, so these are optimistic comparisons.")
    summary_text=('The primary experiment gives both methods a sampled initial field on their own working grid. '
                  'Both can generate a coarse trajectory and pay to interpolate it to the requested size. '
                  'Vlasov–Poisson solvers both start from parameters. Each comparison uses one H200 allocation. '
                  'Each grid size contributes one comparison per model, including the two models for the same three-dimensional flow.')
    rules=(f"Ratio equals standard time divided by model time. Above {1+A4['tie']:g} favors the model. "
           f"Within a factor of {1+A4['tie']:g} is a timing tie. Margin is the percentage of standard time saved by the model. "
           "The times include interpolation. Different errors can both pass. A missing source or a target miss prevents a speed claim.")
    lines=[f"# Which method delivers a full grid sooner at the {pct(PLAN['target'])} sampled error target?",
           headline(panels),summary_text,caveat,rules,plot('overview','Symmetric comparison by size and timing ratio'),
           summary(panels),'**Separate smallest-grid checks.** The unpaired outputs above were screened again at their own size. '
           'These jobs scored every node and are outside the primary count.',endpoint_findings(extra_panels),
           '## Largest returned grids',maxima(panels),count,
           'These are the largest grids returned on the registered ladders. The next output is a memory projection where shown. '
           'The native limits come from the original aligned scores and include the tiled extensions. A dash means no qualifying run '
           'or no larger size on the ladder. Detailed memory estimates and omitted runs appear with the original data.',boundaries(panels,raw)]
    original=[pair for p in old if not p.tag.endswith('x') for k in p.models for pair in p.pairs[k]]
    initial=sum(t['verdict']=='faster' for t in original)
    eligible=sum(t['verdict'] in ('faster','slower','tie') for t in original)
    r=raw['b3'].rows('coarse','CC')[0]
    a3=raw['b3x']
    losses=a3.wins('Model','slower')
    losses_factor=[ms(t['model'])/ms(t['standard']) for t in a3.pairs['Model'] if t['n'] in losses]
    cube=next(p for p in panels if p.tag=='b3')
    latest=cube.pair('Model',cube.sides[-1])
    charged=cube.pair('Model',cube.sides[-1],'restriction')
    change=(f"The original {initial} of {eligible} count is retired. It charged the model for evaluating every point, "
            "gave the comparator a coarse output option and treated small differences as wins. "
            "The revised comparison also changes working inputs, grids, schedules and sampled nodes. "
            "Its change in win count cannot be assigned to a single modification.")
    burg=(f"Burgers in three dimensions was a **loss for full bank evaluation**. "
          f"Originally CC on side {r['mesh']} scored {pct(r['error'])}* on evaluation, so the no-fallback rule left the comparison unclassified. "
          f"Native CC beat the direct model wherever both qualified. On fresh cases at $n$ = {seq(losses)} "
          f"the direct model took {min(losses_factor):.2f}× to {max(losses_factor):,.2f}× as long as coarse CC. "
          f"With coarse output on both sides at $n={cube.sides[-1]}$, the bank margin is {ratios(latest[2])[1]} "
          f"(ratio {ratios(latest[2])[0]}). Charging both sides for input conversion changes that margin to "
          f"{ratios(charged[2])[1]} (ratio {ratios(charged[2])[0]}). The narrow advantage depends on input staging.")
    lines+=['## What changed from the first report',change,burg,note,tbl,primary_tables(panels),
            '### Charging both methods for input conversion',sensitivity(panels),
            '### When the bank is evaluated at every output point',headline(panels,'direct'),
            plot('direct-overview','Full direct bank evaluation against the coarse comparator'),
            summary(panels,'direct'),'### Cost of each output method on the largest grid',delivery_cost(panels),
            'The direct results use the same bank and schedule choices as the transfer comparison where they are available. '
            'Float32 changes only the Burgers decoder. Both precision conversions are inside the measurement. '
            'At the largest Burgers sizes changing precision alone saves little or no time. '
            'The earlier near-linear decode observation was specific to direct evaluation of the Burgers coordinate network.',
            '## Accuracy and scope',native_worst(raw),
            r'For each case score every returned positive time on each sampled lattice. Take the maximum over both time and lattice, '
            r'$e=\max_{j,\ell}\|y_{j,\ell}-r_{j,\ell}\|_2/D_{j,\ell}$. For fluids $D_{j,\ell}=\|r_{0,\ell}\|_2$. '
            r'For Vlasov–Poisson use $D_{j,\ell}=\|r_{j,\ell}-F_{\ell}\|_2$ with analytic equilibrium $F$. '
            'The two lattice columns give separate medians. The target column takes each case maximum before the median.',
            'Above the reference resolution the aligned nodes repeat. They check consistency with the anchor. '
            'The second lattice has half as many points per axis and starts near one third of its stride, at an output index coprime to the side. '
            'This tests interpolated values, including between the source nodes. At a fully scored output there is no second lattice. '
            'The reference at displaced nodes is itself interpolated using wall-aware cubic or periodic Fourier interpolation. '
            '**Neither check establishes that the large grids resolve additional physics.**',
            '## Choosing settings and measuring time',
            f"The [design and amendments](DESIGN.md) and [expanded menus](symmetric.json) define {PLAN['dev']} development cases. "
            "For each bank setting screen a high source first, then search ascending sources through the first pass. "
            "Compare those coarsest choices by complete query time. For each classical method screen at a cheap step count and a more resolved one, "
            "then a midpoint on failure. Search passing sources from fewer to more steps and try a larger source. "
            "The primary classical choice is the smallest passing side and then the fewest passing advances there.",
            limits(panels),
            'After a miss or an oversized source, try remaining development passes in increasing development time. Keep the first passing evaluation choice. '
            'Use the fastest eligible standard method per output. These are finite searches. A bracket refers to sampled menu entries, with no guarantee of a global minimum. '
            'Short planar schedules pay for linear time interpolation to the requested frames. Both sides pay for the same final spatial transfer. '
            'The shared spatial transfer uses four-point cubic interpolation at walls and Fourier interpolation with the Nyquist mode split on periodic domains. '
            'The charged-input comparison starts from the same output-grid field and includes subsampling or cubic conversion to the working grid, holding choices fixed.',
            f"Run in float64 at highest matmul precision except for the labelled decoder. Warm up and burn for {PLAN['burn']} seconds before each timed block. "
            f"Synchronize the results and report medians across {PLAN['reps']} repetitions per evaluation case, then across cases. "
            "The model stages and the whole query are separate calls. Standard times include synchronized solve and transfer. "
            "Compilation, reusable geometric tables, validation and host copies are outside the clock. "
            "Iterations are per advance. Step counts in the new tables are nominal. The historical native and continuity tables give actual counts.",
            r'Fit $\log t=a+\alpha\log N$ against $N=n^d$ over at least three numerically admitted sizes. '
            f"The {META['interval'][1]-META['interval'][0]:g}% intervals use {PLAN['bootstrap']:,} paired resamples of only {PLAN['cases']} cases. "
            'They condition on the chosen settings. A change of source or schedule also changes the slope. '
            'Kinetic fits split where slab delivery begins. The crossover is the first measured size at which decode exceeds solve. '
            'An earlier crossing is possible. Times in the tables are milliseconds throughout.',
            '## Training and evaluation draws',training(panels),
            'No listed training seed equals its evaluation seed. The regenerated parameter rows had no matches. '
            'Distance is the smallest maximum absolute coordinate difference over comparisons against the draw, including development. '
            'Burgers uses the canonical and extra planar draws and the cube training manifest. Flow seeds are from the frozen studies. '
            'The hard case includes the sibling training seeds from the prior audit. The kinetic seeds are the training draws in the physics module.',
            '## Execution and checks',audits(jobs,panels),split_notes(panels+extra_panels),
            'Every admitted timing has its own measured error. Saved state replay reconstructs model values independently. '
            'The local verifier checks samples, both lattice scores, every timing repetition, selection order, manifests, Git content, GPU preflight and Slurm receipts. '
            f"Replay limits were {PLAN['audit']:g} in double precision and {A4['fp32_audit']:g} for the single-precision diagnostic. "
            f"Both negative controls had to change scores by more than {PLAN['negative']:g}. "
            "Nonfinite values, solver failures and any case above unit relative error veto the setting. "
            'Persistence is a deliberate negative control and cannot pass a shifted-time check.',
            attempts(jobs),verification(jobs),exclusions(panels+extra_panels),
            'The [point table](points.csv) includes development screens, attempt IDs, settings, solver iterations, both lattice errors and the chosen comparisons. '
            'CSV errors are fractions. The [raw archive hashes](LARGE_FILES.sha256) and [verification instructions](README.md) accompany the table.']
    lines+=['## What the offset sample caught',
            'For each affected method this table shows the development setting with the smallest aligned median among those that exceeded the target on the shifted sample. '
            'The physical distribution, including equilibrium, is interpolated in the kinetic experiments. The error denominator is the smaller perturbation norm. '
            'This can make interpolation error large even when source-node error is small.',
            changed_nodes(panels),endpoint_text(extra_panels)]
    lines.extend(detail(p) for p in panels)
    lines+=['## Original native and fixed-step evidence',
            'These are the original single-lattice measurements. They retain each original reference, implementation and schedule. '
            'All errors remain provisional, including every native worst case. The median-only target can allow a worst case above target. '
            'The revised verdicts use the new paired jobs. The native and fixed-step plots show the historical standard curves separately. '
            'Projected memory is an estimated reservation. A cap reflects the allocated search or timing budget.',
            failed(all_jobs),attempts(prior),verification(prior),exclusions(old)]
    lines.extend(historical(p) for p in old)
    lines.append(GLOSSARY)
    entry=['## '+A4['date'],'### Symmetric maximum resolution · '+META['branch'],headline(panels),count,summary_text,
           caveat,summary(panels),maxima(panels),sensitivity(panels),change,burg,note,limits(panels),training(panels),
           'Independent smallest-output checks',endpoint_findings(extra_panels),
           audits(jobs,panels),split_notes(panels+extra_panels),exclusions(panels+extra_panels),failed(all_jobs),attempts(jobs),
           'Results are under `experiments/max-resolution/`. The Tufts namespace is `max-resolution`. '
           'Remaining limits include the small case count, evaluation fallback, finite menu and absence of fine-grid truth. '
           'Only consistency with the reference can be claimed beyond its original side.']
    control=type('Control',(),dict(data=d,cfg=d['config'],tag='cal',d=2,evidence=str(f),
        frame_size=lambda self,n:2*n*n))()
    return {'REPORT.md':'\n\n'.join(lines).strip()+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(entry).strip()+'\n',
            'points.csv':point_csv(panels+extra_panels,old+[control])}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    panels,stats,old,prior=load()
    with tempfile.TemporaryDirectory(dir='.tmp') as work:
        dest=Path(work)
        render(panels,old,dest/'figures')
        pngs={p.relative_to(dest) for p in (dest/'figures').glob('*.png')}
        artifacts=build(panels,stats,old,prior,len(pngs))
        assert pngs=={Path(s) for s in re.findall(r'!\[.*?\]\(([^)]+)\)',artifacts['REPORT.md'])}
        for name,contents in artifacts.items():
            (dest/name).write_text(contents)
        files=sorted(p.relative_to(dest) for p in dest.rglob('*') if p.is_file())
        if not args.check:
            # Retire only generated files linked from the preceding version.
            previous=Path('REPORT.md')
            if previous.exists():
                links=set(re.findall(r'!\[.*?\]\((figures/[^/)]+\.png)\)',previous.read_text()))
                for stale in set(Path('figures').glob('*.png'))-pngs:
                    if str(stale) in links:
                        stale.unlink()
        for p in files:
            if args.check:
                assert p.read_bytes()==(dest/p).read_bytes(),p
            else:
                p.parent.mkdir(exist_ok=True)
                (dest/p).replace(p)
        assert set(Path('figures').glob('*.png'))==pngs
        print('Byte-identical' if args.check else 'Generated',len(files),'files')
    print(headline(panels))


if __name__=='__main__':
    main()
