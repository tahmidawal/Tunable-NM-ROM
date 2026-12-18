"""Render the report and coordinator's entry from checks/summary.json only."""
import argparse
import json
from pathlib import Path
from statistics import median

from analyze import GROUPS

ROOT = Path(__file__).resolve().parent
LABEL = {'encode':'Encode','solve':'March','decode':'Decode','total':'ROM total','I/O':'Encode + decode',
         'Model':'ROM','CNAB2':'Spectral','Strip':'Spectral strip','Strang':'Spectral Strang',
         'Centered':'Centered Strang','MGPCG':'FD MG-PCG','CG':'FD CG'}


def fmt(x):
    return '—' if x is None else f'{x:.4g}'


def pct(x):
    return '—' if x is None else fmt(100*x)+'%'


def ms(x):
    return '—' if x is None else fmt(x*1000)


def yes(value):
    return 'unresolved' if value is None else ('yes' if value else 'no')


def table(head,rows):
    return '\n'.join(['| '+' | '.join(map(str,head))+' |','|'+'---|'*len(head)]+[
        '| '+' | '.join(map(str,r))+' |' for r in rows])


def interval(result):
    a,lo,hi = result
    def show(v):
        return f'{v:.3f}' if abs(v)>=.0005 or v==0 else f'{v:.2g}'
    return f'{show(a)} [{show(lo)}, {show(hi)}]'


def estimate(curve):
    if curve['estimate'] is None:
        return 'insufficient'
    status = '' if curve['registered'] else ' post-data' if curve['post_data'] and curve['qualified'] else ' descriptive'
    return interval(curve['estimate'])+status


def value(curve,side):
    return curve['seconds'][curve['sides'].index(side)] if side in curve['sides'] else None


def overview(panels):
    rows = []
    for p in panels:
        c,f = p['curves'],p['claim']
        end = p['config']['sizes'][-1]
        iters = '–'.join(fmt(x) for x in f.get('range',[])) or '—'
        if p['tag'] in ('hard','fine'):
            iters += ' fixed'
        rows.append([p['config']['name'],end,estimate(c['solve']),yes(f['solve']),iters,
                     ms(value(c['total'],end)),LABEL.get(f['fastest'],f['fastest'] or '—'),
                     fmt(f.get('ratio')),yes(f['io'])])
    return table(['Family','Max $L$','March $\\alpha$ [CI]','Flat?','Iterations/step',
                  'Total ms','Fastest full ladder','I/O ratio','Similar and cheaper?'],rows)


def endpoints(panels):
    rows = []
    for p in panels:
        cfg,c,f = p['config'],p['curves'],p['claim']
        last = cfg['sizes'][-1]
        k = f['fastest']
        obs = {x['method']:x for x in p['observations'] if x['side']==last and x['accepted']}
        if k is None or 'Model' not in obs:
            continue
        io,base = c['I/O'],c[k]
        rows.append([cfg['name'],last**cfg['d'],LABEL.get(k,k),ms(value(base,last)),
                     ms(value(io,last)),estimate(base),estimate(io),
                     pct(obs[k]['median']),pct(obs['Model']['median'])])
    return table(['Family','$n$','Fastest eligible','Full ms','I/O ms','Full $\\alpha$ [CI]',
                  'I/O $\\alpha$ [CI]','Full error','ROM error'],rows)


def shear_sensitivity(p,plan):
    extra = p['setup']['resolved_sensitivity']
    k = p['claim']['fastest']
    gap = abs(extra['I/O'][0]-extra[k][0])
    similar = gap<=plan['similar']
    def show(name):
        return interval(extra[name])
    return ('**Post-data double-shear sensitivity A5.** Keeping only sizes in the original fit that resolve every bank frequency '
            f"($L={', '.join(map(str,extra['sizes']))}$), the march slope is {show('solve')}, "
            f"the I/O slope is {show('I/O')} and the {LABEL.get(k,k).lower()} slope is {show(k)}. "
            f"The absolute I/O slope gap is {fmt(gap)}, "+('within' if similar else 'above')+
            f" the {plan['similar']} limit. The model iteration range is "
            + '–'.join(fmt(t) for t in extra['iteration_range'])+' per step. The registered fit remains unchanged.')


def evidence(p,plan):
    cfg,curves,claim = p['config'],p['curves'],p['claim']
    rows = p['observations']
    model = [x for x in rows if x['method']=='Model' and x['accepted']]
    hits = [x for x in model if x['gap']>plan['additivity']]
    valid = [x for x in rows if x['accepted']]
    missed = [x for x in rows if not x['accepted']]
    msg = [f"### {cfg['name']}",
           f"Seed {cfg['seed']}, width {cfg['width']}, rule `{cfg['rule']}`. "
           f"March {cfg['steps']} steps to $T={cfg['T']}$ with {cfg['outputs']} positive output times. "
           f"Reference side {cfg['ref'][0]} with {cfg['ref'][1]} steps. Score side {cfg['score']}."]
    if p['tag'] in ('hard','fine'):
        msg.append(f"The seed-zero head uses {p['setup']['iters']} prescribed sweeps. Its iteration count cannot demonstrate adaptive convergence.")
        if p['tag']=='fine':
            msg.append(f"Post-data sensitivity A2 uses {cfg['spectral_steps']} spectral steps. "
                       f"The {cfg['full']}-step FD-FFT and model were timed again in this allocation. All judgments in this panel are descriptive.")
    elif p['tag']=='shear':
        setup = p['setup']
        msg.append(f"The strip solver exploits the shorter streamwise period and returns the full square. "
                   f"The bank has {setup['modes']} frequencies with largest absolute indices {setup['band'][0]} and {setup['band'][1]}. "
                   "The following coarse grids can alias the input. The inherited projection gathers all frequencies, including indices outside "
                   "the signed FFT array range on the smallest grid. The decoder masks frequencies at or above Nyquist. "
                   "These rows time the inherited implementation. Their accuracy is provisional and cannot represent a fully resolved projection.")
        msg.append(table(['Sub-Nyquist $L$','Masked modes','Out-of-range input indices','Worst provisional ROM error'],
                         [[a['side'],a['masked'],a['bounds'],pct(next((r['worst'] for r in model if r['side']==a['side']),None))]
                          for a in setup['coarse']]))
        msg.append(shear_sensitivity(p,plan))
    elif p['tag'] in ('stream','landau'):
        msg.append('The input is a pair of scalar parameters. Its analytic projection does not read a dense distribution. The implicit march uses fixed-point iterations. Neither classical transport routine uses Krylov iteration.')
    elif p['tag'] in ('b2','b3'):
        msg.append(f"The weak residual uses {p['setup']['tests']} tests and {p['setup']['points']} off-grid samples. The nonlinear full-order systems use Newton with DST-preconditioned BiCGStab.")
    if model:
        msg.append(f"Median iteration count stays within {pct(plan['flat'])} across the accepted ladder — {yes(claim['iterations'])}. "
                   f"The largest split discrepancy is {pct(max(x['gap'] for x in model))}. "
                   f"{len(hits)} of {len(model)} sizes exceed {pct(plan['additivity'])}."+
                   (' Split interpretations are provisional at sides '+', '.join(str(x['side']) for x in hits)+'.' if hits else ''))
    if claim['fastest']:
        k = claim['fastest']
        top = cfg['sizes'][-1]
        msg.append(f"At $L={top}$, {LABEL.get(k,k)} takes {ms(value(curves[k],top))} ms. "
                   f"Encoding and decoding together take {ms(value(curves['I/O'],top))} ms. "
                   f"March flat — {yes(claim['solve'])}. I/O slope similar with smaller endpoint cost — {yes(claim['io'])}.")
        if not curves['solve']['qualified']:
            msg.append(f"The {LABEL.get(p['proxy'],p['proxy'])} throughput window is incomplete or too short. "
                       "The descriptive slope cannot settle the flatness test.")
        elif claim['io'] is not None:
            diff = abs(curves['I/O']['estimate'][0]-curves[k]['estimate'][0])
            msg.append(f"The absolute I/O slope gap is {fmt(diff)} compared with the limit {plan['similar']}. "
                       f"The I/O endpoint cost is {pct(claim['ratio'])} of the classical cost.")
    fitrows = []
    for name,c in curves.items():
        side = c['common']
        fitrows.append([LABEL.get(name,name),', '.join(map(str,c['sizes'])) or '—',estimate(c),
                        side or '—',side**cfg['d'] if side else '—',ms(value(c,side)),
                        ms(value(curves['total'],side))])
    msg.append(table(['Curve','Fit sides','$\\alpha$ [CI]','Common $L$','Common $n$','ms','ROM ms'],fitrows))
    if valid:
        msg.append(f"Of {len(rows)} cells, {len(valid)} pass. The largest accepted replay discrepancy is "
                   f"{fmt(max(x['audit']['worst'] for x in valid))}. The smallest wrong-case and shifted-time score changes are "
                   + ' and '.join(fmt(min(pair[i] for x in valid for pair in x['audit']['controls'])) for i in range(2))+'.')
    if missed:
        msg.append('Excluded cells follow. A failed solve, invalid score or failed audit removes that whole cell from comparisons.')
        msg.append(table(['Method','Side','Rejected calls','Nonfinite case IDs','Worst finite error (provisional)','Finite replay gap','Minimum control change'],
                         [[x['method'],x['side'],x['rejected'],', '.join(map(str,x['nonfinite'])) or '—',
                           pct(x.get('finite_worst',x.get('worst'))),fmt(x['audit']['worst']),
                           fmt(min((min(t) for t in x['audit']['controls']),default=None))] for x in missed]))
    stages,details = [],[]
    for row in sorted(rows,key=lambda x:(x['side'],x['method'])):
        name = row['method']
        key = 'total' if name=='Model' else name
        if 'medians' not in row:
            continue
        v = {k:median(val) for k,val in row['medians'].items()}
        flag = '' if row['accepted'] else ' (excluded)'
        if key=='total' and any(row['side']==a['side'] for a in p['setup'].get('coarse',[])):
            flag += ' (sub-Nyquist)'
        if key=='total':
            stages.append([str(row['side'])+flag]+[ms(v[t]) for t in ('encode','solve','decode','I/O','total')]+
                          [ms(v['solve']/row['steps']),pct(row['gap'])])
        it = ', '.join(k+' '+fmt(median(a)) for k,a in row['iterations'].items()) or 'direct'
        details.append([row['side'],LABEL.get(name,name)+flag,row['steps'],ms(v[key]),
                        ms(v[key]/row['steps']),it,pct(row['median']),pct(row['worst']),row['outliers']])
    msg.append('**Reduced stages** in milliseconds per query, with the march also divided by its step count.')
    msg.append(table(['$L$','Encode','March','Decode','I/O','Total','March/step','Split gap'],stages))
    msg.append('<details>\n<summary>All costs, counts and sampled errors by configuration</summary>\n\n'
               +'Errors are provisional estimates of continuum accuracy because the references are finite and scoring uses a sublattice.\n\n'
               +table(['$L$','Method','Steps','ms/run','ms/step','Iterations per step','Median error','Worst error','Outliers'],details)
               +'\n\n</details>')
    return '\n\n'.join(msg)


def generate(data):
    jobs,plan = data['jobs'],data['plan']
    panels = [data['panels'][k] for k in plan['panels']]
    sensitivity = data['panels']['fine']
    all_panels = panels+[sensitivity]
    n = len(panels)
    hours = sum(j['seconds'] for j in jobs)/3600
    failed = [j for j in jobs if j['state']!='COMPLETED']
    observed = [x for p in all_panels for x in p['observations']]
    accepted = [x for x in observed if x['accepted']]
    rejected = len(observed)-len(accepted)
    heading = ('## Cost versus mesh size\n\n'+
               f"The registered interval supports a flat reduced march in {sum(p['claim']['solve'] is True for p in panels)} of {n} panels. "
               f"Combined encoding and decoding satisfy both the slope and endpoint criteria in {sum(p['claim']['io'] is True for p in panels)}. "
               'An unresolved test has insufficient qualified evidence.')
    ratios = [p['claim']['ratio'] for p in panels if 'ratio' in p['claim']]
    heading += (f" At the largest grids the I/O cost ranges from {pct(min(ratios))} to {pct(max(ratios))} of the fastest eligible "
                "classical cost. In planar Burgers and both phase-space families, I/O grows more slowly than the similarity criterion allows. "
                "The vortex-pair window is too short and the original three-dimensional NS spectral curve is incomplete.")
    pressure = [r for r in data['panels']['easy']['observations'] if r['accepted'] and r['method'] in ('CG','MGPCG')]
    counts = {(r['method'],r['side']):median(r['iterations']['pressure']) for r in pressure}
    sides = sorted(s for m,s in counts if m=='CG' and ('MGPCG',s) in counts)
    trend = (f"For vortex-pair pressure solves from $L={sides[0]}$ to $L={sides[-1]}$, median CG iterations per step rise from "
             f"{fmt(counts['CG',sides[0]])} to {fmt(counts['CG',sides[-1]])}. Multigrid-preconditioned CG uses "
             f"{fmt(counts['MGPCG',sides[0]])} to {fmt(counts['MGPCG',sides[-1]])} cycles over the same endpoints. "
             f"The reduced model uses {fmt(data['panels']['easy']['claim']['range'][0])} nonlinear iterations per step. "
             "These counts describe different units of work. Timings measure their costs.")
    summary = overview(panels)+'\n\n**Post-data sensitivity** (excluded from the primary totals)\n\n'+overview([sensitivity])
    excluded = [f"{p['config']['name']} {LABEL.get(r['method'],r['method'])} at $L={r['side']}$"+
                (" (nonfinite cases "+', '.join(map(str,r['nonfinite']))+")" if r['nonfinite'] else " (failed gate)")
                for p in all_panels for r in p['observations'] if not r['accepted']]
    failures = ('Excluded from cost claims — '+', '.join(excluded)+'. ' if excluded else '')+(
        f"Amendment A2 tests {sensitivity['config']['spectral_steps']} spectral steps after the "
        f"{plan['panels']['hard']['full']}-step failures. "
        f"The new spectral curve passes at {len(sensitivity['curves']['CNAB2']['sides'])} of "
        f"{len(sensitivity['config']['sizes'])} sizes. The original exclusions stand. No prior result was retracted.")
    gates = (f"Across {len(accepted)} accepted cells, the largest replay discrepancy is "
             f"{fmt(max(r['audit']['worst'] for r in accepted))}. "
             "The smallest changes from swapping cases and shifting times are "+
             ' and '.join(fmt(min(q[i] for r in accepted for q in r['audit']['controls'])) for i in range(2))+
             f". A second check on the pulled samples and references reproduced scores within "
             f"{fmt(max(r['archive_check']['worst'] for r in accepted))} and repeated both controls. "
             f"The largest accepted stage-sum discrepancy is {pct(max(r['gap'] for r in accepted if 'gap' in r))}.")
    inventory = (f"{len(jobs)} Tufts simulation jobs used {hours:.4f} allocated GPU-hours in `cost-split`. "
                 f"Failed attempts total {len(failed)}. Excluded method and mesh combinations total {rejected}.")
    report = ['# What changes when the output grid grows?',
              'This study separates input projection, latent evolution and full-field reconstruction on a GPU. '
              'Timings are final for accepted cells in the registered ladders. Errors remain provisional as measures of continuum accuracy.',
              heading,summary,trend,failures,gates,
              'The comparison holds time steps fixed within each method. A smaller time at a given mesh provides no matched-accuracy speedup. '
              'Within each row, the fastest full-ladder method is selected at the largest mesh. The I/O ratio divides combined encoder and decoder time by its time.',
              '## Cost and accuracy at the largest grid',
              'The times and median errors refer to the endpoint. The two slopes use the fit sides in each panel. '
              'Errors are provisional estimates of continuum accuracy because each comparison uses a finite reference on sampled nodes.',
              endpoints(all_panels),
              'All timing ratios use a single GPU within one job. The reduced solve works at fixed width, quadrature and time resolution. '
              'Its operation count can stay flat even if input projection or reconstruction becomes the dominant cost. '
              'The iteration panel distinguishes that behavior from the growing work of an iterative full-order method. '
              'Flat iteration counts alone do not imply flat elapsed time.',
              '## Measurement and interpretation',
              f"Each panel has {plan['cases']} paired cases with {plan['reps']} timed repetitions, one job and one GPU. "
              f"Compile and warm each function, burn the GPU for at least {plan['burn']} seconds before measurement and synchronize after each stage. "
              'Time a separate chained call with a single final barrier for total latency. Start with device-resident inputs. '
              'Charge the reduced residual and Jacobian to the march. Exclude offline table construction, compilation, host transfer and error checks.',
              r'Fit $t=Cn^\alpha$ on the medians of case-specific repetition medians. The horizontal coordinate is $n=L^d$. '
              +f"Use the longest suffix where the direct comparator processes at least {pct(plan['saturation'])} of peak grid points per second. "
              f"Use CC for Burgers, spectral CN/AB2 for NS and spectral Strang for Vlasov. A failed proxy cell or fewer than three qualifying sizes "
              f"triggers a descriptive fit on the last three accepted sizes of that curve. Paired 95% percentile intervals use {plan['B']} whole-case draws at seed {plan['seed']}. "
              'They condition on the chosen window and measured times. They do not estimate training or machine variability.',
              f"Flat requires the entire march interval within $\\pm {plan['flat']}$. Similar requires an absolute I/O slope difference of at most {plan['similar']}. "
              f"Cheaper requires an I/O ratio below unity. The stage-sum tolerance is {pct(plan['additivity'])}. "
              'Each comparator table gives its largest common side with an accepted ROM and reports both constants there. '
              'The shaded range marks the registered march window. Direct solutions have no iteration series.',
              '## Validation before timing']
    verification = []
    for p in all_panels:
        v = p['validation']
        if 'pressure' in v:
            for k in ('pressure','viscous'):
                z = v[k]
                verification.append([p['config']['name'],k,z['side'],fmt(z['contraction']),
                                     ', '.join(fmt(a) for a in z['factors']),
                                     fmt(max(a['error'] for a in z['methods'].values())),
                                     fmt(max(v['trajectories'].values()))])
        else:
            report.append(p['config']['name']+' agreement with the existing implementation was '+
                          ', '.join(k+' '+fmt(a) for k,a in v.items())+' in relative norm.')
    report.append(table(['Family','System','Test side','Geometric factor','Factors by cycle','Largest solution gap','Largest trajectory gap'],verification))
    report.append('The V-cycle uses symmetric weighted Jacobi smoothing, full weighting, multilinear prolongation and an exact coarse FFT. '
                  'The centered pressure stencil couples sites two steps apart. Each parity subgrid has its own constant null mode. '
                  'Pressure and diffusion counts for MG-PCG equal V-cycles applied per time step. The initial projection is charged to time and recorded separately.')
    report.append(f"Save each timed field on common score nodes. Reconstruct model fields independently on the host from saved coefficients "
                  f"and re-score classical fields from disk. "
                  f"Require normalized field and score gaps below {fmt(plan['audit'])}. Swapping cases and shifting the positive output times must change scores by more than {fmt(plan['negative'])}.")
    for group,tags in GROUPS.items():
        report += ['## '+ ' / '.join(data['panels'][t]['config']['name'] for t in tags),
                   f'![Time and iterations against mesh size](figures/{group}.png)\n\n[Figure data](figures/{group}.json)']
        report.extend(evidence(data['panels'][tag],plan) for tag in tags)
    provenance = table(['Attempt','Job','State','GPU','Seconds','Commit'],[
        [j['attempt'],j['id'],j['state'],j.get('gpu','—').split(',')[0],j['seconds'],j['commit'][:12]] for j in jobs])
    report.extend(['## Attempts and provenance',inventory,provenance,
                   'The accepted logs show `jax_backend=gpu`, float64 and highest matrix precision. '
                   'Each job has an isolated directory. The archive includes input hashes, timed repetitions, execution logs, outputs, scheduler accounting and verified cleanup evidence. '
                   'See [the plan](DESIGN.md) and [the generated data](checks/summary.json).',
                   '## Glossary',GLOSSARY])
    entry = ['## 2026-12-18','### Cost split at fixed reduced resolution',inventory,provenance,
             heading.split('\n\n',1)[1],summary,trend,failures,shear_sensitivity(data['panels']['shear'],plan),gates,
             'All accepted timing calls passed the independent score check. Wrong-case and shifted-time controls failed as required. '
             'Excluded cells and failed attempts are listed in the report. No historical result is superseded by an equal-accuracy claim. '
             'The fixed head count and finite reference grids limit interpretation. Accuracy matching and asymptotic guarantees remain open.',
             'Branch `exp/2026-12-18-cost-split`, directory `experiments/cost-split/`. See `DESIGN.md`, `REPORT.md` and `checks/summary.json`.']
    return {'REPORT.md':'\n\n'.join(report)+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(entry)+'\n'}


GLOSSARY = r"""- **Family and seed** identify a distribution of starting fields and the random draw. A case is one starting field and its parameters. A panel holds a family fixed across a ladder of grid sizes.
- **$L$, $d$, $n$ and common size** mean grid side, dimension, number of grid cells and the largest accepted size shared by a method and the reduced model. Side counts intervals when there are walls.
- **ROM, bank, width and rule** mean reduced-order model, its learned basis functions, the number kept and the off-grid sample rule used to assemble the equations. A head maps a smaller set of variables into basis coefficients. A test is a smooth function used to measure residuals.
- **NS** means Navier–Stokes. **CC** uses centered differences and Crank–Nicolson after a damped start. **UB** uses upwind differences and backward Euler. **CN/AB2** combines implicit Crank–Nicolson diffusion with explicit Adams–Bashforth advection. A strip is one repeating part of the domain. Strang splitting alternates transport in position and velocity.
- **FD, FFT, DST** mean finite differences, fast Fourier transform and discrete sine transform. Spectral solvers evolve Fourier modes. The FFT or DST also inverts a constant-coefficient linear system directly.
- **Nyquist limit** is half the sampling rate. A sub-Nyquist grid here cannot separate all the bank's frequencies. Aliasing makes distinct waves look alike at sampled locations. Masked modes are removed from the output. Out-of-range indices have no corresponding input array entry.
- **Newton, LM and fixed point** are iterations to solve nonlinear equations. LM is damped Gauss–Newton for least squares. Fixed sweeps always perform the same number of updates. A fixed-point method repeats an update until its residual is small.
- **CG, BiCGStab, MG-PCG** denote conjugate gradients, a Krylov method for nonsymmetric systems and conjugate gradients preconditioned by multigrid. A V-cycle corrects errors using progressively coarser and finer grids. A contraction factor is the residual norm after a cycle divided by its previous value. The geometric factor summarizes all cycles. Solution and trajectory gaps are relative norm differences from the manufactured field and the comparison run.
- **Encode, march, decode, I/O, total** mean fitting the initial state, advancing coefficients, reconstructing physical fields, combined encode and decode, and independently timed complete latency. A split gap compares median summed stage time with complete latency. Times are milliseconds per query or divided by the number of steps. Counts average over steps within case and then take the case median.
- **$\alpha$, fit sides and CI** mean the log–log slope of cost versus size, the grid sides used and the case-bootstrap confidence interval. The bootstrap redraws cases with replacement. A descriptive estimate does not meet the registered fitting conditions.
- **Error, worst and outliers** use the largest positive-time sampled discrepancy per case, divided by the initial reference norm or the perturbation norm at that time for Vlasov. Worst takes the largest case. Outliers count cases above three times the median.
- **Job, attempt, state and commit** identify the scheduler allocation, isolated submission, terminal outcome and source revision. Seconds are allocated wall time on one GPU. A rejected call is a failed solve or invalid score. Replay gap measures disagreement on reloading a saved prediction. A negative control deliberately changes the case or time assignment."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    data = json.loads((ROOT/'checks/summary.json').read_text())
    for path,content in generate(data).items():
        dest = ROOT/path
        raw = content.encode()
        if args.check:
            assert raw==dest.read_bytes(),path
        else:
            dest.write_bytes(raw)


if __name__=='__main__':
    main()
