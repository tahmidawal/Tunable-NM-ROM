"""Render the report and coordinator's entry from checks/summary.json only."""
import argparse
import json
from pathlib import Path
from statistics import median

from analyze import GROUPS
from comparisons import build_summary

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


def error_cells(comparison):
    return [pct(comparison['model']['median_error']),pct(comparison['classical']['median_error']),
            fmt(comparison['error_ratio'])+'×']


ERROR_HEAD = ['ROM error','Classical error','Error ratio ROM/classical']


def overview(panels,comparisons):
    rows = []
    for p in panels:
        c,f = p['curves'],p['claim']
        end = p['config']['sizes'][-1]
        iters = '–'.join(fmt(x) for x in sorted(set(f['range'])))
        if p['tag'] in ('hard','fine'):
            iters += ' fixed'
        rows.append([p['config']['name'],end,estimate(c['solve']),estimate(c['total']),iters,
                     LABEL.get(f['fastest'],f['fastest']),*error_cells(comparisons[p['tag']])])
    return table(['Family','Max $L$',r'March $\alpha$ [CI]',r'Total $\alpha$ [CI]',
                  'ROM iterations/step','Classical method',*ERROR_HEAD],rows)


def endpoints(panels,comparisons):
    rows = []
    for p in panels:
        cfg,c,f = p['config'],p['curves'],p['claim']
        last = cfg['sizes'][-1]
        k = f['fastest']
        base,io = c[k],c['I/O']
        rows.append([cfg['name'],last**cfg['d'],LABEL.get(k,k),estimate(base),estimate(io),
                     yes(f['io']),*error_cells(comparisons[p['tag']])])
    return table(['Family','$n$','Classical method',r'Classical $\alpha$ [CI]',r'I/O $\alpha$ [CI]',
                  'Similar and cheaper?',*ERROR_HEAD],rows)


def screen(panels,comparisons):
    rows = []
    for p in panels:
        c = comparisons[p['tag']]
        rom,pick = c['model'],c['post_data']['selected']
        if pick:
            assert pick['side']<rom['side']
            right = [LABEL.get(pick['method'],pick['method']),pick['side'],pct(pick['median_error']),
                     ms(pick['seconds']),fmt(c['post_data']['time_multiple'])+'×']
        else:
            right = ['None','—','—','—','—']
        rows.append([p['config']['name'],rom['side'],pct(rom['median_error']),ms(rom['seconds']),*right])
    return table(['Family','ROM $L$','ROM median error','ROM total ms','Selected classical method',
                  'Coarser $L$','Classical median error','Classical ms','Time multiple, coarse classical over ROM'],rows)


def build_table(data,derived,basis):
    rows = []
    for r in derived['basis']:
        rows.append([data['panels'][r['tag']]['config']['name'],r['side'],r['rows'],r['width'],
                     f"{r['GB']:.5g}",ms(r.get('seconds')),ms(r.get('minimum')),ms(r.get('maximum'))])
    lines = ['## Offline cost of the Burgers decoder',
             r'The cached basis has $(L-1)^d$ interior rows and $R$ columns. It occupies $8(L-1)^d R$ bytes in double precision. '
             r'The $n\times R$ estimate includes the boundary rows that the implementation supplies by zero padding. '
             'The table gives actual array storage in decimal GB. Weights and temporary buffers require additional memory. '
             'The model reuses this table across queries at a given mesh and width. **All online times exclude its construction.**']
    if basis:
        gpu = basis['gpu'].split(',')[0]
        worst = max(r['worst'] for r in derived['basis'])
        lines.append(f"Post-data setup benchmark, job {basis['job']} on {gpu}, commit `{basis['commit'][:12]}`. "
                     f"After one warm build, each size has {basis['reps']} timed builds with a fresh GPU burn before each. "
                     "Times include coordinate generation, transfers, feature evaluation, rotation, assembly and synchronization. "
                     "They exclude model loading, fixed-operator setup, compilation and validation. "
                     f"Every build passed the host basis check, coefficient replay and both negative controls. Worst discrepancy {fmt(worst)}. "
                     "These measurements come from a separate allocation and cannot be added to the online timings.")
    else:
        lines.append('Build time is unmeasured. Storage is calculated from the registered plan.')
    lines.append(table(['Family','$L$','Interior rows','$R$','GB','Median build ms','Min ms','Max ms'],rows))
    return '\n\n'.join(lines)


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


def evidence(p,plan,comparison):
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
    rom_error,full_error,ratio = error_cells(comparison)
    comparator = claim['fastest']
    msg.append(f"**Largest grid, $L={cfg['sizes'][-1]}$.** Provisional median errors are {rom_error} for the ROM "
               f"and {full_error} for {LABEL.get(comparator,comparator)}. ROM error divided by classical error is **{ratio}**. "
               "The time curves compare output grids at different accuracy levels.")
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
        if p['tag']=='b2':
            msg.append(f"The median of {fmt(claim['range'][0])} LM iterations per step reflects the production "
                       f"stationarity tolerance of {p['setup']['tolerances'][0]:.0e}. Changing the stopping rule could change that count.")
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
            msg.append(f"The absolute I/O slope gap is {fmt(diff)} compared with the limit {plan['similar']}.")
    fitrows = []
    observed = {(r['method'],r['side']):r['median'] for r in valid}
    for name,c in curves.items():
        side = c['common']
        model_error = observed['Model',side]
        other = observed.get((name,side))
        fitrows.append([LABEL.get(name,name),', '.join(map(str,c['sizes'])) or '—',estimate(c),
                        side or '—',side**cfg['d'] if side else '—',ms(value(c,side)),
                        pct(model_error),pct(other),fmt(model_error/other)+'×' if other else '—'])
    msg.append('Times and provisional median errors use the largest side common to that curve and the ROM. '
               'All stages share the error of the returned ROM field.')
    msg.append(table(['Curve','Fit sides',r'$\alpha$ [CI]','Common $L$','Common $n$','Curve ms',*ERROR_HEAD],fitrows))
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


def generate(data,basis=None):
    jobs,plan = data['jobs'],data['plan']
    panels = [data['panels'][k] for k in plan['panels']]
    sensitivity = data['panels']['fine']
    all_panels = panels+[sensitivity]
    derived = build_summary(data,basis)
    comparisons = derived['panels']
    n = len(panels)
    hours = sum(j['seconds'] for j in jobs)/3600
    failed = [j for j in jobs if j['state']!='COMPLETED']
    observed = [x for p in all_panels for x in p['observations']]
    accepted = [x for x in observed if x['accepted']]
    rejected = len(observed)-len(accepted)
    total = [p['curves']['total']['estimate'][0] for p in panels]
    assert all(p['curves']['total']['estimate'][1]>0 for p in panels)
    assert all(max(map(abs,p['curves']['solve']['estimate'][1:]))<=plan['flat'] for p in panels)
    heading = ('## Cost versus mesh size\n\n'
               '**The march is empirically flat in every family. The full ROM query grows with mesh size.** '
               f"Total-time exponents range from {min(total):.3f} to {max(total):.3f}. "
               f"The registered test supports a flat march in {sum(p['claim']['solve'] is True for p in panels)} of {n} primary panels. "
               "The vortex-pair window is too short and the original three-dimensional NS spectral curve is incomplete. "
               "Those two estimates are descriptive. The flatness threshold applies to the march alone.")
    ratios = [comparisons[p['tag']]['error_ratio'] for p in panels]
    higher = [v for v in ratios if v>1]
    warning = (f"**Same mesh, different accuracy.** At the largest side the classical method has lower median error in "
               f"{len(higher)} of {n} families. ROM error is {fmt(min(higher))}× to {fmt(max(higher))}× the classical error there. "
               f"In three-dimensional NS the ROM has lower error ({fmt(comparisons['hard']['error_ratio'])}× the FD-FFT error). "
               "Several classical solutions are over-resolved for the ROM's accuracy. **The timings establish no accuracy-matched speedup.** "
               "Panels ran on different GPUs. Compare time constants only within the same allocation.")
    notes = ('The classical method is the fastest one at the last mesh among those accepted on every size in that job. '
             'All error columns are provisional medians on the scoring lattice against finite references. '
             'An error ratio above unity favors the classical method. The ratio uses unrounded errors.')
    post = ('**Descriptive, post-data.** Among accepted methods and sizes in each original job, select the lowest median time '
            'whose median sampled error is at or below the ROM median error at its largest grid. The same cases set the target '
            'and select the winner. **Every selected classical output is on a coarser grid. Upsampling was not timed.** '
            'The time multiple divides the selected classical time by the largest-grid ROM total, including encoding and decoding. '
            'A value below unity means the coarser query finished sooner. This search cannot establish a registered matched-accuracy comparison.')
    ladder = screen(panels,comparisons)
    decode = [p for p in panels if p['curves']['decode']['seconds'][-1]>p['curves']['solve']['seconds'][-1]]
    assert all(p['curves']['decode']['seconds'][-1]>p['curves']['encode']['seconds'][-1] for p in panels)
    stages = ('Decoding dominates encoding at every largest mesh. It also exceeds the march in '
              +', '.join(p['config']['name'] for p in decode)+'. The march remains the largest stage in the other families. '
              'Only NS uses an encoder that scans a grid growing with mesh size. The vortex pair and the cube read the full field, '
              'while double shear reads one periodic strip. Burgers samples the input at fixed resolution. '
              'Vlasov encodes two scalar parameters. The hypothesis that a full-field encoder scales like a classical solve '
              'is untested in Burgers and Vlasov.')
    iteration_note = (f"The {fmt(data['panels']['b2']['claim']['range'][0])} Burgers 2D iterations per step reflect "
                      f"the {data['panels']['b2']['setup']['tolerances'][0]:.0e} stationarity tolerance. "
                      f"NS 3D uses {data['panels']['hard']['setup']['iters']} fixed sweeps per step by design.")
    pressure = [r for r in data['panels']['easy']['observations'] if r['accepted'] and r['method'] in ('CG','MGPCG')]
    counts = {(r['method'],r['side']):median(r['iterations']['pressure']) for r in pressure}
    sides = sorted(s for m,s in counts if m=='CG' and ('MGPCG',s) in counts)
    trend = (f"For vortex-pair pressure solves from $L={sides[0]}$ to $L={sides[-1]}$, median CG iterations per step rise from "
             f"{fmt(counts['CG',sides[0]])} to {fmt(counts['CG',sides[-1]])}. Multigrid-preconditioned CG uses "
             f"{fmt(counts['MGPCG',sides[0]])} to {fmt(counts['MGPCG',sides[-1]])} cycles over the same endpoints. "
             f"The reduced model uses {fmt(data['panels']['easy']['claim']['range'][0])} nonlinear iterations per step. "
             "These counts describe different units of work. Timings measure their costs.")
    summary = overview(panels,comparisons)+'\n\n**Post-data sensitivity** (excluded from the primary totals)\n\n'+overview([sensitivity],comparisons)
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
    mg = [(t,value(p['curves']['FD-FFT'],s)) for p in panels if 'MGPCG' in p['curves']
          for s,t in zip(p['curves']['MGPCG']['sides'],p['curves']['MGPCG']['seconds'])]
    assert mg and all(fft<pcg for pcg,fft in mg)
    multigrid = (f"Multigrid demonstrates preconditioning and iteration counts. FD-FFT was faster at all {len(mg)} shared "
                 "NS sizes across the panels. The iterative methods covered shorter ladders and served as diagnostics. "
                 "The main classical comparisons use the direct solvers.")
    cfl = (r'Classical step counts stay fixed as $n$ increases. For an advective CFL limit $\Delta t\propto L^{-1}$, '
           r'holding the final time fixed would multiply the step count by a factor proportional to $n^{1/d}$. '
           r'With linear cost per step, the resulting classical exponent would be $1+1/d>1$. This is a scaling argument, not a measured fit.')
    build = build_table(data,derived,basis)
    report = ['# What changes when the output grid grows?',
              'This study separates input projection, latent evolution and full-field reconstruction on a GPU. '
              'Query timings are final for accepted cells, with a post-data accuracy comparison and setup benchmark.',
              warning,heading,notes,summary,stages,iteration_note,
              '## Cheapest classical run on the existing ladder meeting the ROM median error',
              post,ladder,'**Separate post-data time-step sensitivity**',screen([sensitivity],comparisons),
              '## Encoding and decoding at the largest grid',
              f"Combined encoding and decoding satisfy both the slope and endpoint criteria in {sum(p['claim']['io'] is True for p in panels)} primary panels. "
              "In planar Burgers and both phase-space families, I/O grows more slowly than the similarity criterion allows. "
              "The error ratio again divides the ROM median by the same-grid classical median.",
              endpoints(all_panels,comparisons),build,
              '## Iterations and solver choice',trend,multigrid,cfl,failures,gates,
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
              f"Cheaper requires lower combined I/O cost at the last grid. The stage-sum tolerance is {pct(plan['additivity'])}. "
              'The shading on the time and iteration plots marks the march fit window. Separate labels identify registered, descriptive '
              'and post-data fits. Shorter comparator windows are listed in each fit table. '
              r'The $n^1$ and $n^0$ guides show linear and constant cost with arbitrary vertical offsets. Direct solutions have no iteration series.',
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
        report.extend(evidence(data['panels'][tag],plan,comparisons[tag]) for tag in tags)
    provenance = table(['Attempt','Job','State','GPU','Seconds','Commit'],[
        [j['attempt'],j['id'],j['state'],j.get('gpu','—').split(',')[0],j['seconds'],j['commit'][:12]] for j in jobs])
    report.extend(['## Attempts and provenance',inventory,provenance,
                   'The accepted logs show `jax_backend=gpu`, float64 and highest matrix precision. '
                   'Each job has an isolated directory. The archive includes input hashes, timed repetitions, execution logs, outputs, scheduler accounting and verified cleanup evidence. '
                   'See [the plan](DESIGN.md), [original results](checks/summary.json), [post-data comparisons](checks/comparisons.json) '
                   'and [all allocation times](checks/accounting.json).'+
                   (' [Offline repetitions and audits](checks/basis.json) are archived separately.' if basis else ''),
                   '## Glossary',GLOSSARY])
    entry = ['## 2026-12-18','### Cost split at fixed reduced resolution',inventory,provenance,
             warning,heading.split('\n\n',1)[1],notes,summary,post,ladder,stages,iteration_note,trend,multigrid,cfl,
             build.split('\n\n',1)[1],failures,shear_sensitivity(data['panels']['shear'],plan),gates,
             'All accepted timing calls passed the independent score check. Wrong-case and shifted-time controls failed as required. '
             'Excluded cells and failed attempts are listed in the report. No historical result is superseded by an equal-accuracy claim. '
             'The fixed head count and finite reference grids limit interpretation. Accuracy matching and asymptotic guarantees remain open.',
             'Branch `exp/2026-12-18-cost-split`, directory `experiments/cost-split/`. See `DESIGN.md`, `REPORT.md` and `checks/summary.json`.']
    return {'REPORT.md':'\n\n'.join(report)+'\n','LAB-LOG-ENTRY.md':'\n\n'.join(entry)+'\n',
            'checks/comparisons.json':json.dumps(derived,indent=2,allow_nan=False)+'\n'}


GLOSSARY = r"""- **Family and seed** identify a distribution of starting fields and the random draw. A case is one starting field and its parameters. A panel holds a family fixed across a ladder of grid sizes.
- **$L$, $d$, $n$ and common size** mean grid side, dimension, number of grid cells and the largest accepted size shared by a method and the reduced model. Side counts intervals when there are walls.
- **ROM, bank, width and rule** mean reduced-order model, its learned basis functions, the number kept and the off-grid sample rule used to assemble the equations. A head maps a smaller set of variables into basis coefficients. A test is a smooth function used to measure residuals.
- **Interior rows, $R$, GB and build time** are the stored grid points away from walls, the number of basis columns, decimal gigabytes and the time to construct that reusable array. Min and max give the fastest and slowest timed builds.
- **CFL** is the Courant–Friedrichs–Lewy condition. For explicit transport it can limit how far a wave travels in a time step compared with a grid cell.
- **Over-resolution** means obtaining lower error than the specified target. The error ratio uses ROM error divided by classical error. Only the post-data ladder search gives a time multiple. That multiple compares a coarse classical output with the large-grid ROM output and excludes interpolation.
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
    basis = json.loads((ROOT/'checks/basis.json').read_text())
    for path,content in generate(data,basis).items():
        dest = ROOT/path
        raw = content.encode()
        if args.check:
            assert raw==dest.read_bytes(),path
        else:
            dest.write_bytes(raw)


if __name__=='__main__':
    main()
