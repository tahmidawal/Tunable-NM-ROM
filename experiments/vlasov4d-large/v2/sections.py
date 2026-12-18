"""Combine nonlinear and linear-regime evidence into one report and lab entry."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('v2')


def load(key):
    return json.loads((BASE/'checks'/f'{key}.json').read_text())


def archive():
    panels = {k:load(k) for k in ['pilot','train','ref','scale','match']}
    assert panels['pilot']['qualified'] and panels['ref']['qualified']
    jobs,raw = [],{}
    for panel in panels.values():
        checks = panel['checks']
        assert not checks['real']['failed']
        assert all(checks[k]['count']==checks[k]['failed']>0 for k in ['swap','shift'])
        for j in (panel['jobs'] if 'jobs' in panel else [panel['job']]):
            buf = (BASE/'runs'/j['attempt']/'output/result.json').read_bytes()
            assert j['result_sha256']==hashlib.sha256(buf).hexdigest()
            r = json.loads(buf)
            assert r['complete'] and r['commit']==j['commit']
            raw[j['panel']] = r
            jobs.append(j)
    rejected = load('rejected')
    jobs = sorted(jobs+rejected,key=lambda j:int(j['job']))
    assert set(j['attempt'] for j in jobs)=={p.name for p in (BASE/'runs').iterdir() if p.is_dir()}
    return panels,jobs,raw,rejected


def mesh(pair):
    return '×'.join(map(str,pair))


def words(values):
    return ', '.join(str(v) for v in values)


def merge(docs,old_jobs,formats):
    num,pct,ratio,ci,name,table = formats
    gates,jobs,raw,failed = archive()
    fit,stats = load('fits'),load('replay')
    r = raw['match']
    test = gates['ref']['cases']
    pilot = gates['pilot']['cases']
    training = gates['train']
    out,scale = fit['match'],fit['scaling']
    configs,diag = out['cells'],out['diagnostics']
    widths = r['width']
    primary = raw['scale']['width'][0]
    key = f"w{primary}_{r['reference'][0]}_{r['reference'][1]}_{r['steps']}"
    models = [key.replace('w'+str(primary),'w'+str(w)) for w in widths]
    assert set(models)=={k for k in configs if k.startswith('w')}
    total_v2 = sum(j['seconds'] for j in jobs)
    account = (f"V2 used {len(jobs)} Tufts jobs and {total_v2:,} GPU-seconds ({num(total_v2/3600)} GPU-hours), "
               f"including the excluded attempt. Across both studies the lane used {len(jobs)+len(old_jobs)} jobs "
               f"and {num((total_v2+sum(j['seconds'] for j in old_jobs))/3600)} GPU-hours.")
    target = pct(fit['target'])
    best = [min(z['peaks'][k] for k in z['output_linear']) for z in pilot]
    bestoutput = [min(z['output_linear'].values()) for z in pilot]
    linear_keys = [k for k in configs if k.startswith(('linear_','fourth_'))]
    linear_err = min(configs[k]['dense']['median'][0] for k in linear_keys)
    grid = next(g for g in raw['pilot']['ladder'] if f'g{g[0]}v{g[1]}' in gates['pilot']['passing'])
    screen = (f"The best linearized solver missed the {target} target by factors of "
              f"{words(num(e/fit['target']) for e in best)} on the two development cases. "
              f"The smallest passing sampled nonlinear grid was {mesh(grid)}, or {(grid[0]*grid[1])**2:,} points. "
              f"The best linearized median on held-out dense frames was {pct(linear_err)}.")
    cell = configs[key]
    result = out['match']['dense']['inclusive'][key]['joint']
    winner = result['winner']
    assert winner and result['ratio'][1] is not None
    timing = cell['ms']
    primary_diag = diag[key]
    win_diag = diag[winner]
    status = ('The bank was faster' if result['ratio'][1]>1 else
              'The classical solver was faster' if result['ratio'][2]<1 else 'The interval was inconclusive')
    headline = (f"**{status} in the nonlinear beam test.** At width {primary}, the bank returned "
                f"{r['frames']} full distributions on {mesh(r['reference'])} in {num(timing[0])} ms. "
                f"Dense-time peak error was {pct(cell['dense']['median'][0])} median and "
                f"{pct(cell['dense']['worst'][0])} worst. The fastest classical method matching both, "
                f"{name(winner)}, took {num(result['ms'])} ms. Classical time divided by bank time was "
                f"**{ci(result['ratio'],ratio)}**.")
    other = out['match']['output']['inclusive'][key]['joint']
    secondary = (f"For output times the joint match was {name(other['winner'])}, giving "
                 f"**{ci(other['ratio'],ratio)}**. Both comparisons charge the entire dense trajectory. "
                 f"The bank exceeded {target} on {cell['dense']['over']} of {len(test)} dense trajectories. "
                 f"Physics flags affected {primary_diag['flags']} bank and {win_diag['flags']} matching classical trajectories.")
    bound = (f"The classical method reached {pct(result['median'])} median and {pct(result['worst'])} worst. "
             f"The tighter matching margin was {pct(min(cell['dense'][a][0]-result[a] for a in ['median','worst']))}. "
             f"The largest combined refinement diagnostic was {pct(out['refgap'])}. "
             + ('This match lies inside that diagnostic.' if result['close'] else 'The margin exceeds that diagnostic.')
             + ' The selection is relative to the discrete reference. Refinement gaps do not bound continuum error.')
    if winner.split('_')[1:]==key.split('_')[1:]:
        bound += ' The selected configuration shares the reference grid and step count.'
    scope = (f"This experiment tests a short, finite-amplitude interaction through $T={num(r['T'])}$ "
             f"with {len(r['modes'])} prescribed initial waves and a narrow parameter range. "
             "It does not establish saturation, arbitrary-spectrum generalization, a break-even training volume, "
             "or superiority to every possible nonlinear solver. The bank learned its spatial functions from snapshots. "
             "The initial waves enter only through the family, initial projection and diagnostics.")
    lines = ['## V2 · Nonlinear interactions of cold beams','',headline,'',secondary,'',bound,'',screen,'',scope,'',
             '### How the regime qualified','',
             f"[Registration and amendments](DESIGN-v2.md) · [coordinator follow-up](BRIEF-v2.md) · "
             f"[replay instructions](README.md). The family uses equal cold populations with velocity spread "
             f"{num(r['sigma'])}. The perturbation amplitude ranges from {num(r['box'][0][0])} to "
             f"{num(r['box'][1][0])} per wave. The classical pilot fixed the regime before learning or timing.",
             '', r'Each error is the peak of $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ over the specified times. '
             'The two bands below measure the signal outside smaller spatial or velocity Fourier spaces. '
             'Either missing band rules out the target on that case. The lower bound applies to uniform tensor grids. '
             'The independently refined solution includes both spatial and velocity refinement.']
    table(lines,['Cohort','Case','Spatial band','Velocity band','Fine gap','Time estimate','Best linear dense','Best linear output'],
          [(tag,i,*map(pct,c['bands']),pct(c['peaks']['fine']),pct(c['time']),
            pct(best[i]) if tag=='Pilot' else '—',pct(bestoutput[i]) if tag=='Pilot' else '—')
           for tag,group in [('Pilot',pilot),('Test',test)] for i,c in enumerate(group)])
    train = raw['train']
    lines += [f"The reference used {mesh(r['reference'])} and {r['steps']} Strang steps. "
              f"The finer mesh was {mesh(r['fine'])}. The time estimate uses one third of the half-step-count gap.",
              '', '### Learning and the timed decode','',
              f"The bank used {len(train['train'])} training cases and {train['train_frames']} snapshots per case. "
              f"Two coordinate networks learned {train['architecture'][0][-1]} spatial and "
              f"{train['architecture'][1][-1]} velocity directions per axis. Joint training data supplied "
              f"{train['spatial']} spatial factors. The largest normalized training reconstruction error was "
              f"{pct(training['max_error'])}, including projection loss. This measures representation separately from rollout.",
              '', '~~~mermaid','flowchart LR','    A[Training fields] --> B[Learned axis functions]',
              '    B --> C[Ordered product basis]','    C --> D[Shifted weak integrals]',
              '    D --> E[Coefficient solve]','    C --> F[Timed Fourier interpolation]',
              '    E --> G[Full distribution]','    F --> G',
              '    classDef offline fill:#e2edf9,stroke:#336699,color:#123047',
              '    classDef online fill:#d7f7e8,stroke:#11835c,color:#13392e',
              '    class A,B,C,D offline','    class E,F,G online','~~~','',
              'The timer includes interpolation of the native network values on both axes, spatial factor assembly, '
              'coefficient contraction and the analytic background. The weak integrals use an off-mesh tensor rule. '
              'Its full product node count is large. Factorization keeps assembly offline and avoids a dense quadrature array.']
    table(lines,['Width','Order per axis','Product nodes','Tests','Coverage','Condition'],
          [(*k.split('_'),f"{v['m']:,}",v['M'],pct(v['seen']),num(v['condition'])) for k,v in r['settings'].items()])
    errors = [d[0] for row in r['rows'] for k in models for d in row['results'][k]['solver']]
    lines += [f"Raising the order per axis from {r['rule']} to {r['finer']} at width {primary} changed the distribution "
              f"by at most {pct(max(gates['match']['gaps']))} of the reference perturbation. "
              f"The largest measured relative solver residual was {num(max(errors))} at tolerance {num(r['tolerance'])}.",
              '', '### Matched times on the sealed cohort','',
              f"The inclusive menu has {len(configs)-len(models)} classical configurations. The nonlinear subset removes "
              f"the {len(linear_keys)} linearized entries. Each request produced {r['frames']} frames, with every fourth frame "
              f"defining the output subset. Stage boundaries are synchronized. Each measurement follows warm-up and clock burn. "
              f"Use medians over {r['reps']} repetitions and then over cases. Intervals cover "
              f"{pct(fit['confidence'])} of the paired case bootstrap distribution, with {fit['bootstrap']:,} draws "
              f"at seed {fit['seed']}. Each draw repeats selection. Ties use the label. Misses are excluded from intervals. "
              "The joint dense inclusive match is primary. Other comparisons are registered secondary analyses."]
    table(lines,['Width','Time in ms and CI','Dense median and CI','Dense worst and CI','Output median and CI','Output worst and CI'],
          [(width,ci(configs[k]['cost_ci']),*[ci(configs[k][window][a],pct)
             for window in ['dense','output'] for a in ['median','worst']]) for k,width in zip(models,widths)])
    matches = out['match']
    identical = all(v['inclusive']==v['nonlinear'] for v in matches.values())
    if identical:
        lines += ['Both menus produced the same matches and intervals in every row.','']
    for panel in (['inclusive'] if identical else ['inclusive','nonlinear']):
        rows = []
        for window in ['dense','output']:
            for k,width in zip(models,widths):
                m = matches[window][panel][k]
                def text(z):
                    return name(z['winner'])+' · '+ci(z['ratio'],ratio)
                rows.append((window,width,*[text(z) for z in m.values()],words(z['misses'] for z in m.values()),
                             'yes' if m['joint'].get('close') else 'no'))
        table(lines,['Both menus' if identical else panel.title(),'Width','Median match and ratio','Worst match and ratio',
                     'Joint match and ratio','Misses in order','Joint near gap'],rows)
    lines += ['### What the clock measured','',
              f"At width {primary} decoding and interpolation took {num(timing[3])} ms of {num(timing[0])} ms. "
              "Native full-order solves return fields directly. Their decode column counts only extra interpolation. "
              "The stage medians are computed separately and need not sum to total time."]
    winners = set(models)
    for menus in matches.values():
        for panel in menus.values():
            for comp in panel.values():
                winners.update(z['winner'] for z in comp.values() if z['winner'])
    selected = sorted(winners,key=lambda k:configs[k]['ms'][0])
    table(lines,['Method','Total ms','Encode ms','Solve ms','Decode ms','Outliers'],
          [(name(k),*map(num,configs[k]['ms']),configs[k]['outliers']) for k in selected])
    rates = gates['match']['rates']
    physics = (f"Median early density slopes were {num(np.median(rates))} for the reference, "
               f"{num(primary_diag['rate'])} for the bank and {num(win_diag['rate'])} for its classical match. "
               f"Maximum bank drifts in mass, total energy and distribution norm were "
               f"{words(num(v) for v in primary_diag['drift'])}, respectively.")
    lines += ['### Density decay and conservation','',physics,'',
              'The slope fits the log absolute amplitude of the first prescribed density wave against time. '
              'It describes the initial transient. Each rate gap is the largest absolute discrepancy from the corresponding '
              'nonlinear reference. Drifts are fractions of the initial values. Flags apply the registered sign, '
              'rate and drift limits independently of the speed comparison.']
    def phy(k):
        d = diag[k]
        return (name(k),num(d['rate']),num(d['rate_gap']),*map(num,d['drift']),d['flags'])
    physics_rows = [('Reference',num(np.median(rates)),'—',*map(num,np.max([z['drift'] for z in test],0)),'—')]
    physics_rows += [phy(k) for k in selected+[min(linear_keys,key=lambda k:configs[k]['dense']['median'][0])]]
    table(lines,['Method','Median slope','Rate gap','Mass drift','Energy drift','Norm drift','Flags'],physics_rows)
    arms = ['real',f'w{primary}']
    keep = scale['accurate']
    def exponent(arm,stage):
        z = scale[arm]['stages'].get(stage)
        return ci(z) if z else '—'
    powers = (f"Both methods met {target} at {sum(keep)} of {len(keep)} scaling sizes. "
              f"The worst bank error over all sizes was {pct(max(scale[arms[1]]['worst']))}. "
              f"The total exponents were {exponent(arms[1],'total')} for the bank and "
              f"{exponent(arms[0],'total')} for the nonlinear real FFT. "
              f"The timed bank decode alone had exponent {exponent(arms[1],'decode')}.")
    lines += ['### Fixed-step scaling on accurate grids','',powers,'',
              f"On a separate allocation the first {len(raw['scale']['rows'])} cases returned "
              f"{raw['scale']['requested']} frames per request. Real FFT used {raw['scale']['menu'][0][-1]} steps and "
              f"the bank used {raw['scale']['menu'][1][-1]}. The bank computed every coefficient frame. "
              r"Fit $\log t=b+\alpha\log(N_x^2 N_v^2)$ across the common passing sizes, with the same sizes in every "
              "resample. The rate reflects the fixed solve and grid-dependent output together. These are finite-range "
              "fits. The linearized solver failed development accuracy, so no scaling fit was registered for it."]
    table(lines,['Grid','Points','Used','Path','Median','Worst','Above','Total ms','Encode ms','Solve ms','Decode ms','Outliers'],
          [(mesh(g),f"{scale['points'][i]:,}",'yes' if keep[i] else 'no',arm,pct(scale[arm]['median'][i]),
            pct(scale[arm]['worst'][i]),scale[arm]['over'][i],*map(num,scale[arm]['ms'][i]),scale[arm]['outliers'][i])
           for i,g in enumerate(scale['grids']) for arm in arms])
    table(lines,['Path','Total exponent','Encode exponent','Solve exponent','Decode exponent'],
          [(arm,*[exponent(arm,s) for s in r['stages']]) for arm in arms])
    lines += ['A native real FFT has no separate decode stage. The bank’s full-field output cost grows approximately '
              'in proportion to grid points. A fixed coefficient solve lowers the observed total exponent. '
              'The two jobs use different frame counts. All time comparisons stay within their own allocation.','',
              '<details>','<summary>All frozen matching configurations and physical checks</summary>']
    table(lines,['Method','Time ms','Dense median','Dense worst','Dense above','Output median','Output worst',
                 'Output above','Slope','Rate gap','Mass drift','Energy drift','Norm drift','Flags','Outliers'],
          [(name(k),num(z['ms'][0]),*[value for win in ['dense','output']
             for value in [pct(z[win]['median'][0]),pct(z[win]['worst'][0]),z[win]['over']]],
             *phy(k)[1:],z['outliers']) for k,z in sorted(configs.items(),key=lambda item:item[1]['ms'][0])])
    lines += ['</details>','','### Verification, amendments and accounting','']
    def count(kind):
        return sum(panel['checks'][kind]['count'] for panel in gates.values())
    audit = (f"Independent V2 replay reproduced {count('real'):,} comparisons, rejected all "
             f"{count('swap'):,} case swaps and {count('shift'):,} time shifts, and reproduced "
             f"{stats['match']:,} selections and {stats['scale']:,} slope calculations including resamples. "
             f"The largest scaled discrepancy was {num(max(z['checks']['real']['max_gap'] for z in gates.values()))}.")
    lines += [audit,'',
              "Independent code rebuilt network values and linearized fields, interpolated them separately and checked "
              "direct physical samples. Orthogonal projection and the remaining reference norm allow full-field scoring "
              "without keeping each dense array. Spatial block reductions check every measured score. Full-order "
              "controls also check signed density to detect wrong pairings even for a reference copy with zero error."]
    table(lines,['Panel','Comparisons','Largest gap','Swaps rejected','Shifts rejected'],
          [(f"[{k}](v2/checks/{k}.json)",z['checks']['real']['count'],num(z['checks']['real']['max_gap']),
            z['checks']['swap']['failed'],z['checks']['shift']['failed']) for k,z in gates.items()])
    failure = (f"V2-A1 excluded job {failed[0]['job']} in full after GPU allocation failures. Job {r['job_id']} "
               "repeated the entire menu after moving the scoring reference off device during timing and changing the "
               "allocator settings. V2-A2 corrected the offline checker. Direct downsampling had discarded high "
               "frequencies, so the checker now upsamples to a common lattice and takes the requested nodes. "
               "The original Gram check failed and the corrected replay passed at the original tolerance. "
               "No solver, cohort, target or match rule changed.")
    lines += [failure,'',
              'The following [partial log values](v2/checks/rejected.json) are **invalid and excluded**. '
              'The stopped job never produced a complete result or a matched ratio. No timings were pooled with its replacement.']
    table(lines,['Job','Case','Invalid partial method','Invalid printed ms','Invalid printed peak'],
          [(j['job'],z['case'],name(z['key']),num(z['ms'][0]),pct(z['peak'])) for j in failed for z in j['partial']])
    lines += [account,'',
              f"All V2 jobs used the Tufts gpu partition, JAX backend {r['jax_backend']}, {r['dtype']} and "
              f"{r['precision']} matmul precision. The original configuration, source, seed records, repetition arrays, "
              "logs and checksums are in the linked folders. The rejected attempt has no final JSON. "
              "The velocity network uses the next seed after the spatial network. "
              "The following seeds apply throughout V2.",
              '',words(f'{k} {v}' for k,v in r['seeds'].items())+'.']
    def jobrow(j):
        a = j['attempt']
        path = 'v2/runs/'+a+'/'
        label = j.get('panel','match excluded')
        if 'panel' in j:
            path += 'output/result.json'
        return (f"[{label}]({path})",j['job'],j['gpu'],j['seconds'],j['commit'][:12])
    table(lines,['Panel','Job','GPU','Seconds','Commit'],[jobrow(j) for j in jobs])
    lines += ['[Complete paired fits and selection frequencies](v2/checks/fits.json) · '
              '[Independent bootstrap replay](v2/checks/replay.json) · [Checkpoint](v2/runs/v2t/output/weights.npz)','']
    old = docs['REPORT.md'].splitlines()
    intro = ['# When does the ordered bank beat classical Vlasov–Poisson solvers?','',
             'These are final results for two registered families. The nonlinear study comes first. '
             'The original weak-wave study follows with its off-lattice failure and interpretation corrected.','']
    old = ['#'+z if z.startswith('##') and z!='## Glossary' else z for z in old[2:]]
    glossary = ['- **Cold beams and linearization.** Narrow velocity populations move in opposite directions. '
                'Linearization drops the product of the perturbation and its own electric field. The full solver retains it.',
                '- **Order, projection and Gram check.** Order per axis counts shifted integration nodes. Projection '
                'keeps the part represented in a chosen span. A Gram check compares pairwise inner products of the basis.',
                '- **Real FFT, path and grid.** Real uses Fourier transforms specialized to real input. Each grid label '
                'gives the spatial side and the velocity side. Points count all space and velocity combinations. '
                'Used identifies grids included in both scaling fits.',
                '- **Joint near gap and misses in order.** A near match has at least one error margin within the '
                'observed refinement diagnostic. Misses are shown in median, worst, joint order. Joint requires both thresholds.',
                '- **Slope.** In the nonlinear study, the slope tracks early logarithmic change in density amplitude. '
                'The weak-wave study fits a damped sinusoid over a longer interval.','']
    docs['REPORT.md'] = '\n'.join(intro+lines+['## V1 · Effectively linear Landau waves','']+old+glossary).replace('~~~',chr(96)*3)
    note = ['### Nonlinear Vlasov–Poisson on Tufts','',account,'',
            words(j['attempt']+' '+j['job'] for j in jobs)+'.','',screen,'',headline,'',secondary,'',bound,'',
            physics,'',powers,'',audit,'',failure,'',scope,'',
            '[Registration](DESIGN-v2.md) · [Combined report](REPORT.md)','','']
    docs['LAB-LOG-ENTRY.md'] = '\n'.join(note)+docs['LAB-LOG-ENTRY.md']
    return docs
