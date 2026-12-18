"""Combine nonlinear and linear-regime evidence into one report and lab entry."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('v2')


def load(key):
    return json.loads((BASE/'checks'/f'{key}.json').read_text())


def archive():
    panels = {k:load(k) for k in ['pilot','train','ref','scale','match','validate','a3']}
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
    a3 = load('a3fits')
    assert gates['validate']['qualified']
    total_v2 = sum(j['seconds'] for j in jobs)
    extra_seconds = sum(j['seconds'] for j in jobs if j.get('panel') in ('a3','validate'))
    account = (f"V2 used {len(jobs)} Tufts jobs and {total_v2:,} GPU-seconds ({num(total_v2/3600)} GPU-hours), "
               f"including the excluded attempt. V2-A3 used {extra_seconds:,} GPU-seconds "
               f"({num(extra_seconds/3600)} GPU-hours) of that total. Across both studies the lane used {len(jobs)+len(old_jobs)} jobs "
               f"and {num((total_v2+sum(j['seconds'] for j in old_jobs))/3600)} GPU-hours.")
    target = pct(fit['target'])
    best = [min(z['peaks'][k] for k in z['output_linear']) for z in pilot]
    bestoutput = [min(z['output_linear'].values()) for z in pilot]
    linear_keys = [k for k in configs if k.startswith(('linear_','fourth_'))]
    linear_err = min(configs[k]['dense']['median'][0] for k in linear_keys)
    grid = next(g for g in raw['pilot']['ladder'] if f'g{g[0]}v{g[1]}' in gates['pilot']['passing'])
    assert len(best)==2
    passing = [k for k,z in configs.items() if k.startswith(('real_','fft_','fd_'))
               and z['dense']['over']==0]
    def size(k):
        _,x,v,_ = k.split('_')
        return (int(x)*int(v))**2
    first = min(passing,key=lambda k:(size(k),configs[k]['ms'][0]))
    cut = gates['pilot']['band_start']
    require = gates['pilot']['required_side']
    factor = gates['pilot']['required_linear_factor']
    screen = (f"The best linearized solver missed the {target} target by factors of "
              f"{num(best[0]/fit['target'])} and {num(best[1]/fit['target'])} on the two development cases, "
              f"above the required factor of {factor}. "
              f"The smallest passing grid in the nonlinear pilot was {mesh(grid)}, or {(grid[0]*grid[1])**2:,} points. "
              f"The wider, pre-registered test menu also included smaller grids. Its smallest passing nonlinear "
              f"grid was {name(first)} ({size(first):,} points), with {pct(configs[first]['dense']['worst'][0])} "
              f"worst dense error. That satisfies {target} but misses the bank’s error. "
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
    headline = (f"**Registered V2. {status} in the weakly nonlinear beam test.** At width {primary}, the bank returned "
                f"{r['frames']} full distributions with {size(key):,} points each in {num(timing[0])} ms. "
                f"Dense-time peak error was {pct(cell['dense']['median'][0])} median and "
                f"{pct(cell['dense']['worst'][0])} worst. The fastest classical method matching both, "
                f"the nonlinear real FFT solver on {mesh(winner.split('_')[1:3])} with {winner.split('_')[3]} steps, "
                f"took {num(result['ms'])} ms. Classical time divided by bank time was "
                f"**{ci(result['ratio'],ratio)}**.")
    other = out['match']['output']['inclusive'][key]['joint']
    secondary = (f"On the registered output subset the joint match was {name(other['winner'])}, giving "
                 f"**{ci(other['ratio'],ratio)}**. Output-time scoring reuses the dense trajectory timing and supplies no independent time measurement. "
                 f"The bank exceeded {target} on {cell['dense']['over']} of {len(test)} dense trajectories. "
                 f"Physics flags affected {primary_diag['flags']} bank and {win_diag['flags']} matching classical trajectories.")
    bound = (f"The registered classical match reached {pct(result['median'])} median and {pct(result['worst'])} worst. "
             f"The tighter matching margin was {pct(min(cell['dense'][a][0]-result[a] for a in ['median','worst']))}. "
             f"The largest combined refinement diagnostic was {pct(out['refgap'])}. "
             + ('This match lies inside that diagnostic.' if result['close'] else 'The margin exceeds that diagnostic.')
             + ' The selection is relative to the discrete reference. Refinement gaps do not bound continuum error.')
    if winner.split('_')[1:]==key.split('_')[1:]:
        bound += ' The selected configuration shares the reference grid and step count.'
    scope = (f"This is a **short, weakly nonlinear cold-beam transient**. It runs to $T={r['T']}$, "
             f"about {100*r['T']/(2*np.pi):.0f}% of a plasma period, with no trapping or saturation. The parameter "
             rf"box is narrow, $a\in[{r['box'][0][0]:.3f},{r['box'][1][0]:.3f})$ and "
             rf"$k\in[{r['box'][0][1]:.2f},{r['box'][1][1]:.2f})$. The bank learned spatial functions from snapshots. "
             f"The {len(r['modes'])} prescribed initial waves enter through the family, cold projection and diagnostics. "
             "Generalization to broadband excitations, long-time dynamics and recovery of training costs remain open.")
    medians = [configs[k]['dense']['median'][0] for k in models]
    width_note = (f"**Width was effectively inert here.** Widths {min(widths)}–{max(widths)} gave "
                  f"{100*min(medians):.4f}–{100*max(medians):.4f}% median dense error. The learned axis factors and joint "
                  "spatial compression set the error floor. Projecting the held-out fields onto that full product "
                  f"space before truncating the bank gives {pct(a3['projection_median'])} median peak error. "
                  f"The largest training reconstruction error was {100*training['max_error']:.3f}%.")
    brief,extension,explanation = describe_a3(gates,raw,a3,key,models,formats)
    lines = ['## V2 · A weakly nonlinear cold-beam transient','',headline,'',brief,'',secondary,'',bound,'',scope,'',width_note,'',screen,'',
             '### How the regime qualified','',
             f"[Registration and amendments](DESIGN-v2.md) · [coordinator follow-up](BRIEF-v2.md) · "
             f"[replay instructions](README.md). The family uses equal cold populations with velocity spread "
             f"{num(r['sigma'])}. The perturbation amplitude ranges from {num(r['box'][0][0])} to "
             f"{num(r['box'][1][0])} per wave. The classical pilot fixed the regime before learning or timing.",
             '', r'Each error is the peak of $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ over the specified times. '
             'The two bands below measure the signal outside smaller spatial or velocity Fourier spaces. '
             rf'The thresholds $|j_x|\geq {cut[0]}$ and $|j_u|\geq {cut[1]}$ require spatial and velocity sides of at least '
             rf'{2*cut[0]} and {2*cut[1]}, respectively. This implies at least {(4*cut[0]*cut[1])**2:,} points, '
             rf'above the registered {require}-per-axis threshold of {require**4:,} points. '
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
              f"We took medians over {r['reps']} repetitions and then over cases. Intervals cover "
              f"{pct(fit['confidence'])} of the paired case bootstrap distribution, with {fit['bootstrap']:,} draws "
              f"at seed {fit['seed']}. Each draw repeats selection. Ties use the label. Misses are excluded from intervals. "
              "The joint dense inclusive match is primary. Other comparisons are registered secondary analyses. "
              "The same trained bank is used in every draw. The intervals capture case variability for this cohort "
              "and conditional menu selection. They exclude training variation, new hardware and changes of family."]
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
              f"The low total exponent comes from the fixed-cost coefficient solve. "
              f"Timed decoding alone scales with exponent {exponent(arms[1],'decode')}.")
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
    lines += ['</details>','',*extension,'### Verification, amendments and accounting','']
    def count(kind):
        return sum(panel['checks'][kind]['count'] for panel in gates.values())
    audit = (f"Independent V2 replay reproduced {count('real'):,} comparisons, rejected all "
             f"{count('swap'):,} case swaps and {count('shift'):,} time shifts, and reproduced "
             f"{stats['match']+a3['replay']:,} selections and {stats['scale']:,} slope calculations including resamples. "
             f"The largest scaled discrepancy was {num(max(z['checks']['real']['max_gap'] for z in gates.values()))}.")
    lines += [audit,'',
              "Independent code rebuilt network values and linearized fields, interpolated them separately and checked "
              "direct physical samples. Orthogonal projection and the remaining reference norm allow full-field scoring "
              "without keeping each dense array. Spatial block reductions check every measured score. Full-order "
              "controls also check signed density to detect wrong pairings even for a reference copy with zero error."]
    table(lines,['Panel','Comparisons','Largest gap','Swaps rejected','Shifts rejected'],
          [(f"[{k}](v2/checks/{k}.json)",z['checks']['real']['count'],num(z['checks']['real']['max_gap']),
            z['checks']['swap']['failed'],z['checks']['shift']['failed']) for k,z in gates.items()])
    failure = (f"V2-A1 excluded job {failed[0]['job']} in full after GPU memory allocation failures. Job {r['job_id']} "
               "repeated the entire menu after moving the scoring reference off device during timing and changing the "
               "allocator settings. V2-A2 corrected the offline checker. Direct downsampling had discarded high "
               "frequencies, so the checker now upsamples to a common lattice and takes the requested nodes. "
               "The original Gram check failed and the corrected replay passed at the original tolerance. "
               "A1 and A2 left the solver menu, cohort, target and match rule intact. A3 expands the menu after data review.")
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
    docs['v2/costs.svg'] = costs(configs,key,winner,scale,arms,name,num)
    lines[8:8] = ['![Registered V2 query costs and normalized scaling on accurate grids](v2/costs.svg)','']
    old = docs['REPORT.md'].splitlines()
    intro = ['# When does the ordered bank beat classical Vlasov–Poisson solvers?','',
             'These are final results for two registered families. Registered V2 comes first, followed by its post-data fairness check. '
             'The original weak-wave study follows with its off-lattice failure and interpretation corrected.','']
    old = ['#'+z if z.startswith('##') and z!='## Glossary' else z for z in old[2:]]
    glossary = ['- **Perturbation solver (delta).** The background is the known equilibrium distribution. '
                'The delta method evolves deviations from it, adding the background back at the output points. '
                'Zero padding expands the frequency array to evaluate the same waves on a finer lattice.',
                '- **Factor-space floor.** The smallest possible error using the entire learned product space, '
                'even if the coefficients are chosen with knowledge of the answer.',
                '- **Cold beams and linearization.** Narrow velocity populations move in opposite directions. '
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
    note = ['### V2 · Nonlinear Vlasov–Poisson on Tufts','',account,'',
            'Runs and checks are under §experiments/vlasov4d-large/v2/§ on the lane branch. '
            +words(j['attempt']+' '+j['job'] for j in jobs)+'.','',headline,'',brief,'',explanation,'',secondary,'',bound,'',screen,'',width_note,'',
            physics,'',powers,'',audit,'',failure,'',scope,'',
            '[Registration](DESIGN-v2.md) · [Combined report](REPORT.md)','','']
    docs['LAB-LOG-ENTRY.md'] = '\n'.join(note).replace('§',chr(96))+docs['LAB-LOG-ENTRY.md'].replace('### Large-grid','### V1 · Large-grid')
    return docs


def costs(cells,model,matched,scale,arms,name,num):
    """Two within-allocation plots, one absolute and one normalized."""
    ink,dull,rule = '#122f44','#4d6577','#dce5eb'
    colors = ['#7751ac','#2469ad','#148272']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 344" role="img">',
           '<title>Nonlinear query times by stage and relative growth across accurate grids</title>',
           '<rect width="1060" height="344" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="'+ink+'">']
    def text(x,y,s,size=14,color=ink,anchor='start',bold=False):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-weight="{weight}" '
                   f'font-size="{size}" fill="{color}">{s}</text>')
    def line(x,y,u,v,color=rule,width=1):
        svg.append(f'<line x1="{x:.2f}" x2="{u:.2f}" y1="{y:.2f}" y2="{v:.2f}" '
                   f'stroke="{color}" stroke-width="{width}"/>')
    def box(x,y,w,h,color):
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')
    text(22,34,'Dense trajectory at matched accuracy',21,bold=True)
    text(22,60,'Median time in milliseconds, including full-field output',15,dull)
    left,right = 28,472
    top = max(cells[k]['ms'][0] for k in [model,matched])
    end = 50*np.ceil(top/50)
    for step in np.arange(0,end+1,100):
        x = left+(right-left)*step/end
        line(x,102,x,259)
        text(x,281,str(int(step)),14,dull,'middle')
    for k,y in [(model,115),(matched,212)]:
        t = cells[k]['ms']
        x = left
        text(x,y-10,name(k),16,bold=True)
        for c,v in zip(colors,t[1:]):
            w = v*(right-left)/end
            box(x,y,w,33,c)
            x += w
        text(x+9,y+23,num(t[0])+' ms',16,bold=True)
    for x,c,stage in zip([22,159,275],colors,['Encode','Solve','Decode or interpolate']):
        box(x,309,13,13,c)
        text(x+21,321,stage,15)
    line(558,18,558,326)
    text(585,34,'Cost growth on accurate grids',21,bold=True)
    text(585,60,'Each solver starts at its own smallest-grid time',15,dull)
    mask = np.array(scale['accurate'])
    pts = np.array(scale['points'])[mask]/1e6
    lo,hi = pts.min(),pts.max()
    left,right = 645,1014
    x = left+(pts-lo)*(right-left)/(hi-lo)
    for ratio in [1.,1.5,2.,2.5]:
        y = 260-(ratio-1)*108
        line(left,y,right,y)
        text(left-10,y+5,f'{ratio:g}×',14,dull,'end')
    for arm,c,tag,pos in zip(arms,[colors[1],colors[2]],['Real FFT','Bank'],[615,765]):
        t = np.array(scale[arm]['ms'])[mask,0]
        y = 260-(t/t[0]-1)*108
        for i in range(1,len(x)):
            line(x[i-1],y[i-1],x[i],y[i],c,2.7)
        for u,v in zip(x,y):
            svg.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="4.4" fill="{c}"/>')
        line(pos,316,pos+22,316,c,3)
        text(pos+29,321,tag,15)
    text(left,283,num(lo),14,dull,'middle')
    text(right,283,num(hi),14,dull,'middle')
    text((left+right)/2,283,'Grid points in millions',14,dull,'middle')
    return '\n'.join(svg+['</g>','</svg>',''])


def describe_a3(gates,raw,a3,key,models,formats):
    num,pct,ratio,ci,name,table = formats
    run = raw['a3']
    q = gates['validate']
    fit = a3['match']
    cells,diagnostics = fit['cells'],fit['diagnostics']
    menus = fit['match']
    new = [k for k in cells if k.startswith('delta_')]
    def joint(menu,window='dense'):
        return menus[window][menu][key]['joint']
    win = joint('inclusive')
    old = joint('original')
    best_delta = joint('delta')
    winner = win['winner']
    assert winner and win['ratio'][1] is not None
    outcome = ('The bank remained faster.' if win['ratio'][1]>1 else
               'The bank was slower.' if win['ratio'][2]<1 else
               'The interval does not establish a speed advantage.')
    # These scenarios are supplied by the coordinator, separate from the timing archive.
    estimate = json.loads(Path('coordination/a3-estimates.json').read_text())
    example = estimate['candidate']
    _,nx,nv,steps = example.split('_')
    output_x,output_v = run['reference']
    smaller = sorted(int(k.split('_')[2]) for k in new
                     if k.startswith(f'delta_{nx}_') and k.endswith('_'+steps)
                     and int(k.split('_')[2])<output_v)
    qualifying = [v for v in smaller if all(
        cells[f'delta_{nx}_{v}_{steps}']['dense'][metric][0]<=cells[key]['dense'][metric][0]
        for metric in ('median','worst'))]
    missed = max(v for v in smaller if v<min(qualifying))
    error = cells[f'delta_{nx}_{missed}_{steps}']['dense']['median'][0]
    target = cells[key]['dense']['median'][0]
    assert error>target and int(nv) in qualifying
    def scientific(x):
        mantissa,exponent = f'{x:.2e}'.split('e')
        return rf'${mantissa}\times 10^{{{int(exponent)}}}$'
    def span(pair):
        return '–'.join(map(str,pair))
    bank_ms = cells[key]['ms'][0]
    fast = estimate['efficient_total_ms']
    limit = estimate['memory_bandwidth_limit_total_ms']
    estimates = (
        "**Coordinator estimates · unmeasured.** "
        f"The coordinator attributes roughly {span(estimate['extra_velocity_interpolation_ms'])} ms of extra time per trajectory "
        f"to velocity interpolation, about {estimate['approx_interpolation_cost_factor']}× the cost they consider necessary. "
        f"Reducing that stage to {span(estimate['efficient_velocity_interpolation_ms'])} ms would make "
        f"{nx}×{nv} the projected best perturbation grid at about {span(fast)} ms, giving a bank speedup of "
        f"roughly {fast[0]/bank_ms:.1f}–{fast[1]/bank_ms:.1f}×. The coordinator projects about {limit} ms "
        f"({limit/bank_ms:.1f}×) only if all leading-axis FFTs reach the memory-bandwidth limit. "
        "That optimization would benefit the full-distribution solver equally. "
        "These scenarios are excluded from the measured ratios and bootstrap intervals.")
    draws = sum(win['frequencies'].values())
    share = sum(v for k,v in win['frequencies'].items() if k.startswith('delta_'))/draws
    assert winner==old['winner'] and best_delta['winner']
    brief = (f"**POST-DATA V2-A3.** The expanded menu gave **{ci(win['ratio'],ratio)}** for the dense joint match. "
             f"{outcome} The full-distribution solver ({name(winner)}) retained first place at {win['ms']:.2f} ms. "
             f"The cheapest qualifying perturbation solver ({name(best_delta['winner'])}) took "
             f"{best_delta['ms']:.2f} ms. The two were effectively tied. The perturbation solver won "
             f"{pct(share)} of paired bootstrap draws. The retimed bank took {num(cells[key]['ms'][0])} ms. "
             f"The output subset gave {ci(joint('inclusive','output')['ratio'],ratio)} using the same dense timing."
             "\n\nThe initial perturbation "
             r"$g(0)=a\,\mathrm{wave}(z)\,F$ retains the narrow velocity profile of the beams. "
             rf"The beam width $\sigma={run['sigma']}$ is close to the velocity spacing of about "
             f"{estimate['approx_velocity_spacing']}. At $N_x={nx}$ and $N_v={missed}$, the median dense error "
             f"was {scientific(error)}, above the bank’s matching threshold of {scientific(target)}. "
             f"The smallest grids meeting both error thresholds used {qualifying[0]} and {qualifying[1]} points per velocity axis. "
             f"Moving from {output_v} to {nv} cuts the solve’s grid-point count by only "
             f"{1-(int(nv)/output_v)**2:.0%}. In this implementation, interpolation cost more time than the solve saved. "
             "The expanded menu left the winner unchanged within the new allocation. The change in the headline ratio reflects retiming.")
    lines = ['### V2-A3 · POST-DATA check of the classical background treatment','',
             'The registered nonlinear methods carried the full distribution to the output lattice. '
             r'The bank added the analytic equilibrium $F$ at the output points. The additional solver evolves '
             r'$g=f-F$ and retains nonlinear feedback from the field generated by $g$. Each electric kick shifts '
             r'$g$ spectrally and adds the analytic difference $F(w+hE)-F(w)$. The final spatial transform is shared '
             r'with the drift. Both axes of each enlarged coordinate pair use FFT zero padding with split Nyquist '
             r'modes. The timer includes inverse transforms, interpolation and adding $F$ on the output grid.','',
             f"The A100 validation job {q['job']['job']} preceded timing. On {mesh(raw['validate']['validation_grid'])}, "
             f"the largest relative difference from full-distribution evolution was {pct(max(z['fine'] for z in q['cases']))}. "
             f"Both methods passed the physics checks. The independent interpolation comparison used "
             f"{mesh(raw['validate']['interpolation_grid'])} to {mesh(run['reference'])}."]
    table(lines,['Pilot','Fine discrepancy','Padding gap','Full slope','Delta slope','Slope gap',
                 'Delta mass drift','Delta energy drift','Delta norm drift'],
          [(i,pct(z['fine']),num(z['pad']),*map(num,z['rates']),num(z['rate_gap']),*map(num,z['drift'][1]))
           for i,z in enumerate(q['cases'])])
    lines += [f"We retimed all {len(cells)-len(new)} original configurations and {len(new)} new candidates "
              f"on one {run['gpu']} in job {run['job_id']}. The same cases, weights, output grid, score windows, "
              f"repetition protocol and {a3['bootstrap']:,} paired resamples apply. We had already seen these cases. "
              "The comparison is a sensitivity analysis. No timing from the registered allocation enters these ratios.",
              '', f"Within this job, restricting the menu to the original methods gave {name(old['winner'])} "
              f"at {num(old['ms'])} ms and a dense joint ratio of {ci(old['ratio'],ratio)}. "
              + (f"The cheapest qualifying perturbation method was {name(best_delta['winner'])} at "
                 f"{num(best_delta['ms'])} ms, with a ratio of {ci(best_delta['ratio'],ratio)}."
                 if best_delta['winner'] else 'No perturbation method met both dense thresholds.')]
    if win['close']:
        lines += ['', f"The amended joint match is within the observed {pct(fit['refgap'])} refinement "
                  "diagnostic on at least one threshold. The ranking is conditional on the discrete reference."]
    else:
        lines += ['', f"The amended joint match clears both error thresholds by more than the largest "
                  f"observed refinement diagnostic ({pct(fit['refgap'])})."]
    table(lines,['Window','Menu','Rule','Fastest match','Time ms','Median','Worst','Ratio and CI','Misses'],
          [(window,menu,rule,name(z['winner']),num(z['ms']) if z['winner'] else '—',
            pct(z['median']) if z['winner'] else '—',pct(z['worst']) if z['winner'] else '—',
            ci(z['ratio'],ratio),z['misses'])
           for window,panels in menus.items() for menu,bank in panels.items()
           for rule,z in bank[key].items()])
    leader = win['frequencies']
    lines += ['', 'The fastest method can change across case resamples. The counts below use the expanded '
              'menu and include reselection in each draw. They measure sensitivity to the cases, with the '
              'recorded timings fixed. Small time differences alone give weak evidence of a general ordering.']
    table(lines,['Dense joint winner','Draws','Share of matched draws'],
          [(name(k),value,pct(value/sum(leader.values()))) for k,value in leader.items()])
    focus = list(dict.fromkeys([key,winner,old['winner'],best_delta['winner'],*leader.keys()]))
    def phys(k):
        d = diagnostics[k]
        return num(d['rate']),num(d['rate_gap']),*map(num,d['drift']),d['flags']
    lines += [f"For {name(key)}, inclusive admits the entire expanded menu. Nonlinear drops the linearized entries. "
              "Original restricts selection to the retimed registered configurations. Delta restricts it to "
              "the new perturbation method. Every ratio uses the same retimed bank. The uncertainty intervals "
              "condition on the tested methods and observed cases."]
    table(lines,['Method','Total ms','Encode ms','Solve ms','Decode ms','Median slope','Rate gap',
                 'Mass drift','Energy drift','Norm drift','Flags'],
          [(name(k),*map(num,cells[k]['ms']),*phys(k)) for k in focus if k])
    lines += ['#### How much of the error came from the background?','',
              r'The background column measures $\|I F_{\rm coarse}-F_{\rm output}\|_2/\|g(0)\|_2$, '
              'taking the median across the same initial conditions. The other columns are measured trajectory '
              'errors or times from the new job. The background term alone is diagnostic. It cannot be subtracted '
              'from the full error norm. The two methods also differ in their velocity kick and interpolation cost.']
    # Hold the space grid, step count and velocity size fixed in each comparison.
    def comparison(m):
        oldkey = next(k for k in (f'real_80_{m}_8',f'fft_80_{m}_8') if k in cells)
        newkey = f'delta_80_{m}_8'
        def metrics(k):
            c = cells[k]
            return num(c['ms'][0]),pct(c['dense']['median'][0]),pct(c['dense']['worst'][0])
        return name(oldkey),pct(np.median(a3['background'][str(m)])),*metrics(oldkey),name(newkey),*metrics(newkey)
    table(lines,['Full method','Background only','Full ms','Full median','Full worst','Delta method',
                 'Delta ms','Delta median','Delta worst'],[comparison(m) for m in [112,120,128]])
    candidates = [k for k in new if all(cells[k]['dense'][metric][0]<=cells[key]['dense'][metric][0]
                   for metric in ['median','worst'])]
    if candidates:
        minv = min(int(k.split('_')[2]) for k in candidates)
        low = min((k for k in candidates if int(k.split('_')[2])==minv), key=lambda k:cells[k]['ms'][0])
        lines += [f"The smallest velocity side in a qualifying delta configuration was {minv}. "
                  f"At that side {name(low)} took {num(cells[low]['ms'][0])} ms including "
                  f"{num(cells[low]['ms'][3])} ms to reconstruct the output. This grid limit applies only to the "
                  "tested delta configurations under the dense joint rule."]
    native = cells[f'delta_{nx}_{output_v}_{steps}']['ms']
    coarse = cells[example]['ms']
    measured = (f"**Measured.** At $N_x={nx}$, reducing $N_v$ from {output_v} to {nv} cut the perturbation "
                f"solve from {native[2]:.2f} to {coarse[2]:.2f} ms. Decode time rose from {native[3]:.2f} to "
                f"{coarse[3]:.2f} ms. The complete trajectory took {coarse[0]:.2f} ms on the smaller grid. "
                f"The [decoder](v2/delta.py) pads velocity after spatial interpolation, so it processes the full "
                f"${output_x}^2$ spatial grid and performs two transposes and one concatenation per frame.")
    explanation = measured+'\n\n'+estimates
    lines += ['', '#### Why the smaller velocity grid was slower','',explanation,'',
              "The stage boundary moves with the implementation. The full solver finishes drift in "
              "the solve stage. Delta passes the spatial spectrum to its decoder, which finishes that drift "
              "while interpolating. The total includes all work in both cases.", '',
              '<details>','<summary>Post-data matches across bank widths and every added solver</summary>']
    table(lines,['Window','Method','Median joint limit','Worst joint limit','Winner','Joint ratio and CI','Misses'],
          [(window,name(k),pct(cells[k][window]['median'][0]),pct(cells[k][window]['worst'][0]),
            name(panels['inclusive'][k]['joint']['winner']),ci(panels['inclusive'][k]['joint']['ratio'],ratio),
            panels['inclusive'][k]['joint']['misses']) for window,panels in menus.items() for k in models])
    table(lines,['Method','Time ms','Dense median','Dense worst','Output median','Output worst','Slope','Rate gap',
                 'Mass drift','Energy drift','Norm drift','Flags','Outliers'],
          [(name(k),num(cells[k]['ms'][0]),*[pct(cells[k][window][u][0]) for window in ['dense','output']
             for u in ['median','worst']],*phys(k),cells[k]['outliers']) for k in sorted(new,key=lambda k:cells[k]['ms'][0])])
    lines += ['</details>','',f"Independent replay reproduced {a3['replay']:,} paired selections including "
              "resamples. [All post-data fits](v2/checks/a3fits.json) · [Validation](v2/checks/validate.json) · "
              "[Timing checks](v2/checks/a3.json) · [Coordinator V2 check](coordination/verify-v2/) · "
              "[Coordinator A3 check](coordination/verify-a3/) · [Coordinator estimates](coordination/a3-estimates.json).",'']
    return brief,lines,explanation
