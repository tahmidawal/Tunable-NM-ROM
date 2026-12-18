"""Derive both closeout documents from verified fits and saved training and trial bases."""
from pathlib import Path
import json
import argparse
from figure import chart
from sections import correction,diagnosis,timing,component_costs,width_summary,criteria,match_summary,artifacts,tests_summary
from sections import BANK,trial_spaces,untested


def pct(x):
    return f'{100*x:.5g}%'


def vector(xs,fmt=pct):
    return ', '.join(map(fmt,xs))


def interval(x,bounds):
    if x is None: return 'unmatched'
    return f'{x:.4f} [{bounds[0]:.4f}, {bounds[1]:.4f}]'


def table(header,rows):
    def line(v):
        return '| '+' | '.join(map(str,v))+' |'
    return '\n'.join([line(header),line(['---']*len(header)),*map(line,rows)])


def render(f):
    c=f['config']
    widths=c['widths']
    w=vector(widths,str)
    dev=f['choice']['development']
    win=f['choice']['winner']
    jobs=list(f['jobs'].values())
    old=f['old']
    articles=[]
    write=articles.append
    findings=[]
    for method,levels in f['floors'].items():
        a=levels[-1]
        status='passed' if a['repaired'] else 'failed'
        tag='' if a['converged'] else ' (descriptive, time check failed)'
        findings.append(f"{method} with the training POD bank {status} the registered width criterion. At widths {w} its medians were "
                        f"{vector(a['median'])} and the width slope was {interval(a['slope'],a['ci'])}{tag}.")
    headline=' '.join(findings)
    result,method_note,cosine_note,caption,cosine_table=trial_spaces(f,table)
    skipped=untested(f)
    reason,numerics,test_effect,band_note,contrast=diagnosis(f,pct,interval,table)
    withdrawn=correction(f)
    ratios=match_summary(f,pct)+" "+timing(f,vector)
    write('# How the span width affects double shear rollouts')
    write(f"These [registered comparisons](DESIGN.md) use {c['cases']} previously published evaluation cases. "
          "Results are final for this training set, Fourier band, horizon and timing menu.")
    write(result)
    write(headline)
    changes=width_summary(f,pct)
    write(changes)
    write(reason)
    write(ratios)
    write("![Held-out rollout error and best projection for the v3 learned and training POD banks](widths.svg)")
    write(f"Development chose the training POD bank and {win['test']} tests. "
          f"The absolute target was {pct(c['target'])}. "
          f"At the widest setting GAL reached {pct(f['floors']['GAL'][-1]['median'][-1])} "
          f"and LSPG reached {pct(f['floors']['LSPG'][-1]['median'][-1])}.")
    write("## How the training POD bank changes the trial space")
    write(method_note)
    write(caption)
    write(cosine_table)
    write(cosine_note)
    write("## What changes with width on development cases")
    write(f"Training used seed {c['train_seed']} and network seed {c['net_seed']}. "
          f"Selection used {c['dev_count']} separate cases from seed {c['dev_seed']}. "
          f"Lists follow widths {w}. Each score is the largest velocity distance across {c['outputs']} "
          f"evolved frames through $T={c['T']}$, divided by the initial reference norm.")
    write(r"At each frame the squared error splits into the squared best projection error and the squared drift from "
          r"those coefficients, all at the recovered translation. The two components can peak at different times.")
    write(table(['Bank','Best projection','Leading column omitted'],
                [[BANK[b],vector(d['projection']['median']),vector(d['omit']['median'])] for b,d in dev.items()]))
    write(f"The original learned bank uses the v3 training objective. The training POD bank uses the same "
          f"{c['train_count']} training trajectories and a newly initialized, frozen SiLU network. "
          "Only the output weights are fitted, with the high-frequency penalty removed. "
          f"Active tests cover at least {pct(c['energy'])} of each column. Full tests include the entire retained band.")
    write(f"The training POD calculation retained {f['training']['rank']} feature directions. The energy threshold was fixed, so the actual number of tests changed with the bank. The table gives nominal real test counts, compressed LSPG row counts, and the relative discrepancy between the training POD interaction tensor and its denser check.")
    write(tests_summary(f,table))
    write(f"Production uses {c['mesh_steps']} steps at tolerance {c['prod']:g}. Both tight development panels use {c['steps'][-1]} steps at {c['tight']:g}. The registered held-out floor checks use their own step ladders below.")
    write(table(['Bank','Tests','GAL production','LSPG production','GAL tight','LSPG tight','Preferred','Geometric mean'],
        [[BANK[v['bank']],v['test'],*[vector(dev[v['bank']][v['test']]['rollout'][k]['median']) for k in
            ('GAL80','LSPG80','GAL640','LSPG640')], 'ineligible' if not v['eligible'] else str(v['preferred']),pct(v['score'])]
         for v in f['choice']['candidates']]))
    write('Preference required stable adjacent medians and improvement at the widest setting in all panels. '
          'The geometric mean breaks ties within the best available group. The [frozen decision](checks/decision.json) '
          'includes the complete development record.')
    write('### Accumulation and testing')
    write(withdrawn)
    write(table(['Bank','Tests','Width','First drift','Peak drift','Tail share','Restart drift','Power'],
          [[BANK[bank],test,r,pct(d['early'][i]),pct(d['peak'][i]),pct(d['tail'][i]),pct(d['reset'][i]),f"{d['power'][i]:.3g}"]
           for bank in dev for test in ('active','full') for d in [dev[bank][test]] for i,r in enumerate(widths)]))
    a=dev['original']['active']
    write(f"At width {widths[-1]}, restarting the original GAL from each projected frame changed median peak "
          f"coefficient drift from {pct(a['peak'][-1])} to {pct(a['reset'][-1])}, a ratio of {a['gain'][-1]:.3g}. "
          f"The tail above width {widths[0]} held {pct(a['tail'][-1])} of its error energy at peak drift. "
          "Restarting requires reference information and serves only as a control.")
    write('### Numerical alternatives')
    write(table(['Width','Gram','Mass','Jacobian','Rescaled mass','Dense residual','Dense Jacobian','Coarse residual','Coarse Jacobian'],
                [[r,*[f"{a[k][i]:.5g}" for k in ('gram','mass','jac','bad')],
                  *[f"{v:.3g}" for k in ('dense','coarse') for v in a[k][i]]] for i,r in enumerate(widths)]))
    write("Condition numbers and relative quadrature discrepancies are maxima over projected states and cases. "
          "The deliberately rescaled mass column shows the smallest condition number across cases. "
          "The dense rule checks the original product rule. Coarse integration is an aliasing control.")
    s=dev['original']['sensitivity']
    write(table(['Width','Time','Coarse time','Solver','Loose solver','Test change'],
                [[r,*[pct(s[k][i]) for k in ('time','coarse','solver','loose','test')]] for i,r in enumerate(widths)]))
    write(f"Entries are medians of maximum trajectory distances for original GAL. Time compares {c['steps'][-2]} "
          f"against {c['steps'][-1]} tight steps. Coarse time starts at {c['steps'][0]}. Solver tightens the final solve "
          f"from {c['tight']:g} to {c['tighter']:g}. Loose solver compares {c['loose']:g} against {c['tight']:g} "
          f"at {c['mesh_steps']} steps. Test change switches to full tests at the fine step.")
    write(numerics)
    write(test_effect)
    write(skipped)
    write(band_note)
    write(contrast)
    write('## Width floors on the sealed cohort')
    write(criteria(f,pct))
    write(f"Evaluation used seed {c['seed']}, output side {c['output']}, reference side {c['ref_grid']} "
          f"and {c['reference']} reference steps. Intervals at {pct(f['criteria']['confidence'])} confidence use paired case resampling with {c['bootstrap']} "
          f"draws and seed {c['boot_seed']}. Width slopes regress log medians on log width.")
    write(table(['Method','Published v3 medians','Published v3 slope','Training POD medians','Training POD slope'],
                [[m,vector(old[m]['median']),interval(old[m]['rate'],old[m]['ci']),vector(a['median']),
                  interval(a['slope'],a['ci'])+('' if a['converged'] else ' descriptive')]
                 for m,levels in f['floors'].items() for a in [levels[-1]]]))
    write('The published LSPG baseline uses the post-data refinement in [v3](../conv-ns2d/REPORT.md). '
          f"Original median projections were {vector(old['projection']['median'])}.")
    write(table(['Method','Steps','Width','Cases','Projection','Median [interval]','Maximum','Outliers','Change','Distance','Solver','Status'],
        [[m,a['steps'],r,a['cases'],pct(a['projection']['median'][i]),
          f"{pct(a['median'][i])} [{pct(a['median_ci'][0][i])}, {pct(a['median_ci'][1][i])}]",
          pct(a['worst'][i]),a['outliers'][i],*[pct(x[i]) for x in a['checks']],
          'resolved' if max(x[i] for x in a['checks'])<c['floor'] else 'provisional, time gate']
         for m,levels in f['floors'].items() for a in levels for i,r in enumerate(widths)]))
    write(f"Time resolution requires the median error change, median state distance on halving the step, "
          f"and median audit distance each below {pct(c['floor'])} of the fine median. "
          f"Outliers above {c['outlier']} times the median stay in the comparison.")
    write('## Accuracy-matched queries')
    write(f"Published ratios use job {f['history']['match2']['job']}. The training POD model and all its comparators ran together in job {next(j['job'] for j in jobs if j['attempt'].startswith('match'))}.")
    write(f"Each GPU job measures the complete host query with {c['match_reps']} repetitions per case. "
          f"The model takes {c['mesh_steps']} steps. Classical steps {vector(c['match_steps'],str)} cross "
          f"strip PS sides {vector(c['match_grids'],str)}, square PS sides {vector(c['match_square'],str)} "
          f"and strip FD sides {vector(c['match_fd'],str)}. Each timed output supplies its own score. "
          "Only within-job ratios are meaningful. Intervals are conditional on finding a match and exclude retiming or retraining uncertainty. Each resample holds stability fixed and selects the fastest eligible median time again.")
    write(f"The largest change in a frame score across repetitions was {f['rep_gaps'][0]:.3g} in v3 and {f['rep_gaps'][1]:.3g} in the repeat. Both menus used the same random order from seed {c['timing_seed']}. The training POD model’s stage times are medians over repetitions and then cases. Separate medians need not sum to the total.")
    write(component_costs(f,table))
    for window,count in [('dense',c['outputs']),('outputs',c['outputs']//4)]:
        write(f'### Maximum over {count} evolved times')
        data=[]
        for label,panel in [(BANK['original'],old['match']),(BANK['refit'],f['match'])]:
            excluded=[n for n,v in panel['configurations'].items() if not v[window]['stable']]
            write(f"{label} excluded "+(', '.join(excluded) if excluded else 'no configurations')+'.')
            for r in widths:
                v=panel[window][str(r)]
                rec=panel['configurations'][v['model']]
                for metric in ('median','worst','joint'):
                    if metric not in v['choices']: continue
                    x=v['choices'][metric]
                    winner=x['winner']
                    ms=panel['configurations'][winner]['time']['median'][0]*1000 if winner else None
                    data.append([label,r,pct(rec[window]['median']),pct(rec[window]['worst']),rec[window]['outliers'],
                                 f"{rec['time']['median'][0]*1000:.2f}",metric,winner or 'none',
                                 f'{ms:.2f}' if ms else '—',interval(x['speedup'],x['ci']),x['unmatched']])
        write(table(['Bank','Width','Median','Maximum','Outliers','Model ms','Match','Winner','Winner ms','Ratio [interval]','Unmatched'],data))
    write('## Verification and limits')
    write(table(['Attempt','Job','GPU','Seconds','Commit','Scores','Worst gap','Swap','Shift'],
         [[j['attempt'],j['job'],j['gpu'].split(',')[0],j['seconds'],j['commit'][:12],g['compared'],f"{g['worst']:.3g}",
           *[f"{min(v[i] for v in g['controls'].values()):.3g}" for i in (0,1)]] for j in jobs for g in [j['gate']]]))
    verify=(f"Tufts jobs {vector([j['job'] for j in jobs],str)} used {f['hours']:.4f} GPU-hours "
            f"with {f['reserved']:g} hours reserved. Independent reconstruction checked "
            f"{sum(j['gate']['compared'] for j in jobs):,} scores. Swapped cases and shifted times each "
            f"exceeded {c['control']:g} discrepancy. Logs confirm `jax_backend=gpu`, double precision and highest matmul precision.")
    write(artifacts(f))
    write(verify+' Transfer hashes, terminal accounting and removal records are in [runs](runs). '
          'The [fitted JSON](checks/fits.json) retains the original and new comparisons, bootstrap winner counts and full configuration.')
    limits=('The experiment cannot isolate a single training loss term. It does not establish stability on longer horizons, '
            'other training seeds or flows without strip symmetry.')
    write(limits)
    write('## Glossary')
    write('- **Trial space, training POD and principal cosines.** The trial space contains every velocity field the bank can represent at a fixed alignment. Proper orthogonal decomposition orders directions by how much training data variation they capture. Principal cosines measure alignment between spaces. A smallest cosine close to unity means even their least aligned directions are close.')
    write('- **Bank, width, projection and drift.** The bank is an ordered list of velocity fields. Width counts fields used. Projection gives the closest representable reference at fixed translation. Drift measures how far the computed coefficients move from that best fit. Tail share isolates drift in the added columns. Power measures the nonlinear contribution to the rate of change of kinetic energy.')
    write('- **SiLU, GAL, LSPG, tests.** SiLU is the neural activation. Galerkin projects the equation onto trial directions. Least-squares Petrov–Galerkin minimizes the norm of the tested residual. Tests are Fourier directions used to measure equation errors. Production and tight refer to stopping tolerances.')
    write('- **Gram, mass, Jacobian.** These matrices measure column overlaps, the tested time derivative and the derivative of the midpoint equations. A large condition number indicates sensitivity to small errors. Quadrature samples products to form the reduced equations.')
    write("- **Features, coverage, compressed rows and tensor.** A feature is a function produced by the frozen network. Coverage is the fraction of a column’s squared norm represented by the tests. Test counts include both parities, although symmetry removes the even velocity equations. Compressed rows retain selected directions of the tested equations. The tensor tabulates pairwise interactions between columns.")
    write("- **Cases, production, audit, preferred.** A case fixes the shifts, disturbance and viscosity. Production uses the original timing tolerance. Tight and audit solves successively reduce that tolerance. Preferred marks banks meeting the development trend and improvement criteria. The geometric mean combines the median errors of their width and solver panels.")
    write("- **First and peak drift, restart and power.** First drift is measured at the first evolved frame. Peak drift is the largest over all evolved frames. Restart drift measures peak error in coefficients when each interval starts at the best projection. Power is the absolute contraction of the nonlinear term with the state, evaluated at projected snapshots.")
    write("- **Change, distance, solver and status.** These compare median errors, trajectories under time refinement, and trajectories under tighter solver tolerance. Status records whether each comparison was small enough. Time and solver controls deliberately stress these checks.")
    write("- **Project, evolve and decode.** These stages extract coefficients from the input, advance the reduced equations and return all grid velocities to host memory. An outlier is a case unusually large relative to its configuration’s median.")
    write('- **Floor, slope and interval.** The floor estimates remaining error after time refinement. Slope estimates the power of width in the error. Intervals span the central bootstrap estimates from resampling whole cases.')
    write('- **PS, FD, strip, match.** A pseudospectral solver uses Fourier modes. Finite differences use neighboring grid values. The strip is the repeating part of the square. A median or worst match must meet the corresponding error threshold. Joint requires both. The winner is the cheapest match. Ratios divide classical time by model time in milliseconds. Unmatched counts draws with no eligible winner.')
    write("- **Dense and sparse windows, winner notation.** Dense uses every evolved frame and sparse uses every fourth frame from the same timed output. A winner label lists the method, grid side and step count. A strip label denotes the periodic spectral solver on the repeating subdomain. Unprefixed PS uses the full square.")
    write('- **Attempt, job, commit, gap, swap and shift.** An attempt runs as a scheduler job from a specific code revision. Gap is the largest disagreement in independent scoring. Swap and shift are the smallest discrepancies among deliberately mismatched cases and times.')
    entry="\n\n".join(["## 2026-12-18",'### Double shear width study on exp/2026-12-18-ns2d-width',
        'Results under `experiments/ns2d-width/` from the Tufts `ns2d-width` namespace. '+verify,
        result,method_note,cosine_note,
        f"Development selected the training POD bank and {win['test']} tests. "+headline,changes,reason,skipped,ratios,withdrawn,limits])
    return {'widths.svg':chart(f),'REPORT.md':'\n\n'.join(articles)+'\n','LAB-LOG-ENTRY.md':entry+'\n'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for name,body in render(json.loads(Path('checks/fits.json').read_text())).items():
        if args.check:
            assert Path(name).read_bytes()==body.encode(),name
            print(name,'byte-identical')
        else: Path(name).write_bytes(body.encode())
