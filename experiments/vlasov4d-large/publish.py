"""Generate REPORT.md and lab entry deterministically from audited jobs."""
import argparse
import json
from pathlib import Path
import numpy as np

from fits import load
from audit import verify


def num(x):
    return f'{x:.5g}'


def pct(x):
    return f'{100*x:.5g}%'


def ratio(x):
    return f'{x:.4g}×'


def ci(t, fmt=num):
    if t[0] is None:
        return 'unmatched'
    if t[1] is None:
        return fmt(t[0])+' [no matched draws]'
    return f'{fmt(t[0])} [{fmt(t[1])}, {fmt(t[2])}]'


def name(key):
    if not key:
        return 'unmatched'
    arm, n, m, s = key.split('_')
    if arm.startswith('w'):
        return 'Bank '+arm[1:]
    if arm in ('linear', 'fourth'):
        return f'{arm} / {s}'
    return f'{arm} {n}×{m} / {s}'


def table(lines, header, rows):
    lines += ['', '| '+' | '.join(header)+' |', '|'+'|'.join(['---']*len(header))+'|']
    for row in rows:
        assert len(row) == len(header)
        lines.append('| '+' | '.join(map(str, row))+' |')
    lines.append('')


def accepted():
    items = {k: load(k) for k in ['pilot', 'train', 'ref', 'scale', 'match']}
    jobs = []
    for r in items.values():
        jobs.extend(r['jobs'] if 'jobs' in r else [r['job']])
        c = r['checks']
        assert c['real']['failed'] == 0
        for ctrl in ('swap', 'shift'):
            assert c[ctrl]['failed'] == c[ctrl]['count'] > 0
    assert items['pilot']['qualified'] and items['ref']['qualified']
    for job in jobs:
        assert verify(job['attempt'])[2] == job
    assert {d.name for d in Path('runs').iterdir() if d.is_dir()} == {j['attempt'] for j in jobs}
    return items, jobs


def jobdata(job):
    return json.loads((Path('runs')/job['attempt']/'output/result.json').read_text())


def winner_text(z, side):
    if z['winner'] is None:
        return f'No {side} configuration matched both error thresholds.'
    if z['ratio'][1] is None:
        verdict = 'There were no matched resamples.'
    elif z['ratio'][1] > 1:
        verdict = 'The bank was faster.'
    elif z['ratio'][2] < 1:
        verdict = f"The classical solver was {1/z['ratio'][0]:.2f} times as fast as the bank."
    else:
        verdict = 'The interval does not establish a speed advantage.'
    arm, x, v, steps = z['winner'].split('_')
    solver = {'fourth':'fourth-order linearized solver', 'linear':'linearized Strang solver',
              'fft':f'nonlinear spectral solver on {x}×{v}', 'fd':f'centred solver on {x}×{v}'}[arm]
    text = (f"The fastest {side} match was the **{solver}** with {steps} steps. It took {num(z['ms'])} ms "
            f"and reached {pct(z['median'])} median and {pct(z['worst'])} worst error. "
            f"Classical time divided by bank time was **{ci(z['ratio'], ratio)}**. {verdict}")
    if z['close']:
        text += ' At least one error margin is within the reference refinement diagnostic.'
    if z['misses']:
        text += f" The interval excludes {z['misses']} unmatched draws."
    return text


def build():
    items, jobs = accepted()
    pilot, train, ref, scale, match = (items[k] for k in ['pilot','train','ref','scale','match'])
    data = load('fits')
    f, sc = data['match'], data['scaling']
    cells, matches, diagnostics = f['cells'], f['match'], f['diagnostics']
    cohort = len(ref['cases'])
    r = jobdata(match['job'])
    tr = jobdata(train['job'])
    pr = jobdata(pilot['jobs'][0])
    replay = load('replay')
    models = [k for k in cells if k.startswith('w')]
    primary = models[-1]
    width = int(primary.split('_')[0][1:])
    c = cells[primary]
    dense = c['dense']
    joint = [matches['dense'][m][primary]['joint'] for m in ('inclusive','nonlinear')]
    passed = [z for z in pilot['passing']]
    first = passed[0]
    first_size = tuple(map(int, first[1:].split('v')))
    first_label = '×'.join(map(str, first_size))
    first_errors = ' and '.join(pct(a['peaks'][first]) for a in pilot['cases'])
    seconds = sum(j['seconds'] for j in jobs)
    accounting = f'{len(jobs)} jobs, {seconds:,} allocated GPU-seconds ({seconds/3600:.4f} GPU-hours)'
    controls = {k: sum(x['checks'][k]['count'] for x in items.values())
                for k in ('real', 'swap', 'shift')}
    discrepancy = max(x['checks']['real']['max_gap'] for x in items.values())
    checks = (f"All {controls['real']:,} registered independent comparisons passed with maximum scaled discrepancy "
              f"{discrepancy:.3g}. All {controls['swap']:,} swapped-case and {controls['shift']:,} "
              "shifted-time trajectories broke agreement.")
    answer = (f"At width {width}, the bank took **{num(c['ms'][0])} ms** for the full trajectory. "
              f"Dense-time peak error was **{pct(dense['median'][0])} median and {pct(dense['worst'][0])} worst**. "
              f"The bank met the {pct(data['target'])} target in {cohort-dense['over']} of {cohort} cases "
              f"and passed the physics checks in {cohort-diagnostics[primary]['flags']} of {cohort}.")
    broad = winner_text(joint[0], 'classical')
    restricted = winner_text(joint[1], 'uniform-grid')
    prices = [z['joint']['ratio'][0] for z in matches['dense']['nonlinear'].values()]
    assert all(z['joint']['ratio'][2] < 1 for comp in matches.values() for z in comp['inclusive'].values())
    lead = (f"**No bank width beat the strongest eligible classical method** at either sampling frequency. "
            f"Against nonlinear uniform grids alone, the bank was {min(prices):.2f}–{max(prices):.2f} times as fast "
            "at matched dense-time accuracy. A linearized solver exploited the small set of excited waves and won the full comparison.")
    extra = load('offgrid')
    assert extra['job'] == scale['job']
    failed = [z for z in extra['results'] if z['median'][0] > data['target']]
    note = (f"**Direct off-lattice decoding failed at {len(failed)} of {len(extra['results'])} scaling sizes.** "
            f"At sides {', '.join(str(z['side']) for z in failed)}, median errors were "
            f"{', '.join(pct(z['median'][0]) for z in failed)}, respectively. The untimed A1 interpolation "
            f"kept median errors at or below {pct(max(z['median'][1] for z in extra['results']))}. "
            "The matched comparison uses the training velocity nodes.")
    lin = min(z['dense']['median'][0] for key,z in cells.items() if key.startswith(('linear','fourth')))
    regime = (f"**This regime is effectively linear.** A linearized solution matched the nonlinear reference "
              f"to {pct(lin)} median dense-time error. V1 exercises the larger-grid part of the brief and "
              f"does not test the harder nonlinear regime. The {ratio(joint[1]['ratio'][0])} gain over uniform "
              f"grids relies on prior knowledge of the sparse spectrum. The bank hard-codes the same "
              f"{len(r['modes'])} input wave vectors exploited by the linearized solver.")
    caveat = (f"The bank's total exponent {num(sc['w64']['stages']['total']['alpha'][0])} includes inaccurate sizes. "
              f"The fixed {primary.split('_')[-1]}-step coefficient solve dominates. Decode alone scales with exponent "
              f"{num(sc['w64']['stages']['decode']['alpha'][0])}. The accurate interpolated decode was untimed.")
    p_summary = (f"The first passing sampled pilot grid was {first_label}, or {np.prod(first_size)**2:,} points. "
                 f"Peak perturbation errors were {first_errors}.")
    square = next(x for x, v in pr['ladder'] if x == v)
    same = [k for k in cells if k.startswith('fft_'+'_'.join(map(str, first_size))+'_')]
    fine = max(same, key=lambda k: int(k.split('_')[-1]))
    comparison = (f"The pilot qualification applied to the pilot cohort. At the largest step count timed on "
                  f"that grid ({name(fine)}), the held-out worst error was {pct(cells[fine]['dense']['worst'][0])}. "
                  "This is a different step count from the qualification solve.")
    lines = ['# Does a larger Vlasov–Poisson grid make the ordered bank faster?', '',
             f"These results are final for the [registered Landau wave packet](DESIGN.md), "
             f"one frozen bank and {cohort} held-out cases. The primary comparison uses all "
             f"{r['requested']} evolved frames and requires the classical solver to match both median and worst error.",
             '', lead, '', note, '', regime, '', answer, '', broad, '', restricted, '',
             "A large uniform Fourier grid and a small number of excited waves can occur together. "
             "The linearized solvers use that sparsity and neglect nonlinear coupling. "
             "Their eligibility is measured against the same nonlinear reference. "
             "This experiment does not cover strong wave coupling, two-stream saturation or other initial spectra.",
             '', '## Which grids are necessary?', '',
             r"We solve $\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0$ with $E=-\nabla_x\phi$ and "
             r"$-\Delta_x\phi=1-\int f\,dv$. The neutralizing background is fixed. "
             r"The initial Maxwellian $F$ carries oblique cosine waves in the two periodic spatial coordinates. "
             "Velocity translations are periodic on the truncated box. The [design](DESIGN.md) gives the waves, parameter draws and all settings.", '',
             r"The score at each time is $\|\widehat f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ over the entire requested grid. "
             "Each case contributes its largest sampled error. A grid label $X$×$V$ means $X^2 V^2$ values, "
             "with the first side for each spatial axis and the second for each velocity axis.", '',
             p_summary+f' Every uniform tensor Fourier grid below ${square}^4$ points misses a measured spatial or velocity band. '
             'This Fourier bound is relative to the finite reference. Sparse wave representations are outside the bound.']
    table(lines, ['Pilot grid', 'Points', 'Case A peak', 'Case B peak'],
          [('×'.join(map(str, (x,v))), f'{(x*v)**2:,}',
            *[pct(z['peaks'][f'g{x}v{v}']) for z in pilot['cases']]) for x,v in pr['ladder']])
    refsize = '×'.join(map(str,r['reference']))
    lines += [comparison, '', f"The {refsize} reference used {r['steps']} spectral Strang steps through $T={r['T']:g}$. "
              f"The fine check evaluated its Fourier interpolant on {'×'.join(map(str,r['fine']))}. "
              "The time estimate divides the step-halving gap by three under second-order convergence. "
              "The table reports the smallest final band norms and largest refinement discrepancies. "
              "These diagnostics do not bound velocity truncation."]
    table(lines, ['Cohort', 'Cases', 'Space band', 'Velocity band', 'Fine gap', 'Time estimate'],
          [(tag,len(cs),pct(min(z['bands'][0] for z in cs)),pct(min(z['bands'][1] for z in cs)),
            pct(max(z['peaks']['fine'] for z in cs)),pct(max(z['time'] for z in cs)))
           for tag, cs in [('Pilot', pilot['cases']), ('Held out', ref['cases'])]])
    lines += ['## What the bank learns', '',
              f"Each of {len(tr['train'])} separate training cases contributed {tr['train_frames']} normalized snapshots. "
              f"The shared velocity network has layer sizes {' → '.join(map(str,tr['layers']))}. "
              "Products of its two velocity evaluations mix with spatial harmonics in a fitted output layer. "
              "Singular value decomposition orders the columns by training energy. "
              "The weak Galerkin equations advance coefficients with Crank–Nicolson. "
              "All widths use the same [checkpoint](runs/train/output/weights.npz).", '',
              '~~~mermaid','flowchart LR','  A[Training fields] --> B[Learn velocity layers and ordered readout]',
              '  B --> C[Freeze bank and select tests]','  C --> D[Assemble weak operators off mesh]',
              '  D --> E[Project input and advance coefficients]','  E --> F[Decode dense fields]',
              '  C --> F','  classDef trained fill:#d6ebff,stroke:#266297,color:#102e4d',
              '  classDef frozen fill:#fff4d5,stroke:#976329,color:#573814',
              '  classDef online fill:#d2f3df,stroke:#327055,color:#133c2c',
              '  class A,B trained','  class C,D frozen','  class E,F online','~~~','',
              f"The velocity objective went from {num(train['objectives']['loss'][0])} to {num(train['objectives']['loss'][1])}. "
              f"The joint objective went from {num(train['objectives']['refine'][0])} to {num(train['objectives']['refine'][1])}. "
              "They use different normalizations. The integration rule is a shifted, factorized tensor lattice. "
              "Its contractions are computed offline, including the projection of the unit-amplitude input. "
              "The product rule has more nominal points than the output mesh. Its tensor factors are integrated separately. "
              "These timings therefore test preassembled weak operators and do not establish an advantage for a learned sparse quadrature rule."]
    table(lines, ['Width','Velocity order $b$','Tests $M$','Coverage','Nodes $m$','Condition'],
          [(*label.split('_'),z['M'],pct(z['seen']),f"{z['m']:,}",num(z['condition']))
           for label,z in r['settings'].items()])
    lines += [f"At width {width}, changing velocity order from {r['rule']} to {r['finer']} gave "
              f"{pct(np.median(match['gaps']))} median and {pct(max(match['gaps']))} worst peak difference. "
              "This checks the integration rule at fixed weights and steps.", '',
              '## Matched query times', '',
              f"Each call returns the same {r['requested']} physical fields at intervals of "
              f"{num(r['T']/r['requested'])} through {num(r['T'])}. The output subset takes every fourth frame. "
              "Both windows use the same timing. A match has no greater error under the indicated criterion. "
              "Joint matches satisfy both thresholds. The least median time wins, breaking ties by identifier. "
              f"Brackets give {pct(data['confidence'])} percentile intervals from {data['bootstrap']:,} paired case resamples, seed {data['seed']}. "
              "Each draw selects its own winner. Intervals condition on a match, these weights and these repetitions. "
              "The observed worst case is a sample maximum.", '',
              f"Warm timings use {r['reps']} synchronized repetitions per case after compilation and GPU burn-in. "
              "We take medians first across repetitions and then across cases. "
              "All candidates include input handling and the requested dense fields, including coarse-grid interpolation. "
              "Training, reusable tables, offline integration, transfers and scoring are excluded."]
    table(lines, ['Window','Width','Median peak [CI]','Worst peak [CI]','Above target','Bank ms [CI]'],
          [(window,name(k),ci(cells[k][window]['median'],pct),ci(cells[k][window]['worst'],pct),
            cells[k][window]['over'],ci(cells[k]['cost_ci'])) for window in matches for k in models])
    lines += ['![Joint speed ratios by menu and window](joint.svg)', '',
              "Each ratio is classical time divided by bank time. A lower interval endpoint above unity establishes a speedup "
              "for that menu. The inclusive menu is primary. Secondary comparisons are unadjusted for multiplicity. "
              f"A dagger marks a qualifying error margin no larger than {pct(f['refgap'])}, the largest combined "
              "mesh and time diagnostic on an evaluation case. Such selections may be sensitive to the reference.", '']
    for menu in ('inclusive','nonlinear'):
        lines += ['### '+('All classical methods' if menu=='inclusive' else 'Nonlinear uniform grids only'), '']
        rows = []
        for window, comparison in matches.items():
            for key, criteria in comparison[menu].items():
                for rule, z in criteria.items():
                    rows.append((window,name(key),rule,name(z['winner'])+(' †' if z.get('close') else ''),
                                 num(z['ms']) if z['winner'] else '—',ci(z['ratio'],ratio),z['misses']))
        table(lines,['Window','Bank','Match','Fastest eligible','Classical ms','Ratio [CI]','Misses'],rows)
    chosen = sorted(set(models+[z['winner'] for comp in matches.values() for m in comp.values()
                                for criteria in m.values() for z in criteria.values() if z['winner']]))
    lines += ['## Where time goes', '',
              "The matched panel below includes every point-estimate winner. Stages are medians in milliseconds, "
              "so they need not sum to the median total. The full grid solver produces native frames during the solve. "
              "Its decode column counts only extra interpolation. All repetition arrays appear in the matched job archive."]
    table(lines,['Query','Total','Encode','Solve','Decode','Outliers'],
          [(name(k), *map(num,cells[k]['ms']), cells[k]['outliers']) for k in chosen])
    if joint[0]['winner']:
        z = cells[joint[0]['winner']]['ms']
        lines += [f"The width-{width} bank spent {num(c['ms'][2])} ms advancing the coefficients "
                  f"and {num(c['ms'][3])} ms decoding. The primary classical match spent "
                  f"{num(z[2])} ms advancing its state and {num(z[3])} ms producing the requested fields.",
                  "A small cost exponent describes growth with mesh size. The measured query time also depends "
                  "on the cost of each step and the number of steps.", '']
    lines += ['## Damping and conservation', '',
              r"Fit $e^{\gamma t}(A\cos(\omega t)+B\sin(\omega t))$ to the signed density amplitude of the first input wave, "
              "divided by its initial amplitude, over the registered late-time window. The table gives case medians for "
              "damping and frequency, largest absolute discrepancies from the reference, and peak relative drifts "
              "from the sampled initial mass, total energy and distribution norm. Weak perturbations can make total "
              "invariants very insensitive to a poor wave solution. Flags use the [registered physics checks](DESIGN.md#physics-and-verification)."]
    physrows = [('Reference', *map(num,np.median(match['rates'],0)), '—','—',
                 *map(num,np.max([z['drift'] for z in ref['cases']],0)), '—')]
    for k in chosen:
        ph = diagnostics[k]
        physrows.append((name(k), *map(num,ph['rate']), *map(num,ph['rate_gap']), *map(num,ph['drift']), ph['flags']))
    table(lines,['Query',r'$\gamma$',r'$\omega$',r'Gap $\gamma$',r'Gap $\omega$','Mass','Energy','Norm','Flags'],physrows)
    sr = jobdata(scale['job'])
    specs = {arm:s for arm,n,m,s in sr['menu']}
    lines += ['## Fixed-step cost on larger grids', '',
              f"This separate job uses {len(sr['rows'])} cases, {sr['requested']} output fields, "
              f"{specs['fft']} steps for both classical paths and {specs['w64']} for the bank. "
              "It does not establish a matched speed ratio. Scores here use the reference Fourier series evaluated "
              "on each requested grid. All stages are in milliseconds. The bank computes all coefficient frames "
              "and decodes only requested frames. No clock readings cross jobs."]
    rows = []
    for arm, rec in sc.items():
        for i, n in enumerate(rec['n']):
            rows.append((arm,n,f'{n**4:,}', *map(num,rec['ms'][i]),pct(rec['median'][i]),
                         pct(rec['worst'][i]),rec['over'][i],rec['outliers'][i]))
    table(lines,['Path','Side','Points','Total','Encode','Solve','Decode','Median','Worst','Above','Outliers'], rows)
    lines += [r"Ordinary least squares fits $\log t=\beta+\alpha\log n$ on all measured sides, $n=N^4$. "
              f"The secondary suffix uses contiguous largest sizes within a factor of {data['suffix']} of best time per point "
              "on the path, at least three sizes. Tiny stage measurements include dispatch and synchronization. "
              "A missing suffix indicates insufficient qualifying points. A zero-cost stage has no log fit."]
    table(lines,['Path','Stage',r'All sizes $\alpha$ [CI]','Suffix sides',r'Suffix $\alpha$'],
        [(arm,stage,ci(z['alpha']),', '.join(map(str,z.get('suffix',[]))) or '—',
          num(z['descriptive']) if 'descriptive' in z else '—')
         for arm, rec in sc.items() for stage,z in rec['stages'].items()])
    lines += [caveat, '', '### A1 · Velocity evaluation between training nodes', '',
              'This post-data diagnostic uses the saved coefficients from the scaling job. The coefficient '
              'sequences agreed exactly across grids for each case. Direct evaluation samples the learned '
              'velocity functions at the requested nodes. The untimed alternative reconstructs on the training '
              'velocity nodes first and then evaluates the periodic Fourier interpolant. Both include the equilibrium. '
              'Each column reports the median and worst peak relative to the same reference perturbation. '
              'Distance compares the two fields directly. No timing, menu or matching threshold was changed.']
    table(lines, ['Side', 'Direct median', 'Direct worst', 'Interpolated median', 'Interpolated worst',
                  'Distance median','Distance worst'],
          [(z['side'], *[pct(z[tag][j]) for j in range(3) for tag in ('median','worst')])
           for z in extra['results']])
    lines += ['The change isolates evaluation of the learned velocity functions at fixed dynamics. '
              'It does not establish a runtime for the interpolated alternative. '
              f"The [independent Fourier checks](checks/offgrid.json) passed all {extra['checks']['real']['count']} "
              f"comparisons and rejected all {extra['checks']['swap']['failed']} case swaps and "
              f"{extra['checks']['shift']['failed']} time shifts.", '']
    lines += ['## Verification and failure record', '', checks, '',
              f"A [second implementation](checks/replay.json) reproduced {replay['match']:,} selections and "
              f"{replay['scale']:,} scaling fits including the original samples and resamples, with the "
              "same point estimates, confidence limits and unmatched counts.", '',
              "Independent NumPy code reconstructed the trained velocity functions, checked their ordered readout, "
              "rebuilt coefficient and linearized fields, and combined their projected differences with the orthogonal "
              "reference remainder. Spatial block sums supplied a separate score for the actual timed outputs. "
              "Moment sums and Fourier energy checked the physical diagnostics. "
              "Repetitions with identical scores, statistics, samples and coefficients share one stored array.", '',
              "The original local job counter included the agents’ own prompts. The coordinator replaced it with "
              "a shared scope-based launcher. The initial synthetic reversal test caught a nonzero mean in the sampled "
              "analytic derivative. Periodic spectral differentiation fixed the kick. A synthetic scoring test caught "
              "an axis reversal in the independent reduction. Both fixes preceded use of those checks for scientific results. "
              "The first report build stopped because the outlier reduction grouped scaling timings by case. "
              "The corrected reduction groups by grid size. It left timings, speed ratios and exponents unchanged. "
              "No pilot or production estimate was retracted.", '',
              f"Tufts accounting covers {accounting}. Every accepted job used the GPU backend, float64 and highest "
              "matmul precision. Each job link gives the full commit, seeds, configuration, device and scores. "
              "Sibling files contain the sources, logs and checksums. The [protocol](DESIGN.md) and "
              "[bootstrap selections](checks/fits.json) document the fixed analysis."]
    table(lines,['Archive','Job','GPU','Seconds','Commit'],
        [(f"[{j['attempt']}](runs/{j['attempt']}/output/result.json)",j['job'],j['gpu'],j['seconds'],j['commit'][:12])
         for j in jobs])
    table(lines,['Audit','Comparisons','Largest gap','Swaps rejected','Shifts rejected'],
        [(f'[{key}](checks/{key}.json)',z['checks']['real']['count'],num(z['checks']['real']['max_gap']),
          z['checks']['swap']['failed'],z['checks']['shift']['failed']) for key,z in items.items()])
    lines += ['<details>', '<summary>All matched-panel candidates, including failed accuracy and physics checks</summary>', '']
    table(lines,['Query','Total ms','Dense median','Dense worst','Output median','Output worst','Flags','Outliers'],
          [(name(key),num(z['ms'][0]), *[pct(z[win][stat][0]) for win in ['dense','output'] for stat in ['median','worst']],
            diagnostics[key]['flags'],z['outliers']) for key,z in cells.items()])
    lines += ['</details>', '', '## Glossary', '',
              '- **Vlasov–Poisson and Landau damping.** An electron distribution moves through two position and two velocity coordinates under its own electric field. The field can weaken while fine velocity oscillations develop.',
              '- **Perturbation and peak.** The perturbation is the departure from the unperturbed Gaussian distribution. Peak is the largest relative error over the indicated frames. Dense means every sampled frame. Output means the less frequent requested subset.',
              '- **Grid, side and points.** Each pair of sides gives position and velocity samples per axis. Points count every combination. A single side applies to all four axes. A band is a set of Fourier frequencies, measured here by its relative norm. Fourier interpolation evaluates a periodic trigonometric expansion between samples.',
              '- **Reference, fine gap and time estimate.** The reference is the more resolved nonlinear solution used for scoring. The fine gap checks another mesh. The time estimate uses a second-order assumption and a coarser step. Neither is a rigorous error bound.',
              '- **Bank, width and readout.** A neural network maps coordinates to shared features. A fitted linear combination of feature products gives an ordered basis. Width counts retained functions. The readout mixes features, and the unknown coefficients set the state.',
              '- **Weak Galerkin, tests and coverage.** The solver averages the equation against smooth functions. Tests count those functions. Coverage is the smallest retained energy fraction across basis columns. Condition measures numerical sensitivity of the tested basis. Quadrature approximates integrals by weighted samples. Velocity order counts nodes per velocity axis and nodes count the full product lattice.',
              '- **Query and stages.** Total is the elapsed warm query time. Encode prepares the initial state and reusable per-call factors. Solve advances the state. Decode returns physical values or interpolates a coarse result. An outlier is a repetition above three times its case median. None were dropped.',
              '- **Classical methods.** fft denotes nonlinear Fourier transport and fd denotes a centred transport symbol. Both use Strang splitting, which alternates drift and electric kicks. Linear and fourth advance the first-order perturbation on the excited waves with second- and fourth-order compositions. Numbers after a slash count steps. The w prefix denotes a bank width.',
              '- **Case, cohort, held out and CI.** Each case has a distinct amplitude and wave number. A cohort groups cases. Held-out cases were unused in training. A confidence interval (CI) resamples whole cases with replacement. It does not cover training randomness.',
              f"- **Median, worst, above and match.** Median is the middle case value and worst is the observed maximum. Above counts errors exceeding the {pct(data['target'])} target. A match meets the bank’s stated error thresholds. Misses count draws without a match. Each ratio divides the fastest eligible classical median time by the bank median time.",
              r'- **Physics.** $\gamma$ is the exponential rate, negative for damping. $\omega$ is angular frequency. Gaps are absolute parameter differences. Mass measures particle count, energy combines particle motion and electric field, and norm measures distribution size. Flags count cases missing any physical diagnostic threshold.',
              r'- **Scaling.** A path is a solver implementation. The exponent $\alpha$ estimates time growth with the number of points. A suffix is the high-throughput upper end of the grid sequence.',
              '- **Archive and audit.** Job identifies an allocation and seconds its billed duration. GPU identifies the processor. Commit fixes the code. Comparisons test numerical agreement, with gaps divided by at least unity. Swaps substitute another case and shifts rotate the time sequence to test whether a wrong pairing is detected.', '']
    log = ['### Large-grid Vlasov–Poisson on Tufts', '',
           'Branch §exp/2026-12-18-vlasov4d-large§, lane §experiments/vlasov4d-large/§, namespace '
           '§/cluster/tufts/paralab/tawal01/vlasov4d-large/§. '+accounting+'.',
           ', '.join(j['attempt']+' '+j['job'] for j in jobs)+'.', '', p_summary,'', lead, '', answer, '', broad, '', restricted, '',
           'Fixed-step total cost exponents were '+', '.join(k+' '+ci(z['stages']['total']['alpha']) for k,z in sc.items())+'.',
           caveat, '', note, '', regime, '', checks, '',
           'The coordinator corrected local admission. Synthetic checks caught and resolved a derivative endpoint error '
           'and an axis error in the independent score before acceptance. The first report build caught an outlier '
           'grouping error. Counts were recomputed by grid. No scientific result was retracted. '
           'The comparison remains conditional on a weak, sparse wave packet, one bank and the registered menus. '
           'V2 tests nonlinear coupling separately. Generalization beyond either cohort remains open. [Generated report](REPORT.md).', '']
    from v2.sections import merge
    docs = {'REPORT.md':'\n'.join(lines).replace('~~~',chr(96)*3),
            'LAB-LOG-ENTRY.md':'\n'.join(log).replace('§',chr(96)), 'joint.svg':plot(matches, models)}
    return merge(docs,jobs,(num,pct,ratio,ci,name,table))


def plot(matches, models):
    import math
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="422" viewBox="0 0 960 422">',
             '<title>Jointly matched speed ratios and paired case bootstrap intervals</title>',
             '<rect width="960" height="422" fill="#fbfcfe"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#132f45" font-size="14">']
    def text(x,y,s,size=14,anchor='start',color='#132f45'):
        parts.append(f'<text x="{x:.1f}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{s}</text>')
    def line(x,y,u,v,c,w):
        parts.append(f'<path d="M{x:.2f},{y} L{u:.2f},{v}" stroke="{c}" stroke-width="{w}"/>')
    text(24,34,'Time at matched median and worst error',22)
    text(24,60,'Classical time / bank time    ·    Paired case intervals on a log scale',14)
    colors = ['#126b81','#b54c1e']
    for j,s in enumerate(['All classical methods','Nonlinear grids only']):
        text(190+260*j,92,'●  '+s,15,color=colors[j])
    values = [u for groups in matches.values() for methods in groups.values() for z in methods.values()
              for u in z['joint']['ratio'] if u is not None]
    lo = min(-1,math.floor(math.log2(min(values+[1]))))
    hi = max(1,math.ceil(math.log2(max(values+[1]))))
    def pos(z):
        return 190+565*(math.log2(z)-lo)/(hi-lo)
    for j in range(lo,hi+1):
        x = pos(2**j)
        line(x,110,x,366,'#314451' if j==0 else '#dbe3ea',1.8 if j==0 else 1)
        text(x,385,f'{2**j:.3g}×',12,'middle')
    for i,window in enumerate(('dense','output')):
        y0 = 131+130*i
        text(24,y0,window.title(),16)
        for j,k in enumerate(models):
            y = y0+42*j
            text(113,y+4,name(k))
            for a,menu in enumerate(('inclusive','nonlinear')):
                val,l,u = matches[window][menu][k]['joint']['ratio']
                dy = y-7+14*a
                if val is None:
                    text(793,dy+5,'unmatched',13,color=colors[a])
                    continue
                if l is not None:
                    line(pos(l),dy,pos(u),dy,colors[a],3)
                parts.append(f'<circle cx="{pos(val):.2f}" cy="{dy}" r="5" fill="{colors[a]}"/>')
                text(793,dy+5,ratio(val),13,color=colors[a])
    text(190,410,'← Faster classical solver',13)
    text(755,410,'Faster bank →',13,'end')
    return '\n'.join(parts+['</g></svg>', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for filename, body in build().items():
        path = Path(filename)
        if args.check:
            assert path.read_bytes() == body.encode(), filename
            print('byte-identical', filename)
        else:
            path.write_text(body)
