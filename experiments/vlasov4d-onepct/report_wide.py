"""Audited wider-family evidence, including failed architectures and all timings."""
from pathlib import Path
from report import pct,table,read,emit
from wide_stats import RULES,LOOK,ARM,MODES
import numpy as np

LABEL=dict(state='Native state',common='Charge and energy',dense='Dense fields')
UNIT=dict(single='One query',batch='Batch')


def val(x):return f'{x:.4g}'
def seq(a):return ' → '.join(map(str,a))
def amount(n):return f'{n:,}' if n else '—'


def build(lines,log,proofs,runs):
    frozen=read('checks/wide_freeze.json')
    g=runs['wMore1']
    box=read('wide_config.json')
    pmax=max(map(int,frozen))
    levels=list(range(1,pmax+1))
    ds=[2*p for p in levels]
    lin=[frozen[str(p)]['linear'] for p in levels]
    note=(f"With {len(g['train'])} training and {len(g['params'])} development cases per dimension, the median peak error of the resolved linearization was "
          f"{seq(map(pct,lin))} across {seq(ds)} dimensions. The strongest of three tables by worst error missed by "
          f"{seq(pct(min(frozen[str(p)]['lookup'].values())) for p in levels)}. The simpler two-parameter results cannot be used as evidence for this family.")
    lines+=['','## A wider family over a plasma period','',note,'',
            f"Run to {g['T']} in units of inverse plasma frequency, or {g['T']/(2*np.pi):.3g} plasma periods. Every case has {box['frames']} output times. "
            f"Use wave numbers in {box['k']}, beam speed in {box['speed']} and thermal spread in {box['spread']}. "
            f"The force parameter spans {box['force']}. Wave magnitudes have independent multipliers in {box['multiplier']} and phases span a full turn. "
            "Drive every coordinate direction, a doubled first wave and adjacent sums. The velocity distribution is a product of symmetric Gaussian mixtures.",'',
            r'$$f(0,x,v)=F(v)\left[1+\Re\sum_i c_i e^{i q_i\cdot x}\right],\qquad c_i=\frac{KA b_i e^{i\phi_i}}{\sqrt{\sum_j b_j^2/|q_j|^2}}.$$','',
            r'The initial root mean square force is $A/\sqrt 2$ in every dimension. The base weight of the longer wavevectors is half the coordinate weight. All widths, grid ranks and integration budgets were fixed before drawing the test cases.','',
            '### Does a table suffice?','',
            'All memorisers see exactly the same training fields as the bank. They predict departures from equilibrium and add back the exact background. Affine uses least squares. Kernel adds Gaussian interpolation of the residual. Quadratic uses a polynomial kernel. Features include both components of each complex wave amplitude, so a phase wrap cannot by itself defeat a table.','']
    log+=['','## Wider counterstreams','',note]
    rows=[]
    for p in levels:
        s=proofs[f'wMore{p}']['summary']
        rows.append([2*p,*[pct(s['table'][m]) for m in LOOK],pct(s['linear']),pct(min(s['peaks']['lin'])),
                     pct(s['space']),pct(s['temporal'])])
    table(lines,['Dimensions','Affine worst','Kernel worst','Quadratic worst','Linear median','Linear minimum','Space gap','Time estimate'],rows)
    lines.extend([f"The development gates required each table to miss by more than {pct(box['miss'])}. The ratio of largest to smallest median linearization error was {max(lin)/min(lin):.3f}, below the prespecified {box['linear_ratio']}. "
                  'This makes the strength of nonlinearity comparable by one measure. The result does not rule out a more effective interpolator.','',
                  '### What the bank learned','',
                  "Each dimension has a separate ordered set of velocity functions. The first is constant. The others are principal components of the training perturbations, pooling only axes of that dimension. Products of those functions form the velocity basis. Spatial coefficients live on a full periodic table. The electric field acts on the evolving distribution. Offline quadrature estimates the projected operators. The number of evolving unknowns includes every position and velocity coefficient.",'',
                  r'$$\partial_t c=-K\sum_i V_i\partial_{x_i} c+\sum_i E_i D_i(c+c_F).$$','',
                  'Here $V_i$ and $D_i$ are velocity multiplication and derivative matrices. The equilibrium coefficients are $c_F$. Evolution uses classical fourth-order Runge–Kutta. Charge follows from the constant component.', ''])
    fits=[]
    rows=[]
    for p in levels:
        r=runs[f'wMore{p}']
        a,s=[r['choices'][m] for m in RULES]
        rows.append([2*p,a['x'],a['m'],amount(a['x']**p),amount(a['m']**p),amount(a['width']),
                     amount(a['b']**p),s['b'],pct(a['peak']),pct(s['peak'])])
        fits.append([2*p,' × '.join(map(str,r['train_mesh'])),len(r['train']),amount(r['values']),
                     *[val(r[k]) for k in ('generation','fit','validation','search')],
                     val(sum(r[k] for k in ('generation','fit','validation','search'))),
                     val(sum(proofs[f'{tag}{p}']['job']['seconds'] for tag in ('wFit','wPod','wMore')))])
    table(lines,['Dimensions','x side','m per axis','Position rank','Velocity rank','Width','Tensor sites','Sobol visits','Tensor dev worst','Sobol dev worst'],rows)
    table(log,['Dimensions','x side','m per axis','Position rank','Velocity rank','Width','Tensor sites','Sobol visits','Tensor dev worst','Sobol dev worst'],rows)
    table(lines,['Dimensions','Training sides','Cases','Values','Data s','Fit s','Validation s','Search s','Total s','All searches s'],fits)
    lines.extend(['The reported width is $(xm)^p$ for $p$ space–velocity pairs. Search by increasing width on the training quadrature, then decrease integration order at the selected ranks. Tensor sites count the equivalent velocity product rule. Its one-dimensional integrals are factored. Sobol visits integrate their marginals using the same sequence, with the lowest count at the search boundary. Neither rule eliminates the online spatial grid. No linear node-count law follows from these observations.',
                  'Validation includes generating development references, testing the linearization and fitting and checking the tables. Total covers the final expanded search. All searches sums the charged allocation seconds of the original Hermite, first empirical and final empirical searches. These offline records are from separate H200 allocations.',''])
    rows=[]
    for p in levels:
        f=runs[f'wFit{p}']
        s=proofs[f'wFit{p}']['summary']
        top=f['choices']['failed']
        last=f"Tensor_{top['x']}_{top['m']}_{top['b']}"
        err=np.max(f['trials'][last])
        orig=runs[f'wPod{p}']['choices']['Tensor']
        rows.append([2*p,f['job_id'],amount(top['width']),pct(err),amount(orig['width']),pct(orig['peak']),amount(runs[f'wMore{p}']['choices']['Tensor']['width'])])
    table(lines,['Dimensions','Hermite job','Largest width','Observed miss','First POD width','First dev worst','Expanded POD width'],rows)
    text=(f"All initial Hermite marches missed. The reported miss is a lower bound on the maximum because the search stopped each trial at its first failure. "
          f"On the initial {len(runs['wPod1']['params'])} development cases the empirical basis passed. We increased development to {len(g['params'])} before test because one result was close to the ceiling. That changed all the selected widths. "
          "This is an architecture change on open data. The same training cases are used throughout.")
    lines+=['',text,'']
    log+=['',text,'']
    if Path('checks/wide_shortlist.json').exists():
        brackets(lines,log,proofs,runs)


def brackets(lines,log,proofs,runs):
    groups={p:[] for p in (1,2,3)}
    for k,z in proofs.items():
        if k.startswith('wScan'):groups[int(z['job']['panel'][-1])].append(k)
    rows=[]
    screens=[]
    for p,tags in groups.items():
        s=proofs[tags[0]]['summary']['quality']
        test=runs[tags[0]]
        outside=np.array([r['outside'][-1] for r in test['rows']])
        rows.append([2*p,len(test['params']),pct(min(s['linear'])),pct(s['linear_median']),pct(np.median(outside)),
                     ' × '.join(map(str,test['reference'])),' × '.join(map(str,test['fine'])),pct(s['space']),pct(s['temporal'])])
        totals=[sum(proofs[k]['summary'][label] for k in tags) for label in ('count','cutoffs','odd')]
        summary=read('checks/wide_shortlist.json')[str(p)]
        candidates=[(method,mode,x,v,count) for method,services in summary.items()
                    for mode,cells in services.items() for x,v,count in cells]
        assert totals[1]==len(candidates)
        edges=sum(x==4 or v==8 or num==1 for method,mode,x,v,num in candidates)
        screens.append([2*p,', '.join(tags),*totals,edges])
    note=(f"The test cases were sealed until the bank was frozen. Their median linearization errors were {seq(row[3] for row in rows)}. "
          f"The grid search made {sum(v[2] for v in screens):,} accuracy checks. It retained {sum(v[3] for v in screens):,} source and step combinations across services and precisions, including {sum(v[4] for v in screens):,} odd counts.")
    lines.extend(['### Independent test and grid search','',note,''])
    log.extend(['',note,''])
    table(lines,['Dimensions','Cases','Linear minimum','Linear median','New modes at end, median','Reference sides','Fine sides','Space gap','Time estimate'],rows)
    lines.extend(['New modes give the share of the squared distribution departure outside the initial spatial frequencies and the mean. The nonlinearity test here uses the linearization error. The space gap compares interpolated reference fields with finer fields. The time estimate divides the change under step doubling by the fourth-order Richardson divisor. Neither is a rigorous reference error bound.',''])
    table(lines,['Dimensions','Runs','Settings checked','Retained','Odd counts','At a lower edge'],screens)
    lines.extend(['Each solver and precision started from the same source ladder. At the first passing grid and at the requested grid when it passed, we decreased position and velocity sides separately. We kept every reachable passing grid. A smaller neighbor must either fail at the screening step count or itself enter the timing menu. We then bisected integer step counts to a pass and adjacent miss. An edge marks a retained grid or step count at the bottom of a ladder. The archive includes early rejections.','',
                  'This search assumes approximately monotone accuracy and cost. It can miss cancellation at untested step counts or a faster grid beyond the first passing rung. Test cases also select among comparator settings, which favors those solvers. No bank setting changed after development.',''])
