"""Generate the field report and lab entry solely from frozen evidence."""
from pathlib import Path
import argparse,json
from statistics import median
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_text())
plan=read('plan.json')
audit=read('checks/audit.json')
fields=read('checks/fields.json')
A=audit['panels']
src=read('checks/context.json')
cfg=src['config']
cit=src['citations']
names=dict(b2='Burgers 2D', b3='Burgers 3D', easy='Vortex pair', shear='Double shear',
           hard='Navier–Stokes 3D · B', landau='Landau', stream='Two-stream', beam='Cold beams')
weak=['landau','stream']
roles=['Easy','Lower middle','Worst']
jobs=audit['attempts']
seconds=audit['seconds']
failed=[j for j in jobs if j['state']!='COMPLETED']
worst=max(o['historical'] for o in A.values())
replay=max(o['replay'] for o in A.values())
threshold=audit['control_min_ratio']
failures=sum(o['failed_controls'] for o in A.values())
checks=sum(o['checks'] for o in A.values())
count=sum(len(o['items']) for o in A.values())
figs=set()
s=[]
def add(t):s.append(t.strip())
def table(head,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    rows=list(rows)
    assert all(len(r)==len(head) for r in rows)
    add('\n'.join([line(head),line(['---']*len(head)),*map(line,rows)]))
def pct(v,n=5):return f'{100*v:.{n}g}%'
def pp(x):return f'{x:.2e}'
def fact(tag):return cit[tag]['accuracy']
def old(tag):return cit[tag]['printed']
def med(tag):return pct(A[tag]['median'],6)
def fine(tag):return pct(A[tag]['ablations']['accuracy'][2],6)
def corrected(tag):return pct(A[tag]['ablations']['steps'][0],6)
def full(t):return A[t]['ablations']['timed'][2]
def factor(x):return f'{x:.2f}×' if x<100 else f'{x:,.1f}×'
def control(t,i,arm,lattice):
    return next(g for g in A[t]['items'][i]['controls'] if g['arm']==arm and g['lattice']==lattice)
def control_note():
    t='stream'
    idx=next(item['case'] for item in A[t]['items'] if any(not g['passed'] for g in item['controls']))
    g=control(t,idx,'timed','full')
    sampled=control(t,idx,'timed','sample')
    slow=control(t,idx,'steps','full')
    assert not g['passed'] and not sampled['passed'] and slow['passed']
    assert failures==sum(not k['passed'] for k in A[t]['items'][idx]['controls'])==2
    assert all(o['shift_ratio']>=threshold for o in A.values())
    return (f"**The case swap fails to discriminate for two-stream case {idx} at {plan[t]['steps']} steps.** "
            f"On the full grid the swapped peak is {pct(g['swap_peak'],4)} against {pct(g['peak'],4)} for the correct case, only {factor(g['swap_ratio'])}. "
            f"The sampled ratio is {factor(sampled['swap_ratio'])}. This case is outside the original timing cohort. "
            f"With {plan[t]['accurate_steps']:,} steps and the same tolerance, the full-grid swap ratio rises to {factor(slow['swap_ratio'])}.")
def upstream_note():
    refs=[fields[t]['upstream'] for t in weak]
    assert refs[1]['byte_identical'] and refs[0]['checkpoint_max_gap']<1e-12
    links=' and '.join(f"[{Path(r['path']).parent.name}](../{r['path']}/) (job {r['job_id']})" for r in refs)
    return (f"**The full 4D reference fields are not archived.** The full-grid Landau and two-stream errors come from block sums computed in jobs "
            f"{A['landau']['job']} and {A['stream']['job']}, respectively. "
            f"We independently decoded the saved coefficients and re-scored the $16^4$ samples against upstream {links}. "
            f"The largest absolute difference in a sampled frame score was {pp(max(r['max_sample_gap'] for r in refs))}. "
            "This checks the sampled step comparison only. A fresh full-grid check would require regenerating the reference fields.")
def overview():
    add('### How the error changes with the comparison')
    rows=[]
    for t in names:
        if t in weak:
            timed=f"**{pct(A[t]['median'],3)} sampled** · **{pct(full(t),3)} full**"
            included=pct(fields[t]['inclusive'],3)+' sampled'
        elif t=='beam':
            timed=med(t)+' (separate study)'
            included=pct(fields[t]['inclusive'],6)
        else:
            timed=med(t)
            included=pct(A[t]['inclusive'],6)
        rows.append([names[t],timed,fact(t),included])
    table(['Family','Error in timed setup','Error in accuracy study','Error if initial fit is counted'],rows)
    add(r"""Each entry is a provisional median of case peak errors. The accuracy column uses the published study’s own settings. The last column adds $t=0$ to the timing score for each case before taking the median. For cold beams both comparisons use the separate nonlinear study. For plasma, we reconstructed the initial error from the saved starting coefficients and the analytic initial distribution.

For the two weak waves, **sampled** uses the four timed cases at $t=8,16$ on $16^4$ nodes. **Full** uses the same step count and solver settings on six cases at $t=4,8,12,16$ on $64^4$ nodes. The samples, output times and cohort all change. Only the first four cases were timed. The breakdowns below also give the full scores on those four alone. The [summary](#one-page-summary) explains which reference samples remain available.""")
    add(control_note())
def grid(n,d):
    if isinstance(n,list):return f'${n[0]}^2\\times {n[1]}^2$'
    return f'${n}^{d}$'
def dt(c):return f'{c["T"]/c["steps"]:.8g}'
def math10(v):
    if not v:return '0'
    a,b=f'{v:.0e}'.split('e')
    return '$'+('' if a=='1' else a+'\\times ')+f'10^{{{int(b)}}}$'
def img(file,alt):
    f=f'figures/{file}.png'
    assert (D/f).is_file()
    figs.add(f)
    add(f'![{alt}]({f})')
def begin(label):add('<details>\n<summary>'+label+'</summary>')
def end():add('</details>')
def steps(left,right):
    for label,items in [('Standard solver',left),('Reduced model',right)]:
        add('**'+label+'**\n\n'+'\n'.join(f'{i}. {x}' for i,x in enumerate(items,1)))
def setup(tag):
    c=plan[tag]
    obj=A[tag]
    raw=read(obj['folder']+'/result.json')
    return c,obj,raw
def settings(t,std,model,advance,solve,floor):
    c,o,r=setup(t)
    d=c['d']
    size=grid(c['side'],d)
    if t=='beam':
        ref=f'{size}, {c["steps"]} steps'
        std_time='Real FFT Strang, eight steps for the fastest eligible classical solver'
    else:
        ref=f'{grid(c["ref"][0],d)}, {c["ref"][1]} nominal steps'
        std_time=f'{c["full"]} nominal steps'
    score=grid(c['score'],d)
    add(f"**Run settings**\n\nSeed `{c['seed']}` generated {c['count']} rows. The replay used {len(o['items'])}. The model grid was {size} and the primary comparison used {score}.")
    table(['Operation','Standard method','Model'],[
        ['Space',std,model],
        ['Time',std_time,advance],
        ['Equation solve',solve[0],solve[1]],
        ['Reference for both',ref,'Same reference and output times for each paired score'],
        ['Accuracy study',floor[0],floor[1]]])
def parameters(tag,ids,p):
    begin('Initial conditions for the illustrated cases · rounded for display')
    fmt=lambda x:f'{x:.6g}'
    if tag=='b3':
        table(['ID','Blob','$c_x$','$c_y$','$c_z$','$w$','$\\rho$','$a$','$\\nu$'],
              [[i,j+1,*map(fmt,[*p['c'][i][j],p['w'][i][j],p['rho'][i][j],p['A'][i],p['nu'][i]])]
               for i in ids for j in range(p['B'][i])])
        add('Only active blobs are listed. Each case has a single amplitude and viscosity.')
    else:
        labels=dict(b2=r'c_x c_y w a \nu',easy=r'c_x c_y d \gamma \nu',
                    shear=r'c_x c_y a b \nu',hard=r'c_x c_y c_z d \gamma \nu')
        table(['ID',*(f'${x}$' for x in labels.get(tag,'a k').split())],
              [[i,*map(fmt,p[i])] for i in ids])
    end()
def historic(t,explanation):
    c,o,raw=setup(t)
    add('#### What we report against what we get')
    rows=[['Timed setting, sampled' if t in weak else 'Timed setting' if t!='beam' else 'Nonlinear study, all outputs',len(c['target']),old(t),med(t),pct(o['maximum']),o['outliers']]]
    if t in weak:
        dense=[max(i['timed']) for i in o['items']]
        rows.append(['Same settings, full grid and all outputs',len(dense),'—',pct(full(t),6),pct(max(dense)),sum(v>3*median(dense) for v in dense)])
        vals=[max(i['scores']) for i in o['items']]
        rows.append(['Accuracy setting',len(vals),fact(t),fine(t),pct(max(vals)),sum(v>3*median(vals) for v in vals)])
    elif t!='beam':
        rows.append(['Accuracy study, context only',o['accuracy'][1],fact(t),'—','—','—'])
    table(['Comparison · provisional errors','Cases','Printed median','New median','New worst','Outliers'],rows)
    add(explanation)
    if t!='beam':
        ladder=cit[t]['ladder']
        methods=['Model']+sorted({k for row in ladder.values() for k in row}-{'Model'})
        fmt=lambda x: 'rejected' if x is None else pct(x)
        start=ladder[str(c['side'])]
        add('At the replay mesh, the same timed cases gave '+', '.join(f'{k} {fmt(start[k])}' for k in methods if k!='Model' and k in start)+'. These are archived classical errors.')
        begin('All original cost-split meshes and methods · provisional median errors')
        table(['Side',*methods],[[n,*[fmt(row[k]) if k in row else '—' for k in methods]] for n,row in ladder.items()])
        add(f"Job `{c['history']['job']}` on {c['history']['gpu'].split(',')[0]}. A dash means the method was outside that mesh menu. Each value uses the saved complete call. No time ratio is inferred.")
        end()
        if t=='hard':
            extra=cit[t]['sensitivity']
            setup2=extra['config']
            data=extra['ladder']
            methods=['Model','CNAB2','FD-FFT']
            add(f"After the nonfinite outputs, cost-split repeated the spectral calculation with {setup2['spectral_steps']} steps. All listed sizes finished. At side {c['side']} its provisional median was {fmt(data[str(c['side'])]['CNAB2'])}. This single change leaves the minimum stable step count open.")
            begin('Separate cost-split sensitivity run · provisional median errors')
            table(['Side',*methods],[[n,*[fmt(row[k]) for k in methods]] for n,row in data.items()])
            add(f"Job {extra['job']} on {extra['gpu'].split(',')[0]}, [cost-split amendment A2](../cost-split/DESIGN.md). The model and finite-difference settings stayed fixed. The original rejected cells remain excluded.")
            end()
    else:
        classical=median(map(max,c['classical']))
        worst_classic=max(map(max,c['classical']))
        add(f"The fastest tested classical solver meeting both the model’s median and worst-case targets used the real FFT at $80^2\\times128^2$ with eight steps. Its median error was **{pct(classical,3)}** against **{pct(o['median'],3)}** for the model. The worst errors were {pct(worst_classic)} and {pct(o['maximum'])}, respectively. The classical solver was more accurate. The comparison measured time to meet a target, with unequal errors. Cost-split has no cold-beam timing.")
    add('**Cases shown**')
    rows=[]
    for role,i in zip(roles,c['gallery']):
        it=o['items'][i]
        values=[role,i,pct(max(c['target'][i]),7),pct(max(it['saved']),7)]
        if t in weak:values.extend([pct(max(it['timed'])),pct(max(it['scores']))])
        elif t!='beam':
            er=it['scores']
            values.extend([pct(it['ic']),f"{c['T']*(er.index(max(er))+1)/len(er):g}"])
        else:values.extend([pct(it['scores'][0]),pct(it['scores'][-1])])
        rows.append(values)
    last=['Timed, full grid','Accuracy, full grid'] if t in weak else (['First output','Last output'] if t=='beam' else ['Initial error','Time of peak after start'])
    table(['Rank','ID','Archived peak','Replayed peak',*last],rows)
    parameters(t,c['gallery'],raw['parameters'])
    if t in weak:add('The two full-grid columns use every accuracy output on the selected cases. The rank and first two error columns use the original timing grid and times.')
    if t in ('b2','b3'):add(f"Counting initialization changes the full replay cohort median from {med(t)} to **{pct(o['inclusive'])}**. This sensitivity changes only the scoring window.")
def gallery(t):
    c,o,r=setup(t)
    add('#### Fields and errors')
    img(t+'-errors',names[t]+' · trajectory errors for the three selected cases')
    if c['d']==4:img(t+'-energy',names[t]+' · field energy on a logarithmic scale')
    for role,i in reversed(list(zip(roles,c['gallery']))):
        key=f'{t}-{i}'
        title=f'{names[t]} · {role.lower()} case {i}'
        if role!='Worst':begin(title+' · all fields and times')
        else:add('**'+title+'**')
        def draw(suffix,label):img(key+suffix,title+' · '+label)
        if c['d']==4:
            first='ripple' if t in weak else 'zoom'
            draw('-'+first,'velocity slice relative to equilibrium' if t in weak else 'detail of the positive velocity beam')
            if role=='Worst':begin('Full distribution, electron density and charge through time')
            draw('-field','full velocity range')
            draw('-density','electron density')
            draw('-charge','net charge')
            if role=='Worst':end()
        else:
            draw('','central plane' if c['d']==3 else 'first field component')
            if t!='b2':
                if role=='Worst':begin('Line cut and supplementary views' if c['d']==3 else 'Second velocity component')
                if c['d']==3:draw('-cut','fixed line in the central plane')
                if t=='hard':draw('-core','plane through the initial vortex')
                if t in ('easy','shear'):draw('-vertical','second velocity component')
                if role=='Worst':end()
        if role!='Worst':end()
    add(f"[Run record]({o['folder']}/result.json) · [all plotted arrays]({o['folder']}) · largest absolute change from the archived frame scores {pp(o['historical'])}.")
def intro():
    add(f"""# What the reduced model gets right, field by field

All **{len(plan)} families** reproduced their archived model errors. The largest change in any checked frame score was {pp(worst)}. These comparisons are final for the specified runs. All errors are **provisional against the continuum** because the references are finite numerical solutions.""")
    overview()
    add(f"""**The number of steps explains most of the plasma error gap.** With the timing cases, weights, tolerance, scoring nodes and output times fixed, changing only the number of steps reduced Landau from **{med('landau')} to {corrected('landau')}** and two-stream from **{med('stream')} to {corrected('stream')}**. Both original timings were above the requested one-percent target. There is no measured speed at that target here.

**Initialization also matters.** On the Burgers square the median rises from {med('b2')} to {pct(A['b2']['inclusive'])} if the initial fit counts. The nonlinear cold-beam result reproduced at {med('beam')} over a short horizon. Its timing belongs to a different study.

[Burgers square](#burgers-2d) · [Burgers cube](#burgers-3d) · [Planar flows](#navier-stokes-2d) · [Family B](#navier-stokes-3d) · [Plasmas](#vlasov-poisson-4d) · [Verification](#verification) · [Controls by case](#negative-controls-by-case) · [One-page summary](#one-page-summary)

### How to read the gallery

A **bank** is a fixed list of learned fields. Its **width** is the number retained. Encoding fits the initial field, solving advances a small set of numbers, and decoding draws the field from them. The standard solver advances a grid of values. The reference is a separate grid calculation used for checking both methods.

The plots cover {sum(len(c['gallery']) for c in plan.values())} of {count} regenerated case trajectories. Open the lower-middle and easy cases below each visible example. Ranks come from the archived error before rerunning. For even cohorts the lower middle is an actual trajectory. The median in the tables averages the two middle scores. The Burgers cases are reused validation cases held out of training. No cohort here is new blind evidence.

Read paired blocks down the left, then down the right. Each field and its reference share a color scale. Two-stream ripple plots use a separate scale at each time, with limits printed on every tile. Other field plots keep the same scale through time. A separate signed scale shows **model minus reference**, with red positive and blue negative. Compare the printed limits before comparing colors. Images use the saved nodes, without spatial smoothing. Each figure comes from one GPU allocation. All coordinates, fields and times are in dimensionless simulation units.

Burgers grid sizes count intervals. Each plotted axis includes one more node to show both walls. Periodic grids count distinct nodes. The run records give full precision for each case parameter.

**The 3D slices and line cuts use the scoring lattices.** Navier–Stokes uses $32^3$ sampled nodes from the $128^3$ output grid. Burgers uses $33^3$ nodes including both walls from the $65^3$ output grid.""")
    add(r"""For Burgers and the fluids, the case score is

$$
e=\max_{j>0}\frac{\lVert u_j-u_j^{\rm ref}\rVert_2}{\lVert u_0^{\rm ref}\rVert_2}.
$$

The norm sums squares at the same sampled nodes and over all velocity components, even when a plot shows only one component. Initial errors are separate. Plasma errors use the size of the disturbance at each time. Tables report percentages. Outliers exceed three times the cohort median and stay in the calculation. The cost-split rows give errors from the actual timed calls. This study reran the model and the reference without timing them.

The [registration](DESIGN.md) fixes the case selection. [Source records](checks/context.json) pin the reports and manuscript. Source paths below are relative to `experiments/` unless identified as paper sections. The joint-refinement study uses other evaluation seeds and fixed output grids. Its halving targets cannot substitute for the scores here.""")
def burgers(t):
    c,o,r=setup(t)
    square=t=='b2'
    d=c['d']
    add(f"## Burgers {d}D")
    final=o['items'][c['gallery'][-1]]
    add(f"The largest evolved error is {pct(o['maximum'])}. "+(f"The bump is already poorly represented at initialization in that case ({pct(final['ic'])}). The error falls to {pct(final['scores'][-1])} at the last frame." if square else f"The worst case peaks just before the final output. The error at the end is {pct(final['scores'][-1])}. The slice shows the mid-plane, while the score includes the entire sampled cube."))
    add(r"""One scalar moves along the diagonal and diffuses. With $d$ the dimension, the equation and walls are

$$
u_t+u\sum_{\ell=1}^{d}\partial_{x_\ell}u=\nu\Delta u,\qquad
x\in(0,1)^d,\qquad u|_{\partial\Omega}=0 .
$$

Viscosity is log-uniform on $[0.01,0.1]$. The outputs are $t_j=0.05j$ for $j=0,\ldots,5$, ending at $T=0.25$.""")
    if square:
        add(r"""On interior nodes

$$u_0(x)=a\exp[-\lVert x-c\rVert^2/(2w^2)].$$

Draw the two center coordinates independently on $[0.15,0.85)$, then $w$ on $[0.05,0.20)$ and $a$ on $[0.5,2)$, all uniform. The generator draws one column at a time. It explicitly overwrites the wall nodes with zero, so the Gaussian can have a jump to the prescribed wall value.""")
    else:
        add(r"""Draw a uniform count $B\in\{1,2,3\}$ and generate three sets of blob parameters even when fewer contribute. Each coordinate of $c_b$ is uniform on $[0.2,0.8)$, each width on $[0.10,0.20)$, each weight $\rho_b$ on $[0.5,1)$ and the amplitude $a$ on $[0.5,2)$.

$$
S(x)=64\prod_{\ell=1}^3 x_\ell(1-x_\ell)
\sum_{b=1}^{B}\rho_b e^{-\lVert x-c_b\rVert^2/(2w_b^2)},\qquad
u_0(x)=a\,S(x)/\max_{j\in\{0,\ldots,256\}^3}S(j/256).
$$

All meshes use the same peak normalization. The sampled maximum on a coarser mesh can be smaller.""")
    steps(['Place the initial field on the uniform grid. Use centered first differences for advection and the nearest-neighbor Laplacian.',
           'Replace the first two Crank–Nicolson steps by four backward Euler half steps to damp startup oscillations. Solve each implicit equation by Newton iteration. The alternative UB solver uses sign-upwind advection and backward Euler throughout.'],
          ['Fit the initial coefficients by weighted QR on bilinear samples at $48^2$ Gauss nodes.' if square else 'Restrict to the fixed grid with 65 nodes per side. Project the interior field by a Cholesky solve.',
           'Test the equation against low sine modes. Approximate the nonlinear integral from the bank and its analytic directional derivative. Solve for the span coefficients and multiply by the sampled bank to decode.'])
    m=o['setup']
    add(r"""For tested bank $A$, positive discrete diffusion eigenvalues $\Lambda$ and tested advection $N$, set $F(c)=N(c)+\nu\Lambda Ac$. Each model step minimizes

$$
\left\|(I+\tfrac h2\nu\Lambda)^{-1}
\left[A(c^+-c)+\tfrac h2\{F(c^+)+F(c)\}\right]\right\|_2 .
$$

Here $h$ is the time step. The linear operators are frozen on a fixed grid. The nonlinear term integrates $u\sum_\ell \partial_\ell u$ against the tests at off-grid points.""")
    add('Nominal step counts for centered CN include the two steps replaced at startup. The solver performs two extra implicit solves. The earlier [E0 reference design](../jcp-references/DESIGN.md) doubles the resolution and step count together, starting with '+
        ('2048, 4096 and 8192 intervals at 200, 400 and 800 steps.' if square else '128, 256 and 512 intervals at 100, 200 and 400 steps.')+
        ' It estimates the uncertainty of the finest field by Richardson extrapolation and allows additional refinement. The fine-step Galerkin solver takes one backward Euler step before BDF2 and targets a relative residual of $10^{-13}$.')
    rule='Fibonacci' if square else 'product Gauss'
    tol=math10(m['tolerances'][0])
    settings(t,'Centered CN (CC) or upwind Euler (UB)',
             f"Rotated coordinate network, width {c['width']} of {512 if square else 1024}. {m['tests']} sine tests, {m['points']:,} {rule} points",
             f"LSPG, {c['steps']} CN steps of {dt(c)}",
             ['Newton and BiCGStab with sine-transform diffusion inverse',f'Adaptive LM, stationarity {tol}'+(', residual option '+math10(m['tolerances'][1]) if square else '')],
             ['E0 refined CC, scored on '+('$257^2$ nodes' if square else '$63^3$ interior nodes'),
              f"Tight Galerkin BDF2, {c['steps']*16} steps at the same width and rule"])
    add('**Code, design and paper**')
    add(('`mr-burgers2d/engines.py` draws the bump. `jcp-combined/c2common.py` fixes the linear grid at 256 intervals here. The paper’s `05-burgers.tex` width test uses full-node stencil advection, same-step truth and counts initialization. Its `imp-benchmarks.tex` headline uses a fixed $63^2$ lattice for advection and evolved times. The timing replay uses Fibonacci integration and a finer independent truth. The paper’s full-node test-count sweep is separate.' if square else
         '`jcp-combined/vendor/quad3d/vendor/paper-b3d/vendor/b3d_common.py` draws and normalizes the blobs. `c3common.py` completes the sine eigenvalue group on a grid of 64 intervals. The paper’s `imp-appendix.tex` uses a width-512 parent and switches to fixed sweeps after startup. The replay uses the width-1024 parent and adaptive iterations throughout. The convergence study tests fixed and adaptive paths. Its first-order timing path is separate.')+
         ' The family agrees with `imp-benchmarks.tex`. Its sign-upwind backward Euler benchmark differs from the centered reference and analytic model advection here. [burgers.py](burgers.py), [dirichlet.py](dirichlet.py) and `jcp-combined/t2core.py` implement the cost-split settings. The reference uses nonlinear and linear tolerances $10^{-10}$ and $10^{-9}$, compared with $10^{-8}$ and $10^{-7}$ for the timed standard solves.')
    historic(t,'**Different accuracy settings.** The [convergence study](../conv-complexity/REPORT.md) reports the fine-step Galerkin estimate above. The timed row changes the solver, step count, reference, scoring nodes and cohort. These changes are confounded.'+(' Its accuracy cohort includes development and validation cases.' if square else ' The smaller timing median cannot establish improved accuracy.'))
    gallery(t)

def fluid(t):
    c,o,r=setup(t)
    hard=t=='hard'
    shear=t=='shear'
    m=o['setup']
    if hard:
        add('## Navier-Stokes 3D')
        add(f"**Family B uses a learned coefficient map.** At the same width the prior full-cohort median was {pct(o['accuracy'][0])} at the requested outputs and {pct(cfg['dense'])} when checked every 0.01. Output spacing matters even with the same model.")
        add(r"""In the unforced periodic unit cube,

$$
u_t+(u\cdot\nabla)u=-\nabla p+\nu\Delta u,\qquad \nabla\cdot u=0.
$$

Let $c_\pm=c\pm d(1,1,1)/(2\sqrt3)$, $b_-=(0,0,1)$ and $b_+=(1,1,0)/\sqrt2$. Use

$$
P_\pm(x)=\exp\!\left[8\sum_j\{\cos(2\pi(x_j-c_{\pm,j}))-1\}\right],\qquad
u_0=\mathcal P\left[0.1\{\nabla P_-\times b_-+\gamma\nabla P_+\times b_+\}\right].
$$

The projection $\mathcal P$ removes divergence and unresolved modes. The center is uniform in the cube, separation $d$ uniform on $[0.06,0.12)$, strength $\gamma$ uniform on $[0.6,1.4)$ and viscosity log-uniform on $[0.0005,0.0025]$. Outputs are $t_j=0.04j$ for $j=0,\ldots,5$ through $T=0.2$.""")
        std='Divergence-free Fourier velocity with a strict two-thirds cutoff'
        encode='Center the velocity by its circular energy centroid. Project on the POD bank, select the closest stored coefficient example and refine its code with twelve damped sweeps.'
        solve='Advance the latent variables and translation by minimizing the weighted midpoint residual. The head maps the code to coefficients. Accumulate displacements and Fourier shift the decoded field.'
        model=f"Centered POD, width {m['rank']}. Head with {m['k']} inputs and hidden width {m['width']}, plus three shifts. {m['M']} transverse Fourier tests. Offline products on {grid(cfg['pad'],3)} padded nodes"
        algorithm=f"{m['iters']} damped Gauss–Newton sweeps per step, fixed budget"
        floor=[f"Spectral {grid(c['ref'][0],3)}, {cfg['cube']['refsteps']} steps, Fourier restriction to {grid(c['side'],3)}",'Same head, steps and tests, full cohort. Primary reference provisional']
    else:
        if not shear:
            add('## Navier-Stokes 2D')
            add(r"""Both flows have zero mean and no forcing on the periodic unit square. The standard spectral solver advances vorticity $\omega$. The comparisons use velocity $u$.

$$
\omega_t+\nabla\cdot(u\omega)=\nu\Delta\omega,\qquad
u=(\psi_y,-\psi_x),\qquad -\Delta\psi=\omega .
$$""")
        add('### '+names[t])
        v=cfg['shear' if shear else 'pair']
        if shear:
            add(r"""The largest differences follow the thin boundaries between opposing streams. The second component shows the transverse perturbation. With $X=x-c_x$ and $Y=y-c_y$,

$$
u_0=\left(\tanh\frac{\sin(2\pi Y)}{2\pi\delta},
a\sin(16\pi X)+b\sin(32\pi X)\right),\qquad\delta=0.00225 .
$$

Draw independent uniforms $c_x\in[0,1/8)$, $c_y\in[0,1)$, $a\in[0.06,0.10)$ and $b\in[-0.035,0.035)$. Viscosity is log-uniform on $[1.6,3.2]\times10^{-5}$. The timing outputs are $t_j=0.008j$ for $j=0,\ldots,5$ through $T=0.04$. The accuracy study checks every $0.002$.""")
            encode='Use the first harmonics on a strip of width $1/8$ to recover the two translations. Align the field and project onto the sine bank.'
            solve='Keep that translation fixed by symmetry, solve for coefficients, mask frequencies at or beyond Nyquist and tile the inverse transform across the square.'
            model=f"Odd Fourier velocities, width {c['width']}. {m['M']:,} paired tests, {m['M']//2:,} active rows compressed to {m['rows']} by QR. Shifted strip rule, {c['rule']**2//16:,} points"
            floor=['Same strip truth Fourier-restricted to side '+str(v['output'])+', dense window',f"LSPG, {cfg['pod_steps']} steps, tight solve on the original bank"]
        else:
            add(r"""Two smooth vortices rotate together. The position parameter is uniform in the square. Let $c_\pm=c\pm d(1,1)/(2\sqrt2)$ and set

$$
\psi_0=0.2(P_-+\gamma P_+),\qquad
P_\pm(x)=\exp\!\left[2\sum_j\{\cos(2\pi(x_j-c_{\pm,j}))-1\}\right].
$$

Separation $d$ is uniform on $[0.12,0.24)$, relative strength $\gamma$ uniform on $[0.6,1.4)$ and viscosity log-uniform on $[0.002,0.01]$. Outputs are $t_j=0.04j$ for $j=0,\ldots,5$ through $T=0.2$.""")
            encode='Recover a circular centroid from kinetic energy. Shift the input to that center and project the transverse Fourier components onto the learned bank.'
            solve='Advance both translations and the coefficients together. Rotate the modes back and invert the Fourier series to recover both velocity components.'
            model=f"Fourier velocities from a learned potential, width {c['width']}. {m['M']} sine and cosine tests, product Gauss with {c['rule']**2:,} points"
            floor=['Same spectral reference, all its nodes',f"LSPG, {v['steps'][-1]*4} tight steps. Common valid subset"]
        std='Spectral vorticity, strict two-thirds cutoff'+(' on one repeating strip' if shear else '')
        algorithm=f"LM, stationarity {math10(v['prod'])}, cap {v['maxiter']}"
    steps([('Evaluate the projected rotational nonlinearity. Start with an implicit diffusion predictor and a CN/Heun correction.' if hard else
           'Take the curl and discard modes with $3\\max_i|k_i|\\ge N$. Start with Euler advection. Recover velocity by Fourier inversion.' if not shear else
           'Transform the base profile from the high-resolution input and add the two exact transverse harmonics. Start the dealiased strip calculation with Euler advection.'),
          'Use CN diffusion and two-step Adams–Bashforth advection. Invert the linear factors mode by mode.'+(' Repeat the strip eight times for output.' if shear else '')],
          [encode,solve])
    if hard or not shear:
        add(r"""The reduced midpoint equation uses the increment in coefficients and a displacement $\delta$ over one time step $h$. Write $A$ for the tested bank, $L$ for its diffusion matrix, $T$ for the tested rotational advection and $D_j$ for a tested spatial derivative. With $b=(a^++a)/2$, the solver reduces the length of

$$
R=A(a^+-a)+h[\nu Lb-T(b,b)]-\sum_j\delta_j D_j b.
$$""")
        if hard:
            add(r"""Here $a^+$ is constrained to the output of the learned map. Each test row is divided by $1+h\nu\lambda/2$ for that mode’s positive Laplacian eigenvalue $\lambda$. The step code uses Cholesky solves with diagonal damping $10^{-6}$ times the diagonal of the normal matrix. See `unified-head-span/hard/ns3d-shift/shift_rom.py` and `ns3d-shift-head/head_rom.py`.""")
        else:
            add(r"""The pair uses the unweighted residual. For the shear layer below, $\delta=0$ and QR reduces the number of equations. The accuracy studies also solve Galerkin equations by Newton iteration. The matched width comparisons in the tables use LSPG.""")
    if not hard:
        add(f"The shortest allowed prefix of tests has to capture at least {pct(v['energy'])} of each bank column’s squared norm. The minimum coverage here is {pct(m['seen'])}. The fine-step LSPG check uses stationarity tolerance {math10(v['tight'])}.")
    if shear:
        add('The timed solver list includes both the full-square Fourier solver and the repeating strip. The strip compresses the horizontal domain using symmetry. The reference starts from the restricted input profile, while the timed solvers start from values sampled on their own grids.')
    settings(t,std,model,f"LSPG midpoint, {c['steps']} steps of {dt(c)}",
        ['Direct Fourier inversion. Timed FD variants use FFT, CG or multigrid CG',algorithm],floor)
    add('The [finite-difference comparators](periodic.py) place every velocity component on the same uniform grid. Centered differences form the curl and the rotational advection term. After an Euler start, the solvers use AB2 for advection and CN for diffusion. A pressure correction on interleaved subgrids projects the velocity to zero discrete divergence at initialization and after each step.')
    add('**Code, design and paper**')
    if hard:
        add(f"`unified-head-span/hard/ns3d-hard/hard_fom.py` agrees with the family in `imp-appendix.tex`. The paper uses a spectral reference at $192^3$ with 800 steps truncated to $128^3$. Its `04-navier-stokes.tex` and `imp-benchmarks.tex` now emphasize a span built from 21 frames. The [timed implementation](fluids.py) and `conv-ns3d/v2/engine.py` retain the six-frame bank with a head and a fixed 128-grid input map. Their 584 tests use the archived tensor, separate from the convergence lane’s shifted quadrature sweep. An input FFT and dense output still touch the grid. The time per query cannot be assigned to the newer span.")
        msg='**Different comparison.** The [accuracy table](../conv-ns3d/v2/MATCHES.md) prints a fractional error converted here to percent. More cases, a finer time reference and a different scoring lattice separate that comparison from this replay. Its high-frequency check failed initially and a later refinement passed. The original timed spectral solver also returned nonfinite fields on the largest sizes. Those cells stay rejected.'
    else:
        add(f"The [timing adapter](fluids.py) uses `conv-ns2d/{'v3' if shear else 'v2'}/flow.py`, `bank.py` and `reduced.py`. The matching design agrees on the family. The paper’s planar cylinder is a different boundary-value problem. Neither periodic planar family appears in that benchmark.")
        if shear:
            add(f"The notes describe two moving shifts for planar flow. Here both phases stay fixed after encoding. The reference uses a spectrally restricted {v['input_grid']}-point base profile, while the timed model samples the native grid. Coarse projections can alias and the decoder masks unresolved modes. The width study's replacement POD bank gave {cfg['pod']} at this width. That bank was never timed in cost-split.")
            msg='**Different window and settings.** The [shear study](../conv-ns2d/REPORT.md) value is the later fine-step check on the original learned bank. The timing row uses fewer cases, steps, scoring nodes and output times.'
        else:
            add(f"The meeting notes call these Gaussian vortices and give the pilot training count. The code uses periodic cosine potentials, with {v['train_count']} training trajectories in v2. The cost-split FD implementations use collocated velocity. The earlier accuracy study also used an Arakawa vorticity discretization, a different FD method.")
            msg='**Different settings.** The [vortex study](../conv-ns2d/REPORT-v2.md) used the fine-step extension and its common valid subset. The timed model uses fewer steps, a looser tolerance and a smaller cohort.'
    historic(t,msg)
    if hard:add('The mid-plane misses the core of some translated vortices. The extra plane passes through the strongest initial first-component magnitude. The line cut follows a fixed row through the strongest initial point on the mid-plane.')
    gallery(t)
def kinetic_intro():
    add('## Vlasov-Poisson 4D')
    add(r"""Two coordinates describe position and two describe velocity. The unknown $f$ is the electron distribution. The fixed positive ion background has density one. The code calls the electron number density $\rho=\int f\,dv$. The net charge is $1-\rho$. Both are plotted.

$$
f_t+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\rho .
$$

Write $z=Kx$. Position is periodic on $[0,2\pi/K)^2$. Velocities lie in $[-6,6)^2$ with periodic translations. Using uniform left endpoints and $N_v$ points per velocity axis, the implemented symbols are

$$
\rho=(12/N_v)^2\sum_{i,j}f_{ij},\qquad
\widehat E_\ell=\frac{i\widetilde\ell}{K\lVert\ell\rVert^2}\widehat\rho_\ell
\quad(\ell\ne0),\qquad \widehat E_0=0 .
$$

The gradient sets each unpaired Nyquist component of $\widetilde\ell$ to zero. The Laplacian keeps its full squared frequency. Removing the mean in Poisson allows for the small mass discrepancy from velocity truncation. Define

$$
G_s(v)=\frac{e^{-v^2/(2s^2)}}{\sqrt{2\pi}s},\quad F(v)=H(v_1)H(v_2),\quad
e=\max_{j>0}\frac{\lVert f_j-f_j^{\rm ref}\rVert_2}{\lVert f_j^{\rm ref}-F\rVert_2},\quad
\mathcal E=\tfrac12\operatorname{mean}_x \lVert E\rVert^2 .
$$

The denominator measures the ripple, so two almost identical distribution plots can conceal a large relative error. Color scales for each difference column are independent. Slices hold $x_2=0$ and the stated $v_2$ fixed. Output times use the physical simulation clock.

**Rates against linear theory.** For an axis wave, integrate out the second velocity. Linearizing the equation about the uniform mixture with equal component weights gives the dispersion relation below. Use the infinite-velocity Gaussian approximation, with $\mu_b$ the component centers and $s$ their common standard deviation.

$$
1+\frac{1}{B k^2s^2}\sum_{b=1}^B[1+\zeta_b Z(\zeta_b)]=0,\quad
\zeta_b=\frac{\omega/k-\mu_b}{\sqrt2 s},\qquad Z(\zeta)=i\sqrt{\pi}\,w(\zeta).
$$

Here $w(z)=e^{-z^2}\operatorname{erfc}(-iz)$ is the Faddeeva function. Under $e^{i(kx-\omega t)}$ the amplitude rate is $\gamma=\operatorname{Im}\omega$. The dotted line has the theoretical energy slope $2\gamma$ and a vertical offset chosen to touch the observed envelope. It does not predict the initial amplitude. [audit.py](audit.py) solves for the oscillatory damped root or the purely growing root at each case’s $k$.

On Landau, fit the signed fundamental cosine amplitude of the density to $e^{\gamma t}(A\cos\omega_r t+B\sin\omega_r t)$ from $t=3$ through $16$. On two-stream, halve the least-squares slope of $\log\mathcal E$ from $8$ through $16$. The reference and both model settings supply samples every $0.25$. The rates are finite-window diagnostics per unit time. The nonlinear beam test has several oblique waves and no single-mode rate claim.""")
def kinetic(t):
    c,o,r=setup(t)
    beam=t=='beam'
    g=cfg[t]
    setup0=o['setup'][0]
    add('### '+dict(landau='Landau damping',stream='Two-stream growth',beam='Nonlinear cold beams')[t])
    if beam:
        add(f"The median peak error is **{med(t)}**. Even the worst case finishes at {pct(o['maximum'])}. The thin velocity peaks and high spatial frequencies are visible in the positive-beam detail. Field energy falls during this short transient.")
        add(r"""Here $K=k/13$. The product equilibrium has four cold populations. Use

$$
H(v)=\tfrac12[G_{0.128}(v-3)+G_{0.128}(v+3)],\quad
f_0=F\left[1+a\sum_{q\in Q}\cos(q\cdot z)\right],\quad
Q=\{(12,1),(1,12),(13,-2),(-2,13)\}.
$$""")
        lo,hi=g['box']
        add(f"Draw $a$ uniformly on $[{lo[0]},{hi[0]})$ and $k$ independently on $[{lo[1]},{hi[1]})$. Evolved outputs are $t_j={c['T']/c['outputs']:g}j$ for $j=1,\\ldots,{c['outputs']}$ through $T={c['T']}$. The original short output window uses the middle and last frames. The primary score here uses all evolved frames.")
    else:
        if t=='landau':
            add('The field oscillates under a decaying envelope. Where the energy approaches zero, small phase errors move the minima. The fine-step run follows the reference much more closely.')
            add(r'Use a Maxwellian $H(v)=G_1(v)$.')
        else:
            add('After several early oscillations the field grows. The finite-window reference grows more slowly than the linear eigenmode. Both models follow this transient closely in field energy. The distribution errors still separate them.')
            add(r'Use $H(v)=\tfrac12[G_{0.65}(v-1.9)+G_{0.65}(v+1.9)]$. This makes four velocity peaks in the two-dimensional velocity plane.')
        lo,hi=g['lo'],g['hi']
        add(r'Use $K=k$ and $f_0=F(1+a\cos z_1+a\cos z_2)$.'+
            f" Each row draws independent uniforms $a\\in[{lo[0]},{hi[0]})$, $k\\in[{lo[1]},{hi[1]})$. Evolve to $T={c['T']}$. The timing calls return $t=8,16$. The accuracy comparison and gallery also include $4,12$.")
    steps(['Start from the analytic distribution. Drift for half a time step by shifting Fourier phases in position.',
           'Integrate over velocity, invert Poisson by FFT, kick velocities by the electric field and finish the drift. Adjacent half drifts can be combined.'],
          ['Encode the ripple analytically from its amplitude. The bank represents $g=f-F$. Select product tests by energy and orthogonalize the tested map by QR.',
           'Integrate the weak transport terms by parts. Advance the coefficients by implicit CN and fixed-point updates. Contract the ordered core with the spatial and velocity factors, then restore $F$.'])
    add(r"""The time derivative of the coefficient vector has the form

$$
\dot c=K Lc+K^{-1}\{Jc+H_{\rm quad}(c,c)\}.
$$

Here $L$ represents drift, $J$ the field acting on equilibrium and $H_{\rm quad}$ its action on the ripple. The projection uses at least four tests per column and covers at least 98% of each column’s energy. The shifted tensor rule starts 0.375 cell off the grid on each axis.""")
    if not beam:
        add(r"""In the archived centered-difference variant the drift and kick replace each integer frequency $\ell$ on a side of length $N$ by $N\sin(2\pi\ell/N)/(2\pi)$. The field still uses the same spectral Poisson solve. The reference uses the Fourier transport frequencies with the unpaired Nyquist mode removed.""")
    basis=('Learned spatial and velocity factors with cardinal Fourier interpolation' if beam else 'Fourier position modes through total degree two and shared neural velocity factors')
    base=f"{basis}, width {c['width']}. {setup0['M']:,} "+('learned' if beam else 'Fourier')+f" product tests, {setup0['m']:,} points"
    base+=f" ({grid(c['rule'],4)})" if beam else f" ($7^2\\times{c['rule']}^2$)"
    settings(t,'Periodic spectral Strang'+(' with real FFT alternative' if beam else ' or centered-symbol Strang'),
             base,f"Galerkin CN, {c['steps']} steps of {dt(c)}",
             ['Explicit split flows, direct FFT Poisson','Dense linear inverse plus fixed point, tolerance '+math10(r['arms'][0][-1])+', cap 60'],
             ['Same nonlinear reference and all evolved frames','Same bank, rule and step count'] if beam else
             [f"Same truth on all {grid(c['side'],4)} nodes at four times",f"{c['accurate_steps']} steps, tolerance {math10(g['tolerances'][-1])}, same width and rule"])
    add('**Code, design and paper**')
    if beam:
        add('The [beam solver](beam/physics.py) and [bank](beam/neural.py) agree with `vlasov4d-large/DESIGN-v2.md` on the initial waves, duration and reference. Its four-axis rule uses factorized contractions. The point count describes the full tensor product evaluated through smaller factors. The conventional output window and the full comparison window are different. The current manuscript has no plasma benchmark.')
        msg='**Separate study.** The printed result comes from `vlasov4d-large/REPORT.md`, registered nonlinear v2. It is limited to the narrow amplitude and wavelength range and short duration above. The earlier near-linear family is outside this comparison.'
    else:
        add('`vlasov4d/physics.py` and `neural.py` agree with the long-horizon [design](../vlasov4d/DESIGN-v2.md). The pilot’s amplitude range and horizon were superseded. The cost-split [adapter](plasma.py) returns fewer times and uses a smaller scoring lattice. The accuracy study’s separate matched-cost benchmark scores only the final field. The current manuscript has no plasma benchmark.'+
            (' The largest absolute difference across all Landau checkpoint arrays is '+format(fields[t]['upstream']['checkpoint_max_gap'],'.1e')+'. The weights agree to numerical precision.' if t=='landau' else ' The two-stream checkpoint files are byte-identical.'))
        msg='**Different accuracy settings.** The [accuracy report](../vlasov4d/REPORT.md) uses all test rows, all nodes and more outputs. The controlled runs below isolate step count and then tolerance. Reloading the accuracy checkpoint only checks consistency. It supplies no independent test of different weights.'
    historic(t,msg)
    if not beam:
        add('#### What changed the answer')
        labels=['Timed settings','Only increase steps','Then tighten tolerance']
        rows=[]
        for label,(arm,idx,n,tol) in zip(labels,r['arms'][:-1],strict=True):
            rows.append([label,n,math10(tol),*map(lambda v:pct(v,7),o['ablations'][arm])])
        table(['Cumulative change','Steps','Tolerance','Timing score, first four','Full score, first four','Full score, all six'],rows)
        delta=abs(o['ablations']['tight'][0]-o['ablations']['steps'][0])*100
        add(f"Keeping the timing score definition fixed, the step change alone gives **{corrected(t)}**. Tightening tolerance then changes the median by {pp(delta)} percentage points. Columns change scoring nodes and times together, then add cases. No timing for a more accurate model is inferred.")
        table(['Case','Wave number','Linear rate','Reference fit','Timed model fit','Accuracy model fit'],[
            [i,f"{r['parameters'][i][1]:.6f}",f"{o['items'][i]['rates']['ref']['theory']:.5f}",
             *[f"{o['items'][i]['rates'][a]['rate']:.5f}" for a in ('ref','timed','accuracy')]] for i in c['gallery']])
        gap=[abs(o['items'][i]['rates']['ref']['rate']/o['items'][i]['rates']['ref']['theory']-1) for i in c['gallery']]
        add(f"The reference rate differs from the linear prediction by {pct(min(gap),3)} to {pct(max(gap),3)} across these cases. "+('The growth window still includes oscillations. The fitted rate describes that finite transient.' if t=='stream' else 'The fit uses the signed wave to avoid fitting logarithms at energy zeros.'))
    add(f"Velocity slice at $v_2={o['items'][0]['v2']:g}$. "+('The detail magnifies the positive beam in addition to the full velocity range.' if beam else 'The extra ripple view subtracts the same equilibrium from both fields. Error curves use all four accuracy outputs on the full grid for both model settings.'))
    if t=='stream':
        add("Each ripple row has one common field scale and separate difference scales. Compare the printed limits to see the amplitude growth across time.")
    gallery(t)
def control_tables():
    add('### Negative controls by case')
    add(f"""**Post-run correction A2.** We withdraw the earlier claim that all controls discriminate. The original rule could accept a small change at one time even when the wrong and correct peaks were almost identical. We now require each wrong peak to be at least **{threshold:g}×** the correct peak. This descriptive threshold asks for at least a doubling. It was chosen after seeing the results.

Take the maximum of each error trajectory over the same positive times, then divide the wrong peak by the true peak. For Burgers and the fluids we compare the current model with the next reference and use that reference’s initial norm. For plasma we compare the other model with the current reference. The first four weak-wave cases cycle within the timing cohort. Additional cases use the next case modulo the full cohort. The time control rotates model outputs one frame forward with wraparound.

**{failures} of {checks} paired checks fail** across the archived settings. Both failures are case swaps for the same trajectory, one on each scoring lattice. Every time shift passes. We count the identical cold-beam scoring paths once. The checkpoint replays below repeat the accuracy setting to check reproducibility.""")
    add(control_note())
    for t in names:
        o=A[t]
        begin(f"{names[t]} · all cases and controls · {o['failed_controls']} failed checks")
        arms=[(None,None,None,None)]
        if t in weak:
            _,_,raw=setup(t)
            arms=raw['arms']
            labels={'timed':'Timing','steps':'More steps','tight':'Tighter tolerance','accuracy':'Checkpoint replay'}
            add(r"Sampled means $16^4$ at $t=8,16$. Full means $64^4$ at $t=4,8,12,16$. The extra cases were re-scored on both lattices. Only the original timing cases enter the sampled headline.")
        for arm,_,steps_,tol in arms:
            if t in weak:
                add(f"**{labels[arm]}** · {steps_:,} steps · tolerance {math10(tol)}")
            rows=[]
            for it in o['items']:
                for g in it['controls']:
                    if arm and g['arm']!=arm: continue
                    label={'sample':'Sampled','full':'Full','score':'Scoring nodes'}[g['lattice']]
                    rows.append([it['case'],g['other'],label,pct(g['peak'],5),
                                 pct(g['swap_peak'],5),factor(g['swap_ratio']),
                                 pct(g['shift_peak'],5),factor(g['shift_ratio']),
                                 'Pass' if g['passed'] else '**FAIL**'])
            table(['Case','Other ID','Grid','True peak','Swapped peak','Swap ratio','Shifted peak','Shift ratio','Control gate'],rows)
        end()

def verification():
    add('## Verification')
    add(f"""All {len(A)} completed jobs reproduced their frame scores. The revised negative controls are assessed separately below. The {len(failed)} earlier jobs failed before saving their first case because the field and the iteration counts used the same archive key. Amendment A1 renamed the diagnostics. No scores were retained from the failed jobs. Total allocation was {seconds:,} GPU-seconds ({seconds/3600:.4f} GPU-hours), including {sum(j['seconds'] for j in failed)} failed GPU-seconds.

Jobs ran on Tufts under `problem-gallery`. All accepted logs show `jax_backend=gpu`, float64 and highest matmul precision. Some nodes logged CPU affinity warnings. This study makes no performance estimate. Manifests and scheduler records accompany each job. All job directories were removed after checksum verification. The checked source is `{A['b2']['commit']}`. The paper comparison uses `{cfg['paper']}`.

**Independent checks.** The spatial jobs read the saved coefficients back, used host evaluations of the coordinate networks or independent Fourier synthesis, and rescored the arrays. A second pass compared both fields to the original cost-split samples. Phase-space jobs reopened the saved coefficients, evaluated the learned factors independently in NumPy and accumulated direct differences over spatial blocks of the full reference. The archive retains block sums, slices and densities in place of entire four-dimensional trajectories. The local pass rechecks each block-based score and both controls. Recreating the entire reference requires the cluster run.

The worst normalized replay discrepancy was {pp(replay)}, below the $10^{{-8}}$ tolerance. The archive and replay discrepancies are fractions, without the percentage multiplier.""")
    frames={key:sum(x['frames'][key] for x in fields.values()) for key in ('slice','density')}
    gap=max(max(x['maximum_absolute_gap'].values()) for x in fields.values())
    add(f"An [additional offline check](verify_fields.py) reconstructed {frames['slice']} model slices and {frames['density']:,} model density frames across all plasma settings from the saved coefficients and frozen weights. The [largest absolute discrepancy](checks/fields.json) was {pp(gap)} in simulation units.")
    table(['Family','Job','GPU','Seed','Replay max','Swap ratio min','Shift ratio min','Archive gap max'],
          [[names[t],f"[{A[t]['job']}]({Path(A[t]['folder']).parent}/logs/{A[t]['job']}.out)",A[t]['gpu'].removeprefix('NVIDIA '),plan[t]['seed'],
            pp(A[t]['replay']),factor(A[t]['swap_ratio']),factor(A[t]['shift_ratio']),pp(A[t]['historical'])] for t in names])
    control_tables()
    begin('Attempts, code and data')
    table(['Attempt','Job','Status','GPU-seconds'],[[j['name'],j['job'],j['state'],j['seconds']] for j in jobs])
    add("""[Plan and checksums of the input scores](plan.json) · [independent score and rate data](checks/audit.json) · [source comparison](checks/context.json) · [collection script](cluster/collect.sh) · [reproduction instructions](README.md)

Each result JSON gives full precision settings, parameters, case IDs, job, device, code commit, grid, width, time steps, quadrature and source history. Input manifests identify the exact archived files. The B job verifies its external bank and head against the source hashes. No model was trained. The [cost-split report](../cost-split/REPORT.md) and its primary jobs supply all historical ladder entries. Historical comparisons are distinct from the plotted replays.""")
    end()
def summary():
    add('## One-page summary')
    add('**All same-setting error scores reproduced.** Columns headed “printed” and “replay” use the same cases and score. The separate accuracy column uses each study’s own metric. All percentages are provisional against finite references. No cross-family ranking or matched-time claim follows.')
    notes=['Different solver, truth and cohort','Different solver, truth and cohort','Fewer steps and cases','Fewer outputs and steps',
           'Same head, different reference and cases','Shorter march and sampled score','Shorter march and sampled score','Separate nonlinear study']
    table(['Family','Width','Steps','Printed','Replay','Worst','Accuracy study','Why the columns differ'],
      [[names[t],plan[t]['width'],plan[t]['steps'],old(t),med(t),pct(A[t]['maximum']),fact(t),why] for t,why in zip(names,notes)])
    add(f"At {plan['stream']['steps']} steps, Landau measured **{pct(A['landau']['median'],3)} sampled / {pct(full('landau'),3)} full** and two-stream **{pct(A['stream']['median'],3)} sampled / {pct(full('stream'),3)} full**. Sampled covers the four timed cases at two outputs. Full covers six cases at four outputs.")
    add(upstream_note())
    add(control_note())
    add(f"The weak-wave accuracy replays gave {fine('landau')} on Landau and {fine('stream')} on two-stream. The original timing curves cannot be described as time to reach one percent. All primary timed families used different error levels on the two sides. The beam row comes from the large-grid study.")
    add('## Glossary')
    add(r"""- **Case, seed, ID and cohort.** A case is one initial field and parameter set. A seed regenerates a table of inputs. The ID is its zero-based row. A cohort is a group of rows. Held-out means excluded from training.
- **Side, grid, mesh and score nodes.** Side counts samples per axis, or intervals between walls for Burgers. A grid or mesh is the whole array. Score nodes are the common locations used to compare answers. A strip is one repeated part of a periodic square.
- **Rank and parameters.** Easy and worst mean the smallest and largest archived peaks. Middle denotes the lower middle rank. In the input tables, $c$ is a center, $w$ a width, $d$ a separation, $\nu$ a viscosity and $\gamma$ a relative vortex strength. Each blob is one Gaussian bump with weight $\rho$. The symbols $a$ and $b$ specify amplitudes. A wave number $k$ sets spatial frequency.
- **Step, frame, output and peak.** A step advances the state once. A frame is a saved state. Outputs are requested frames. Peak is the largest error over included times. Worst is the largest peak over cases. Median is the middle of the sorted peaks. An outlier exceeds three times that median.
- **Printed, archived and replayed.** Printed is the rounded source median. Archived is the score from a particular saved run. Replay is a new calculation with that run’s settings. A dash indicates an absent or unrepeated comparison. Provisional refers to uncertainty in the numerical reference.
- **Bank, span, coefficients, width and head.** A bank stores reusable shapes. Their weighted sums form a span. Coefficients are the weights. Width counts shapes used. A head turns a shorter list of latent variables into coefficients. POD finds shapes by decomposing training snapshots into orthogonal directions. A checkpoint is the stored trained model.
- **Projection, tests, residual and quadrature.** Projection fits a field in a smaller space. A residual measures the equation left unsatisfied. Tests average that residual against smooth patterns. Quadrature approximates integrals by weighted samples. Off-grid samples are independent of the requested display grid. A tensor stores interactions among shapes. QR makes directions orthogonal and isolates a triangular solve.
- **Galerkin and LSPG.** Galerkin enforces the projected equation in the trial directions. Least-squares Petrov–Galerkin minimizes squared tested residuals for a discrete time step. The model columns describe this small solve. Encoding and decoding convert between fields and coefficients.
- **CC, UB, CN, AB2, BDF2 and Strang.** CC uses centered differences and Crank–Nicolson time averaging with damped startup. UB takes the upstream difference with backward Euler. AB2 extrapolates from two advective terms. BDF2 is an implicit two-step backward difference. Strang splits transport into two half drifts around a full electric kick. Centered Strang uses the finite-difference transport symbol.
- **FD, FFT, spectral and Nyquist.** Finite differences combine neighboring values. The fast Fourier transform changes between samples and periodic waves. Spectral methods differentiate waves by frequency. Nyquist is the highest resolvable frequency. Dealiasing removes high modes before they fold into lower ones. CNAB2 combines CN and AB2. Strip is the repeating-domain spectral solve.
- **Newton, Gauss–Newton and LM.** Newton solves a linear approximation at each iteration. Gauss–Newton uses a least-squares approximation. Levenberg–Marquardt adds damping. Stationarity measures the remaining slope. A fixed point repeats an update until its residual is small. A tolerance is a stopping threshold.
- **BiCGStab, CG, MGPCG and FD-FFT.** These are ways to solve linear equations. BiCGStab handles nonsymmetric systems. Conjugate gradients (CG) uses symmetry. MGPCG uses coarser grids to improve CG. A preconditioner makes the linear solve easier. FD-FFT inverts the discrete equations using Fourier modes.
- **Vorticity, density and rate.** Vorticity measures local rotation. A streamfunction generates divergence-free velocity. The plasma ripple is departure from the background distribution. A negative amplitude rate means damping and a positive rate means growth. A logarithmic axis gives equal space to equal ratios.
- **Linear rate and fitted rate.** Linear theory predicts growth or decay of a tiny wave in isolation. A fit estimates that rate from a finite time series. The timed and accuracy fits use the settings of the respective historical studies. In the cumulative comparison, each row keeps the preceding changes. Full scores include every grid point and every accuracy output. Timing scores use the smaller historical sample.
- **Reference, E0 and Richardson extrapolation.** A reference is a separate numerical approximation. E0 identifies the earlier refined Burgers reference. Richardson extrapolation estimates remaining error from changes as the grid and step shrink.
- **Job, GPU, commit and gates.** A job is a scheduler allocation on one graphics processor. GPU-seconds measure allocated time. A commit pins code. Replay max is the largest normalized reconstruction or score disagreement. Swap and shift minima are the smallest ratios of a deliberately wrong peak to its correct peak. The other ID identifies the substituted reference or model. A failed ratio means the wrong pairing changes the peak too little to identify the mistake reliably. Archive gap is the largest absolute change from source frame errors. A checksum detects altered files.""")
def entry():
    rows='\n'.join(f"- {names[t]} · {med(t)} median, {pct(A[t]['maximum'])} worst, {A[t]['outliers']} outlier{'s' if A[t]['outliers']!=1 else ''}. Job {A[t]['job']}." for t in names)
    return f"""## 2026-12-19

### Problem gallery · regenerated fields and score checks

Branch `exp/2026-12-19-problem-gallery`, `experiments/problem-gallery/REPORT.md`, registered in `DESIGN.md`. Tufts `problem-gallery`, successful source `{A['b2']['commit']}`. {len(jobs)} jobs used {seconds} GPU-seconds ({seconds/3600:.4f} GPU-hours). The first {len(failed)} jobs ({', '.join(j['job'] for j in failed)}) failed on duplicate output keys. Retried unchanged science after A1. Checksummed, collected and removed every job directory. No training or new timings.

{count} case trajectories, {sum(len(c['gallery']) for c in plan.values())} illustrated, {len(figs)} PNGs. Provisional errors against finite references at the selected cost-split meshes, plus the nonlinear study’s dense score.

{rows}

Largest historical score gap {pp(worst)} and replay discrepancy {pp(replay)}. Correct the one-percent interpretation of the old timing figure. At fixed cases, weights, tolerance and scoring nodes, increasing steps from {plan['landau']['steps']} to {plan['landau']['accurate_steps']} reduced Landau to {corrected('landau')} and two-stream to {corrected('stream')}. On the original accuracy protocol the replays gave {fine('landau')} and {fine('stream')}. Including the initial fit raises square Burgers to {pct(A['b2']['inclusive'])}. The family B timing uses the head, whereas the manuscript now emphasizes a denser span.

**Post-verification correction A2.** The earlier blanket control pass is withdrawn. Requiring both wrong peaks to reach {threshold:g}× the true peak flags {failures} of {checks} comparisons. {control_note()}

At the timed step count, the full six-case scores were {pct(full('landau'),3)} and {pct(full('stream'),3)}. Full 4D references were streamed. Jobs {A['landau']['job']} and {A['stream']['job']} supply block sums. Independent re-scoring against upstream `r2l` and `r2t` checks the sampled fields. The checkpoints agree to numerical precision, so loading them again only tests consistency. The corrections used archived data and no new jobs.

Open work includes cost at matched accuracy, timing the current paper model and longer nonlinear validation. The growth-rate fit is a short transient. No speed claim or numerical score was withdrawn in this replay. The coordinator can append this entry to the canonical log.
"""
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--check',action='store_true')
    check=arg.parse_args().check
    intro()
    for t in ('b2','b3'):burgers(t)
    for t in ('easy','shear','hard'):fluid(t)
    kinetic_intro()
    for t in (*weak,'beam'):kinetic(t)
    verification()
    summary()
    assert figs=={str(p.relative_to(D)) for p in (D/'figures').glob('*.png')}
    for name,text in [('REPORT.md','\n\n'.join(s)+'\n'),('LAB-LOG-ENTRY.md',entry())]:
        dest=D/name
        if check:
            if dest.read_bytes()!=text.encode():raise SystemExit(f'stale {name}')
        else:dest.write_bytes(text.encode())
        print('checked' if check else 'wrote',name,len(text.encode()),'bytes')
if __name__=='__main__':main()
