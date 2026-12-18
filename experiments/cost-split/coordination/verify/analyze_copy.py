"""Validate a single-job ladder and fit paired case-bootstrap exponents."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split')
PLAN = json.loads((HERE/'plan.json').read_text())
FINE = dict(PLAN['panels']['hard'], **json.loads((HERE/'sensitivity.json').read_text()))
STAGES = ('encode','solve','decode','I/O','total')
GROUPS = {'burgers2d':['b2'],'burgers3d':['b3'],'ns2d':['easy','shear'],
          'ns3d':['hard','fine'],'vlasov4d':['landau','stream']}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source_bytes(rev,path):
    staged = HERE/'sources'/rev/path
    if (HERE/'sources').is_dir():
        return staged.read_bytes()
    return subprocess.check_output(['git','show',rev+':'+path],cwd=HERE)


def verify(folder):
    ar = folder/'archive'
    ident,name,state,seconds,code,tres,wd = (folder/'accounting.txt').read_text().strip().split('|')
    assert name == 'cs_'+folder.name and ident == (folder/'job.id').read_text().strip()
    assert wd == '/cluster/tufts/paralab/tawal01/cost-split/'+folder.name
    assert (folder/'removed.txt').read_text().split() == [wd,ident,digest(ar/'ARCHIVE.sha256')]
    assert 'gres/gpu=1' in tres.split(',')
    subprocess.run(['sha256sum','--quiet','-c','ARCHIVE.sha256'],cwd=ar,check=True)
    rev = (ar/'COMMIT.txt').read_text().strip()
    for line in (ar/'MANIFEST.sha256').read_text().splitlines():
        h,p = line.split('  ',1)
        p = p.removeprefix('./')
        if p.startswith('experiments/'):
            raw = source_bytes(rev,p)
            assert hashlib.sha256(raw).hexdigest()==h,p
        else:
            assert digest(ar/p)==h
    job = dict(id=ident,attempt=folder.name,commit=rev,seconds=int(seconds),state=state,code=code)
    if state != 'COMPLETED':
        return job,None
    assert code == '0:0'
    logs = (ar/f'logs/{ident}.out').read_text()
    for phrase in ('jax_backend=gpu','x64=True precision=highest','ALL-DONE',rev):
        assert phrase in logs
    combined = (logs+(ar/f'logs/{ident}.err').read_text()).lower()
    for bad in ('captured constant','out of memory','oom-kill','no space left'):
        assert bad not in combined
    files = {p.relative_to(ar).as_posix() for p in (ar/'output').rglob('*') if p.is_file()}
    assert files == {line.split('  ',1)[1] for line in (ar/'OUTPUTS.sha256').read_text().splitlines()}
    subprocess.run(['sha256sum','--quiet','-c','OUTPUTS.sha256'],cwd=ar,check=True)
    path = ar/'output/result.json'
    assert digest(path) == (ar/'output/COMPLETE').read_text().strip()
    data = json.loads(path.read_text())
    assert data['job']==ident and data['commit']==rev and data['plan']==PLAN
    assert data['panel']==folder.name.split('_')[0]
    assert (data['jax_backend'],data['dtype'],data['precision']) == ('gpu','float64','highest')
    job.update(gpu=data['gpu'],jax=data['version'])
    return job,data


def slope(x,y):
    x = np.log(np.asarray(x,float))
    x -= x.mean()
    return np.log(y)@x/(x@x)


def fit(n, timings, draws):
    """timings is a side x case matrix. Repeat median aggregation for each draw."""
    y = np.asarray(timings)
    alphas = slope(n,np.median(y[:,draws],axis=-1).T)
    return [float(slope(n,np.median(y,axis=1))),*np.percentile(alphas,[2.5,97.5]).tolist()]


def window(sides, speed):
    peak = max(speed[x] for x in sides)
    start = len(sides)
    for x in reversed(sides):
        if speed[x] < PLAN['saturation']*peak:
            break
        start -= 1
    return (sides[start:],True) if len(sides)-start>=3 else (sides[-3:],False)


def rescore(row,cfg,out,refs,background):
    """Recheck the pulled bytes without JAX or any simulation module.

    Check every repetition against its archived sample. Validate the two
    negative controls in the original randomized case order using that same
    sample. The job's independent decoder used reconstructed coefficients.
    """
    frames = cfg['outputs']
    def norm(v):
        return np.sqrt(np.einsum('ij,ij->i',v.reshape(len(v),-1),v.reshape(len(v),-1)))
    def metric(v,i):
        ref = refs[i]
        den = norm(ref-background) if cfg['d']==4 else norm(ref)[0]
        return norm(v-ref)/den
    cached = {}
    controls = []
    worst = 0.
    for call in row['runs']:
        f,i = call['archive'],call['case']
        assert f.startswith(f"{row['method']}_{row['side']}_{i}") and Path(f).name==f
        if call['errors'] is None:
            assert not call['ok']
            continue
        if f not in cached:
            with np.load(out/f) as z:
                if row['method']=='Model':
                    assert np.isfinite(z['w']).all()
                a = z['sample']
            assert a.dtype==np.float64 and a.shape==refs[i].shape
            e = metric(a,i)
            bad_case = metric(a,(i+1)%len(refs))
            shifted = a.copy()
            shifted[-frames:] = np.roll(a[-frames:],1,axis=0)
            cached[f] = e,bad_case,metric(shifted,i)
        e,swap,shift = cached[f]
        reported = np.array(call['errors'])
        gap = np.max(np.abs(e-reported))
        assert np.isfinite(gap) and gap < PLAN['audit']
        worst = max(worst,float(gap))
        if call['part']=='total' and call['rep']==0:
            controls.append([float(np.max(np.abs((v-reported)[-frames:]))) for v in (swap,shift)])
    if row['accepted']:
        assert len(controls)==len(refs) and np.min(controls)>PLAN['negative']
        np.testing.assert_allclose(controls,row['audit']['controls'],atol=PLAN['audit'],rtol=0)
    return dict(worst=worst,controls=controls)


def summarize(row,cfg,out,refs,background):
    name,L = row['method'],row['side']
    cases,reps = PLAN['cases'], PLAN['reps']
    model = name=='Model'
    parts = ['split','total'] if model else ['total']
    expected = {(i,r,k) for i in range(cases) for r in range(reps) for k in parts}
    observed = {(x['case'],x['rep'],x['part']):x for x in row['runs']}
    assert expected == set(observed) and len(row['runs'])==len(expected)
    audit = row['audit']
    ok = (all(x['ok'] for x in row['runs']) and audit['worst'] < PLAN['audit']
          and len(audit['controls'])==cases and np.min(audit['controls'])>PLAN['negative'])
    assert bool(ok)==row['accepted']
    steps = cfg['steps'] if model else cfg['full']+2*int(name=='CC')
    if name == 'CNAB2':
        steps = cfg.get('spectral_steps',steps)
    item = dict(side=L,n=L**cfg['d'],method=name,accepted=bool(ok),audit=audit,steps=steps,
                rejected=sum(not x['ok'] for x in row['runs']),
                archive_check=rescore(row,cfg,out,refs,background))
    item['nonfinite'] = sorted({x['case'] for x in row['runs'] if x['errors'] is None})
    if item['nonfinite']:
        item['finite_worst'] = max((max(x['errors'][-cfg['outputs']:]) for x in row['runs']
                                    if x['errors'] is not None),default=None)
    errors,seconds,counts = [],{},{}
    for i in range(cases):
        calls = [observed[i,r,'total'] for r in range(reps)]
        if any(x['errors'] is None for x in calls):
            assert not ok
            return item
        errors.append(float(np.median([max(x['errors'][-cfg['outputs']:]) for x in calls])))
        split = [observed[i,r,'split']['seconds'] for r in range(reps)] if model else []
        for k in (STAGES+('staged',) if model else (name,)):
            if k=='I/O':
                v = [t['encode']+t['decode'] for t in split]
            elif k=='total' or not model:
                v = [x['seconds']['total'] for x in calls]
            else:
                v = [t[k] for t in split]
            assert min(v)>0
            seconds.setdefault(k,[]).append(float(np.median(v)))
        keys = (['model'] if model else ['newton','bicgstab'] if name in ('CC','UB')
                else ['pressure','viscous'] if name in ('CG','MGPCG') else [])
        if keys:
            data = []
            for x in calls:
                with np.load(out/x['archive']) as z:
                    assert all(len(z[k])==steps for k in keys)
                    data.append([np.mean(z[k]) for k in keys])
            for k,t in zip(keys,np.median(data,axis=0)):
                counts.setdefault(k,[]).append(float(t))
    item.update(medians=seconds,iterations=counts,errors=errors,median=float(np.median(errors)),
                worst=max(errors),outliers=int(np.sum(np.asarray(errors)>3*np.median(errors))))
    if model:
        item['gap'] = abs(np.median(seconds['staged'])/np.median(seconds['total'])-1).item()
    return item


def analyze(job,data,out):
    tag = data['panel']
    cfg = FINE if tag == 'fine' else PLAN['panels'][tag]
    if tag == 'fine':
        assert data['config'] == FINE
    with np.load(out/'references.npz') as z:
        refs = [z[str(i)] for i in range(PLAN['cases'])]
    background = np.load(out/'equilibrium.npy') if cfg['d']==4 else None
    items = [summarize(row,cfg,out,refs,background) for row in data['rows']]
    lookup = {(x['method'],x['side']):x for x in items}
    base = 'CC' if tag in ('b2','b3') else 'Strang' if cfg['d']==4 else 'CNAB2'
    methods = (['CC','UB'] if base=='CC' else ['Strang','Centered'] if base=='Strang'
               else ['CNAB2','FD-FFT']+(['Strip'] if tag=='shear' else []))
    grids = {k:cfg['sizes'] for k in methods+['Model']}
    if cfg.get('iter'):
        grids.update(MGPCG=cfg['iter'], CG=[s for s in cfg['iter'] if s<=cfg['plain']])
    assert len(lookup)==len(items) and set(lookup)=={(k,L) for k,g in grids.items() for L in g}
    speed = {L:L**cfg['d']/np.median(lookup[base,L]['medians'][base])
             for L in cfg['sizes'] if lookup[base,L]['accepted']}
    draws = np.random.default_rng(PLAN['seed']).integers(0,PLAN['cases'],(PLAN['B'],PLAN['cases']))
    curves = {}
    for method,grid in grids.items():
        sides = [s for s in grid if lookup[method,s]['accepted']]
        sizes = [s for s in sides if s in speed]
        selected,registered = window(sizes,speed) if sizes else ([],False)
        # Missing observations can never improve the registered range.
        if sizes != grid:
            selected,registered = sides[-3:],False
        for key in STAGES if method=='Model' else [method]:
            def values(s):
                return lookup[method,s]['medians'][key]
            estimate = fit([s**cfg['d'] for s in selected],[values(s) for s in selected],draws) if len(selected)>=3 else None
            common = [s for s in sides if lookup['Model',s]['accepted']]
            curves[key] = dict(estimate=estimate,registered=registered and tag!='fine',
                qualified=registered,post_data=tag=='fine',sizes=selected,
                sides=sides,seconds=[float(np.median(values(s))) for s in sides],
                common=max(common) if common else None)
    top = cfg['sizes'][-1]
    eligible = [m for m in methods if curves[m]['sides']==cfg['sizes']]
    fastest = min(eligible,key=lambda m:curves[m]['seconds'][-1]) if eligible else None
    claim = dict(fastest=fastest,solve=None,io=None,iterations=None)
    st = curves['solve']
    if st['qualified']:
        a,lo,hi = st['estimate']
        claim['solve'] = bool(lo>=-PLAN['flat'] and hi<=PLAN['flat'])
    if st['sides']:
        its = [np.median(lookup['Model',s]['iterations']['model']) for s in st['sides']]
        claim['range'] = [float(min(its)),float(max(its))]
        claim['iterations'] = bool(max(its)<=1.1*min(its))
    if fastest and top in st['sides']:
        io = curves['I/O']
        classical = curves[fastest]
        claim['ratio'] = io['seconds'][-1]/classical['seconds'][-1]
        if (io['qualified'] and classical['qualified']
            and all(lookup['Model',s]['gap']<=PLAN['additivity'] for s in io['sizes'])):
            claim['io'] = bool(abs(io['estimate'][0]-classical['estimate'][0])<=PLAN['similar']
                               and claim['ratio']<1)
    setup = dict(data['setup'])
    if tag=='shear':
        # Compare the frozen wavenumbers with both the decoder's Nyquist
        # mask and the signed indexing bounds of the inherited FFT gather.
        raw = source_bytes(job['commit'],'experiments/conv-ns2d/v3/frozen.npz')
        with np.load(BytesIO(raw)) as z:
            k = z['k']
        setup['band'] = np.max(np.abs(k),axis=0).tolist()
        setup['modes'] = len(k)
        setup['coarse'] = []
        for L in cfg['sizes']:
            masked = int(np.sum(np.max(np.abs(k),axis=1)>=L//2))
            if masked:
                ind = k//[8,1]
                shape = np.array([L//8,L])
                bad = int(np.sum(np.any((ind>=shape)|(ind< -shape),axis=1)))
                setup['coarse'].append(dict(side=L,masked=masked,bounds=bad))
        masked_sides = {r['side'] for r in setup['coarse']}
        subset = [s for s in st['sizes'] if s not in masked_sides]
        assert len(subset)>=3 and all(s in curves[fastest]['sizes'] for s in subset)
        counts = [float(np.median(lookup['Model',s]['iterations']['model'])) for s in subset]
        extra = dict(sizes=subset,iteration_range=[min(counts),max(counts)],post_data=True)
        for key in ('solve','I/O',fastest):
            method = fastest if key==fastest else 'Model'
            extra[key] = fit([s**cfg['d'] for s in subset],
                             [lookup[method,s]['medians'][key] for s in subset],draws)
        setup['resolved_sensitivity'] = extra
    return dict(tag=tag,config=cfg,job=job,setup=setup,validation=data['validation'],
                curves=curves,observations=items,claim=claim,proxy=base)


def main(check=False):
    jobs,panels = [],{}
    for folder in sorted((HERE/'runs').iterdir()):
        if folder.name.startswith('report_') or not (folder/'job.id').is_file():
            continue
        job,data = verify(folder)
        jobs.append(job)
        if data:
            assert data['panel'] not in panels
            panels[data['panel']] = analyze(job,data,folder/'archive/output')
    assert sum(j['seconds'] for j in jobs)<=PLAN['gpu_seconds']
    assert set(panels)==set(PLAN['panels'])|{'fine'}
    results = {'checks/summary.json':dict(jobs=jobs,plan=PLAN,panels=panels)}
    results.update({f'figures/{k}.json':[panels[t] for t in v] for k,v in GROUPS.items()})
    for name,obj in results.items():
        path = HERE/name
        raw = (json.dumps(obj,indent=1,allow_nan=False)+'\n').encode()
        if check:
            (Path('/tmp/claude-1002/-home-tahmid-Dev-Tunable-NM-ROM-Claude--claude-worktrees-bridge-cse-01QMvC1UsjZUiJvf3fLU3YPC/51c340ae-8fd4-5028-91a3-0f3086bf4525/scratchpad/verify-cost-split')/name.replace('/','_')).write_bytes(raw); print(name, raw==path.read_bytes())
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)


if __name__=='__main__':
    main('--check' in sys.argv)
