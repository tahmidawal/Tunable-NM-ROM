"""Fail-closed archive and numerical checks, adapted from conv-complexity/accept.py."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

CHECK = Path('checks')
NS = '/cluster/tufts/paralab/tawal01/vlasov4d-onepct'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def verify(a):
    d = Path('runs') / a
    out = d / 'output'
    r = json.loads((out/'result.json').read_text())
    job, name, state, elapsed, exitcode, cwd = (d/'accounting.txt').read_text().strip().split('|')
    assert (job, name, state, exitcode, cwd) == (r['job_id'], 'v1_'+a, 'COMPLETED', '0:0', NS+'/'+a)
    assert r['complete'] and r['attempt'] == a and r['precision'] == 'highest'
    assert r['jax_backend'] == 'gpu' and r['dtype'] == 'float64'
    assert r['commit'] == (d/'COMMIT.txt').read_text().strip()
    assert f'driver.py {a} '+r['panel']+'\n' in (d/'run.sbatch').read_text()
    for file in list(d.glob('*.py'))+[d/'DESIGN.md']:
        assert file.read_bytes() == subprocess.check_output(
            ['git', 'show', r['commit']+':experiments/vlasov4d-onepct/'+file.name])
    for manifest in ('MANIFEST', 'OUTPUTS', 'LOGS'):
        subprocess.run(['sha256sum', '--quiet', '-c', manifest+'.sha256'], cwd=d, check=True)
    assert sorted(line.split()[1] for line in (d/'OUTPUTS.sha256').read_text().splitlines()) == sorted(
        'output/'+p.name for p in out.iterdir())
    assert (out/'COMPLETE').exists()
    log = (d/'logs'/f'{job}.out').read_text()
    assert all(s in log.splitlines() for s in ['jax_backend=gpu', 'x64=True precision=highest', 'ALL-DONE'])
    assert 'source_commit='+r['commit']+' job='+job in log
    assert not re.search(r'out of memory|captured.*constant|no space left|Traceback|\bOOM\b',
                         log+(d/'logs'/f'{job}.err').read_text(), re.I)
    return out, r, dict(attempt=a, job=job, seconds=int(elapsed), panel=r['panel'], gpu=r['gpu'],
                        commit=r['commit'], result_sha256=sha(out/'result.json'),
                        files={f.name: sha(f) for f in d.glob('*.sha256')})


class Gate:
    """Count corrupted trajectories rather than counting individual bad frames."""
    def __init__(self):
        self.rows = {}

    def compare(self, actual, expected, kind='real'):
        x, y = map(np.asarray, (actual, expected))
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        gap = float(np.max(np.abs(x-y)/np.maximum(1, abs(y))))
        s = self.rows.setdefault(kind, dict(count=0, failed=0, max_gap=0., min_gap=1e300))
        s['count'] += 1
        s['failed'] += int(gap > 1e-8)
        s['max_gap'] = max(gap, s['max_gap'])
        s['min_gap'] = min(gap, s['min_gap'])
        assert (kind == 'real') == (gap <= 1e-8), (kind, gap)

    def finish(self):
        assert set(self.rows) == {'real', 'swap', 'shift'}
        return self.rows


from scipy.special import expit
from scipy.signal import resample
from math import lcm

OLD=Path('/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-cost-split/experiments/cost-split/runs')
CKPT={'L':'vlasov4d/runs/s2l','T':'vlasov4d/runs/m2t','N':'vlasov4d-large/v2/runs/v2t/output'}


def write(name, data, check=False):
    CHECK.mkdir(exist_ok=True)
    f=CHECK/(name+'.json')
    body=json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n'
    if check:
        assert f.read_text()==body, f
    else:
        f.write_text(body)


def background(kind,n):
    v=12*np.arange(n)/n-6
    s,c={'L':(1.,0.),'T':(.65,1.9),'N':(.128,3.)}[kind]
    h=sum(np.exp(-.5*((v-b)/s)**2) for b in [-c,c])/(2*s*np.sqrt(2*np.pi))
    return np.outer(h,h)


def axis(w,n,tag=''):
    if tag:
        m=len(w[tag+'w0'])+1
        z=np.outer(np.arange(m),np.arange(1,m//2+1))*2*np.pi/m
        h=np.c_[np.cos(z),np.sin(z[:,:-1])]
    else:
        z=np.outer(np.arange(n)*12/n-6,np.arange(1,15))*np.pi/6
        h=np.c_[np.cos(z),np.sin(z)]
    for i in range(3):
        h=h@w[tag+f'w{i}']+w[tag+f'b{i}']
        if i<2: h*=expit(h)
    return h


def interp(h,n):
    big=lcm(len(h),n)
    return resample(h,big,axis=0)[::big//n]


def space(n):
    wave=np.array([(1,0),(0,1),(2,0),(0,2),(1,1),(1,-1)])
    phase=np.indices((n,n)).reshape(2,-1).T@wave.T*(2*np.pi/n)
    return np.c_[np.ones(n*n),np.sqrt(2)*np.cos(phase),np.sqrt(2)*np.sin(phase)]


def modes(w,C,n,interpolate=True):
    m=int(w.get('native',64))
    V=interp(axis(w,m),n) if interpolate else axis(w,n)
    a=np.einsum('tr,rxij->txij',C,w['core'][:C.shape[1]],optimize=True)
    return (m*(V@a@V.T)).reshape(len(C),13,-1)


def small(w,C,kind,n=16):
    return (space(n)@modes(w,C,n,False)).reshape((len(C),)+(n,)*4)+background(kind,n)


def error(pred,ref,kind):
    norm=lambda a:np.linalg.norm(a.reshape(len(a),-1),axis=1)
    return norm(pred-ref)/norm(ref-background(kind,ref.shape[-1]))


def old(kind,check=False):
    tag={'L':'landau','T':'stream'}[kind]
    root=OLD/(tag+'_1')/'archive'
    out=root/'output'
    subprocess.run(['sha256sum','-c','OUTPUTS.sha256','--quiet'],cwd=root,check=True)
    r=json.loads((out/'result.json').read_text())
    assert sha(out/'result.json')==(out/'COMPLETE').read_text().strip()
    assert r['jax_backend']=='gpu' and r['dtype']=='float64' and r['precision']=='highest'
    assert 'jax_backend=gpu' in (root/'logs'/f"{r['job']}.out").read_text()
    row,=[x for x in r['rows'] if x['method']=='Model' and x['side']==144]
    assert row['accepted'] and len(row['runs'])==24
    ref=np.load(out/'references.npz')
    w=dict(np.load(Path('..')/CKPT[kind]/'weights.npz'))
    gate=Gate()
    scores=[]
    for i in range(4):
        d=np.load(out/f'Model_144_{i}.npz')
        y=small(w,d['w'],kind)
        gate.compare(y,d['sample'])
        e=error(y,ref[str(i)],kind)
        for run in row['runs']:
            if run['case']==i:
                assert run['ok'] and run['archive']==f'Model_144_{i}.npz'
                gate.compare(e,run['errors'])
        gate.compare(error(y,ref[str((i+1)%4)],kind),e,'swap')
        gate.compare(error(y[::-1],ref[str(i)],kind),e,'shift')
        scores.append(e)
    result={k:r[k] for k in ['commit','job','gpu','jax_backend','dtype','precision','panel']}
    result.update(config=r['plan']['panels'][tag],params=r['parameters'][:4],count=4,
                  gate=gate.finish(),errors=scores,median=np.median(np.max(scores,axis=1)),
                  worst=np.max(scores),result_sha256=sha(out/'result.json'))
    write('old'+kind,result,check)
    print(tag,result['median'],result['worst'],result['gate'])
    return result


def diagonal(out,r,gate):
    kind=r['family']
    first=old(kind,True)
    assert first['params']==r['params']
    w=dict(np.load(out.parent/'weights.npz'))
    hi=dict(np.load(out/'train96.npz'))
    ds=[dict(np.load(out/f'case{i}.npz')) for i in range(4)]
    n=r['mesh']
    ans={}
    for name,s,width,b,m,interpolate in r['menu']:
        scores=[]
        for i,d in enumerate(ds):
            C=d[name+'_C']
            after=ds[(i+1)%4][name+'_C']
            row=r['rows'][i]['scores'][name]
            assert row['residual']<=1e-10 and C.shape==(4,width)
            def replay(C):
                pred=modes(w if m==64 else hi,C,n,interpolate)
                return np.hypot(d['orth'],n*np.linalg.norm(pred-d['proj'],axis=(1,2)))/d['amp']
            e=replay(C)
            gate.compare(e,row['full'])
            num,den=d[name+'_blocks'].sum(-1).T
            gate.compare(np.sqrt(num/den),e)
            gate.compare(replay(after),e,'swap')
            gate.compare(replay(np.roll(C,1,0)),e,'shift')
            low=small(w if m==64 else hi,C[1::2],kind)
            gate.compare(error(low,d['sample_ref'],kind),row['sample'])
            if name=='original':
                gate.compare(low,d['original_sample'])
                gate.compare(row['sample'],first['errors'][i])
            scores.append([max(row['sample']),max(e)])
        ans[name]=dict(median=np.median(scores,axis=0),worst=np.max(scores,axis=0),scores=scores)
        print(name,ans[name]['median'])
    return ans


def audit(name,check=False):
    out,r,job=verify(name)
    kind=r['panel'].rstrip('0123456789')[-1]
    assert sha(out.parent/'weights.npz')==sha(Path('..')/CKPT[kind]/'weights.npz')
    gate=Gate()
    assert name!="bN","B2 excludes the entire bN allocation"
    if r['panel'].startswith('diag'):
        summary=diagonal(out,r,gate)
    elif r["panel"] in ("trainN","longN"):
        from verify_long import fit,replay
        summary=(fit if r["panel"]=="trainN" else replay)(out,r,gate)
    elif r["panel"].startswith("dim"):
        from verify_dim import replay
        summary=replay(out,r,gate)
    elif r["panel"].startswith("trioL"):
        from verify_three import development
        summary=development(out,r,gate)
    elif r["panel"]=="finalfitL":
        from verify_final import dev
        summary=dev(out,r,gate)
    elif r["panel"] in ("timetrioL","finaltimeL"):
        from verify_three import timing
        summary=timing(out,r,gate)
    elif r['panel'].startswith('benchL'):
        from verify_wide import timings
        summary=timings(out,r,gate)
    elif r['panel'].startswith('sweepL'):
        from verify_wide import screen
        summary=screen(out,r,gate)
    elif r['panel'].startswith('wideL'):
        from verify_wide import development
        summary=development(out,r,gate)
    elif r['panel']=='probeL':
        from verify_wide import pilot
        summary=pilot(out,r,gate)
    elif r['panel'].startswith('raceL'):
        from verify_warm import race
        summary=race(out,r,gate)
    elif r['panel']=='limitL':
        from verify_warm import limit
        summary=limit(out,r,gate)
    elif r['panel'].startswith('learnL'):
        from verify_warm import learn
        summary=learn(out,r,gate)
    elif r['panel']=='pilotL':
        from verify_warm import pilot
        summary=pilot(out,r,gate)
    elif r['panel'] in ('obtestL','symL','moretestL'):
        from verify_oblique import evaluate
        summary=evaluate(out,r,gate)
    elif r['panel'] in ('obfitL','morefitL'):
        from verify_oblique import training
        summary=training(out,r,gate)
    elif r['panel']=='fieldsL':
        from verify_revision import fields
        summary=fields(out,r,gate)
    elif r["panel"].startswith(("order","match","common","focus")):
        from verify_match import match,order
        summary=(match if r["panel"].startswith(("match","common","focus")) else order)(out,r,gate)
    else:
        from verify_model import replay
        summary=replay(out,r,gate)
    write(name,dict(job=job,gate=gate.finish(),summary=summary),check)
    print(job['job'],gate.rows)


if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='--check': continue
        if name.startswith('old'): old(name[-1],'--check' in sys.argv)
        else: audit(name,'--check' in sys.argv)
