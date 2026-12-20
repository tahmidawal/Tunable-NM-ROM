"""Independent local verifier for the pulled timing evidence. No JAX imports."""
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

import numpy as np


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(file):
    return {k.removeprefix('./'):v for v,k in (s.split(maxsplit=1) for s in file.read_text().splitlines())}


def provenance(folder):
    path=folder/'archive'
    job=(folder/'job.id').read_text().strip()
    acc=(folder/'accounting.txt').read_text().strip().split('|')
    assert acc[0:2]==[job,'mr_'+folder.name] and acc[-1]=='/cluster/tufts/paralab/tawal01/max-resolution/'+folder.name
    removed=(folder/'removed.txt').read_text().split()
    assert removed==[acc[-1],job,digest(path/'ARCHIVE.sha256')]
    commit=(path/'COMMIT.txt').read_text().strip()
    source=manifest(path/'MANIFEST.sha256')
    for file,h in source.items():
        if file.startswith('experiments/'):
            proc=subprocess.Popen(['git','show',commit+':'+file],stdout=subprocess.PIPE)
            actual=hashlib.file_digest(proc.stdout,'sha256').hexdigest()
            assert proc.wait()==0
        else:
            actual=digest(path/file)
        assert h==actual,(file,actual,h)
    files=manifest(path/'ARCHIVE.sha256')
    for name,h in files.items():
        if not name.endswith(('.npz','.npy')):
            assert digest(path/name)==h,name
    stat=dict(job=job,commit=commit,status=acc[2],seconds=int(acc[3]),attempt=folder.name,
              exit=acc[4],manifest=removed[-1])
    if job in ("8490465","8490466"):
        err=(path/"logs"/f"{job}.err").read_text()
        assert "68719476736" in err and "out of memory" in err
        stat.update(excluded="A1",failed_bytes=68719476736,failed_n=256,warning_count=err.count("out of memory"))
        return stat,None
    if job=='8494960':
        err=(path/'logs'/f'{job}.err').read_text()
        assert acc[2]=='FAILED' and 'f64[64,2,80,80,80,80]' in err and '39.06GiB' in err
        assert 'jax_backend=gpu' in (path/'logs'/f'{job}.out').read_text()
        stat.update(excluded='A11 · Landau transpose',failed_shape=[64,2,80,80,80,80],
                    failed_bytes=8*64*2*80**4,pack_sha=digest(folder/'evidence.tar'))
        assert manifest(Path('LARGE_FILES.sha256'))[str(folder/'evidence.tar')]==stat['pack_sha']
        return stat,None
    if acc[2]!='COMPLETED':
        return stat,None
    log=(path/'logs'/f'{job}.out').read_text()
    err=(path/'logs'/f'{job}.err').read_text()
    assert acc[4]=='0:0' and 'gres/gpu=1' in acc[5]
    assert not re.search(r'captured.*constant|out of memory|oom-kill|no space left|cuInit.*failed|traceback',log+err,re.I)
    assert all(s in log.splitlines() for s in ['jax_backend=gpu','x64=True precision=highest','ALL-DONE'])
    assert 'NVIDIA H200' in log and 'source_commit='+commit in log
    stat.update(affinity=err.count('hwloc_set_cpubind'),stderr_lines=len(err.splitlines()))
    assert manifest(path/'OUTPUTS.sha256')=={k:v for k,v in files.items() if k.startswith('output/')}
    out=path/'output'
    assert digest(out/'result.json')==(out/'COMPLETE').read_text().strip()
    data=json.loads((out/'result.json').read_text())
    assert data['commit']==commit and data['job']==job and 'H200' in data['gpu']
    assert data['jax_backend']=='gpu' and data['dtype']=='float64' and data['precision']=='highest'
    assert data['plan']==json.loads(Path('plan.json').read_text())
    if 'protocol' in data:
        from menu10 import config,A10
        assert data['protocol']==A10
        assert digest(out/'frozen.json')==data['frozen_sha']
        lines=log.splitlines()
        j=lines.index('FROZEN '+data['frozen_sha'])
        for phase in (lines[:j],lines[j+1:]):
            assert [s for s in phase if s.startswith('reference ')]==[f'reference {i}' for i in range(A10['dev'])]
        assert not any(s.endswith(' test') for s in lines[:j])
        assert not any(s.endswith(' dev') for s in lines[j+1:])
    elif 'delivery' in data:
        from menu7 import config,A7
        assert data['delivery']==A7
    elif "overlay" in data:
        from menu import config,A4
        assert data["overlay"]==A4
    else:
        from a2 import config
    if data["config"].get("endpoint"):
        from menu import endpoint as config
    if data["config"].get("edge"):
        assert folder.name==data['panel']+'p_2' and data['config']==config(data['panel'],data['plan'],edge=True)
    elif data["config"].get("retry"):
        from menu10 import A11
        assert folder.name==A11['attempt'] and data['config']==config(data['panel'],data['plan'],True)
    elif data["config"].get("extended"):
        assert folder.name==data['panel']+'q_2' and data['config']==config(data['panel'],data['plan'],True)
    elif data["panel"]=="cal":
        c=config("easy",data["plan"])
        c.update(hours=1,sizes=c["sizes"][:-1],calibration=True,models={"Model":[[32,96,10]]})
        assert data["config"]==c
    else:
        assert data["config"]==config(data["panel"],data["plan"])
    return stat,data


def discrepancy(y,ref,eq):
    axes=tuple(range(1,y.ndim))
    d=np.sqrt(np.sum(np.square(y-ref),axis=axes))
    if eq is None:
        return d/np.sqrt(np.sum(ref[0]**2))
    return d/np.sqrt(np.sum((ref-eq)**2,axis=axes))


def evidence(folder,data):
    hashes=manifest(folder/'archive'/'OUTPUTS.sha256')
    archive=folder/'evidence.tar'
    if archive.stat().st_size>50_000_000:
        assert manifest(Path('LARGE_FILES.sha256'))[str(archive)]==digest(archive)
    tar=tarfile.open(archive)
    assert set(tar.getnames())=={x for x in hashes if x.endswith(('.npy','.npz'))}
    def load(file):
        name='output/'+file
        raw=tar.extractfile(name).read()
        assert hashlib.sha256(raw).hexdigest()==hashes[name]
        return np.load(io.BytesIO(raw),allow_pickle=False)
    cfg,plan=data['config'],data['plan']
    dev=list(range(cfg.get('dev',plan['dev'])))
    held=list(range(len(dev),cfg['count']))
    refs={i:load(f'ref_{i}.npy') for i in dev+held}
    eq=load('equilibrium.npy') if cfg['d']==4 else None
    assert all(np.isfinite(r).all() and r.dtype==np.float64 for r in refs.values())
    pos=cfg['outputs']
    summary=[]
    for row in data['rows']:
        cases=dev if row['dev'] else held
        reps=1 if row['dev'] and not row['model'] else plan['reps']
        parts=['total','split'] if row['model'] and not row['dev'] else ['total']
        records=row['runs']
        assert sorted((r['case'],r['part'],r['rep']) for r in records)==sorted(
            (i,p,k) for i in cases for p in parts for k in range(reps))
        cache={}
        worst=0.
        controls=[]
        peaks=[]
        for idx,i in enumerate(cases):
            subset=[r for r in records if r['case']==i]
            peak=[]
            for r in subset:
                key=r['archive']
                assert key.startswith(f"{row['id']}_{i}.") or key.startswith(f"{row['id']}_{i}_")
                if key not in cache:
                    with load(key) as z:
                        y=z['sample']
                        assert y.dtype==np.float64 and y.shape==refs[i].shape
                        if row['model']:
                            assert 'w' in z
                        if r['errors'] is not None:
                            for k,v in row['counts'][str(i)].items():
                                np.testing.assert_allclose(np.mean(z[k]),v,rtol=1e-12)
                    if r['errors'] is not None:
                        e=discrepancy(y,refs[i],eq)
                        wrong=discrepancy(y,refs[cases[(idx+1)%len(cases)]],eq)
                        shifted=y.copy()
                        shifted[-pos:]=np.concatenate((y[-1:],y[-pos:-1]),axis=0)
                        late=discrepancy(shifted,refs[i],eq)
                        controls.append([float(max(abs(z[-pos:]-e[-pos:]))) for z in (wrong,late)])
                        cache[key]=e
                    else:
                        cache[key]=None
                if r['errors'] is None:
                    assert not row['accepted'] and not r['ok']
                    continue
                e=cache[key]
                assert np.isfinite(e).all()
                delta=float(max(abs(e-r['errors'])))
                worst=max(worst,delta)
                if r['part']=='total':
                    peak.append(float(max(e[-pos:])))
                if row['accepted']:
                    assert r['ok'] and max(e[-pos:])<=1
            peaks.append(max(peak) if len(peak)==reps else None)
            for k,t in row['times'].items():
                val=[r['seconds'][k] for r in subset if k in r['seconds']]
                assert len(val)==reps and min(val)>0 and np.isfinite(val).all()
                np.testing.assert_allclose(np.median(val),t[idx],rtol=1e-12)
        np.testing.assert_allclose(np.median(row['times']['total'])*1000,row['ms'],rtol=1e-12)
        if 'solve' in row['times']:
            split=sum(np.median(row['times'][k]) for k in ('encode','solve','decode'))
            gap=abs(split/np.median(row['times']['total'])-1.)
            np.testing.assert_allclose(gap,row['gap'],atol=1e-14,rtol=1e-12)
        for r in records:
            t=r['seconds']
            if r['part']=='split':
                np.testing.assert_allclose(t['staged'],t['encode']+t['solve']+t['decode'],rtol=1e-12)
            if 'interpolate' in t:
                np.testing.assert_allclose(t['total'],t['solver']+t['interpolate'],rtol=1e-12)
        assert row['qualifies']==bool(row['accepted'] and row['error']<=plan['target'])
        if row['error'] is not None:
            np.testing.assert_allclose(peaks,row['peaks'],atol=1e-8,rtol=1e-12)
            np.testing.assert_allclose(np.median(peaks),row['error'],atol=1e-8,rtol=1e-12)
        if row['accepted']:
            assert row['audit']['worst']<plan['audit'] and worst<plan['audit']
            assert min(np.ravel(row['audit']['controls']))>plan['negative']
            assert len(controls)>=len(cases) and np.min(controls)>plan['negative']
            assert row['qualifies']==(np.median(peaks)<=plan['target'])
            summary.append((worst,row['audit']['worst'],*np.min(controls,axis=0),len(cache)))
    tar.close()
    z=np.array(summary)
    return dict(accepted=len(z),rejected=len(data['rows'])-len(z),replays=int(z[:,4].sum()),
                local_max=max(z[:,0]),job_max=max(z[:,1]),swap_min=min(z[:,2]),shift_min=min(z[:,3]),
                result_sha=hashes['output/result.json'],pack_sha=digest(archive))


def selection(data):
    rows=data['rows']
    cfg=data['config']
    for kind,menu in cfg['models'].items():
        screened=[[r['width'],r['rule'],r['steps']] for r in rows if r['method']==kind and r['dev']]
        assert screened==menu
        dev=[r for r in rows if r['method']==kind and r['dev'] and r['accepted']]
        elig=[r for r in dev if r['qualifies']]
        if not dev:
            assert kind not in data['choices']
            continue
        best=min(elig or dev,key=lambda r:r['ms' if elig else 'error'])
        choice=data['choices'][kind]
        assert choice==dict(id=best['id'],target=bool(elig),entry=[best['width'],best['rule'],best['steps']])
        assert choice['entry'] in menu
    for key,steps in data['search'].items():
        name,m=key.split('/')
        opts=[r for r in rows if r['dev'] and r['method']==name and r['mesh']==int(m)]
        group={'CG':'FD-FFT','MGPCG':'FD-FFT','Strip':'CNAB2'}.get(name,name)
        assert [r['steps'] for r in opts]==cfg['steps'][group][:len(opts)]
        assert next((r['steps'] for r in opts if r['qualifies']),None)==steps
    for name,cap in cfg['cap'].items():
        cand=next(([m,data['search'][f'{name}/{m}']] for m in cfg['coarse']
                   if m<=cap and data['search'][f'{name}/{m}'] is not None),None)
        assert cand==data['coarse'].get(name)
    for r in rows:
        if r['dev']:
            continue
        name=r['method']
        for role in r['roles']:
            if role=='model':
                assert [r['width'],r['rule'],r['steps']]==data['choices'][name]['entry']
            if role=='native':
                assert r['steps']==data['search'][f"{name}/{r['side']}"]
            if role=='continuity':
                assert r['steps']==cfg['full']
            if role=='coarse':
                assert [r['mesh'],r['steps']]==data['coarse'][name] and r['mesh']<=r['side']


if __name__=='__main__':
    for name in sys.argv[1:]:
        folder=Path('runs')/name
        stat,data=provenance(folder)
        if data and 'protocol' in data:
            import verify10,verify4
            verify10.selection(data,folder/'archive'/'output')
            stat.update(verify4.evidence(folder,data))
        elif data and 'delivery' in data:
            import verify7,verify4
            verify7.selection(data)
            stat.update(verify4.evidence(folder,data))
        elif data and "overlay" in data:
            import verify4
            verify4.selection(data)
            stat.update(verify4.evidence(folder,data))
        elif data:
            selection(data)
            stat.update(evidence(folder,data))
        (folder/'verified.json').write_text(json.dumps(stat,indent=2,sort_keys=True)+'\n')
        print(stat,flush=True)
