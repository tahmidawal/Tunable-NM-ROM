"""Local verification adapted from conv-complexity/accept.py. Trust no cached acceptance."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from plan import C, expected

NS = '/cluster/tufts/paralab/tawal01/conv-ns2d'


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(p):
    lines = p.read_text().splitlines()
    result = {}
    for line in lines:
        h,f = line.split(None,1)
        assert re.fullmatch('[a-f0-9]{64}',h) and f not in result
        result[f] = h
    return result


def load(p):
    return json.loads(p.read_text())


def verify(a,predelete=False):
    task = re.fullmatch('w(pilot|refine|train|span|scale|match|classical|floor)[0-9]*',a).group(1)
    D = Path('runs')/a
    root = D/'archive'
    out = root/'output'
    res = load(out/'result.json')
    jid = res['job_id']
    assert jid.isdigit() and res['complete'] and res['task']==task and res['attempt']==a
    assert res['config']==load(root/'study.json') and all(C[k]==v for k,v in res['config'].items())
    assert res['jax_backend']=='gpu' and res['x64'] is True and res['precision']=='highest'
    assert (out/'COMPLETE').read_text().strip()==jid
    assert re.findall(r'^Submitted batch job (\d+)$',(D/'submit.log').read_text(),re.M)==[jid]
    source = (root/'COMMIT.txt').read_text().strip()
    assert source==res['commit'] and re.fullmatch('[0-9a-f]{40}',source)
    prov = manifest(root/'MANIFEST.sha256')
    required=set('run.py plan.py audit.py fd.py flow.py job.sh study.json COMMIT.txt'.split())
    if task=="train": required.add("train.py")
    if task in ("classical","span","scale","match","floor"): required.add("trials.py")
    if task in ("span","scale","match","floor"): required.update(["bank.py","lm.py","reduced.py","frozen.npz"])
    if task in ("scale","match"): required.add("bench.py")
    assert set(prov)==required
    for p,h in prov.items():
        if p!='COMMIT.txt':
            path = 'cluster/job.sh' if p=='job.sh' else p
            blob = subprocess.check_output(['git','show',source+':experiments/conv-ns2d/v3/'+path])
            assert hashlib.sha256(blob).hexdigest()==h,p
    transfer = manifest(D/'TRANSFER.sha256')
    for name,h in transfer.items():
        file = root/name
        if not file.exists() and name[2:] in prov:
            assert prov[name[2:]]==h
        else:
            assert sha(file)==h,name
    stdout,stderr = [root/'logs'/f'{jid}.{s}' for s in ['out','err']]
    log = stdout.read_text()
    assert f'dir={NS}/{a} job={jid} source_commit={source}' in log
    assert res['gpu'] in log and res['gpu'].count('GPU-')==1
    for pattern in ['^jax_backend=gpu$','^x64=True precision=highest ','^independent gate ','^ALL-DONE$']:
        assert len(re.findall(pattern,log,re.M))==1,pattern
    assert log.strip().endswith('ALL-DONE')
    assert not re.search('out of memory|captured.*constant|no space left|OOM|traceback|disk quota',log+stderr.read_text(),re.I)
    job,name,part,status,code,secs,tres,wd = (D/'accounting.psv').read_text().strip().split('|')
    assert (job,name,part,status,code,wd)==(jid,'n2_'+a,'gpu','COMPLETED','0:0',NS+'/'+a)
    assert re.search(r'gres/gpu=1(,|$)',tres) and 0<int(secs)<=28800
    files = manifest(root/'OUTPUTS.sha256')
    names = {'result.json','gate.json','fields.npz','W.npz','COMPLETE'}
    if task=="train": names.add("bank.npz")
    assert set(files)=={'output/'+k for k in names}=={'output/'+p.name for p in out.iterdir()}
    assert all(transfer['./'+k]==v for k,v in files.items())
    gate = load(out/'gate.json')
    assert gate==json.loads(next(t for t in log.splitlines() if t.startswith('independent gate ')).removeprefix("independent gate "))
    assert gate['hashes']=={p:files['output/'+p] for p in names-{'COMPLETE','gate.json'}}
    rows = res['rows']
    assert set(rows)==expected(task) and gate['status']=='pass' and gate["compared"]==sum(len(r["scores"]) for r in rows.values())
    for k,v in rows.items():
        if "seconds" in v:
            t=v["seconds"]
            assert min(t.values())>0
            if "evolve" in t: assert abs(t["total"]-sum(t[x] for x in ("project","evolve","decode")))<1e-10
            if not v["scores"]:
                assert task=="match" and not v["valid"]
                continue
        assert len(v["scores"])==(6 if task=="scale" else 21) and np.isfinite(v["scores"]).all() and min(v["scores"])>=0
    if task in ("match","scale"): assert sorted(res["meta"]["timing_order"])==sorted(rows)
    if task in ("span","scale","match","floor"): assert sha(Path("frozen.npz"))==prov["frozen.npz"]
    if task=="span": assert all(v["gap"]<1e-9 and v["seen"]>=C["energy"] for v in res["meta"]["bank"].values())
    assert gate['worst']<1e-9
    assert min(min(z) for z in gate['controls'].values())>C['control']
    if not predelete:
        assert (D/'deleted').read_text().strip()==jid+' '+wd
    record = dict(attempt=a,job=jid,seconds=int(secs),gpu=res['gpu'],commit=source,
                  manifest=sha(root/'OUTPUTS.sha256'),transfer=sha(D/'TRANSFER.sha256'),
                  gate=gate,rows=len(rows),invalid=sum(not v['valid'] for v in rows.values()))
    return record,res


def timeout(a,predelete=False):
    """Record an incomplete timing job only as an expense and a protocol deviation."""
    assert a=='wmatch'
    D=Path('runs')/a
    root=D/'archive'
    jid,name,part,status,code,secs,tres,wd=(D/'accounting.psv').read_text().strip().split('|')
    assert (name,part,status,wd)==('n2_'+a,'gpu','TIMEOUT',NS+'/'+a)
    assert jid.isdigit() and re.findall(r'^Submitted batch job (\d+)$',(D/'submit.log').read_text(),re.M)==[jid]
    assert re.search(r'gres/gpu=1(,|$)',tres) and 0<int(secs)<=21600
    source=(root/'COMMIT.txt').read_text().strip()
    assert re.fullmatch('[0-9a-f]{40}',source)
    staged=manifest(root/'MANIFEST.sha256')
    assert staged['frozen.npz']==sha(Path('frozen.npz'))
    for p,h in staged.items():
        if p=='COMMIT.txt': continue
        path='cluster/job.sh' if p=='job.sh' else p
        blob=subprocess.check_output(['git','show',source+':experiments/conv-ns2d/v3/'+path])
        assert hashlib.sha256(blob).hexdigest()==h
    transfer=manifest(D/'TRANSFER.sha256')
    for p,h in transfer.items():
        assert sha(root/p)==h
    assert all(transfer['./'+p]==h for p,h in staged.items())
    log=(root/'logs'/f'{jid}.out').read_text()
    assert f'dir={wd} job={jid} source_commit={source}' in log
    assert 'jax_backend=gpu\n' in log and 'x64=True precision=highest match' in log
    assert 'ALL-DONE' not in log and not (root/'output/COMPLETE').exists()
    if not predelete:
        assert (D/'deleted').read_text().strip()==jid+' '+wd
    return dict(attempt=a,job=jid,status=status,seconds=int(secs),commit=source,
                completed=len(re.findall('^timed ',log,re.M)),gpu=log.splitlines()[1],
                transfer=sha(D/'TRANSFER.sha256'))


if __name__=='__main__':
    attempt = sys.argv[1]
    pre = '--predelete' in sys.argv
    rec,_ = verify(attempt,pre)
    if not pre:
        Path(f'checks/accept-{attempt}.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    print('VERIFIED' if pre else 'ACCEPTED',attempt,rec)
