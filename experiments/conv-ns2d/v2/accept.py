"""Local verification adapted from conv-complexity/accept.py. Trust no cached acceptance."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from plan import QUAD, C, expected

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
    task = re.fullmatch('v(span|classical|train|match|scale|flor[a-d])[0-9]*',a).group(1)
    D = Path('runs')/a
    root = D/'archive'
    out = root/'output'
    res = load(out/'result.json')
    jid = res['job_id']
    assert jid.isdigit() and res['complete'] and res['task']==task and res['attempt']==a
    assert C==res['config']==load(root/'study.json')
    assert res['jax_backend']=='gpu' and res['x64'] is True and res['precision']=='highest'
    assert (out/'COMPLETE').read_text().strip()==jid
    assert re.findall(r'^Submitted batch job (\d+)$',(D/'submit.log').read_text(),re.M)==[jid]
    source = (root/'COMMIT.txt').read_text().strip()
    assert source==res['commit'] and re.fullmatch('[0-9a-f]{40}',source)
    prov = manifest(root/'MANIFEST.sha256')
    required=set('bank.py run.py plan.py audit.py reduced.py fd.py flow.py lm.py job.sh study.json COMMIT.txt'.split())
    if task=='train': required.add('train.py')
    if task.startswith('flor') or task in ('span','scale','match'): required.add('frozen.npz')
    if task in ('scale','match'): required.add('bench.py')
    assert set(prov)==required
    for p,h in prov.items():
        if p!='COMMIT.txt':
            path = 'cluster/job.sh' if p=='job.sh' else p
            blob = subprocess.check_output(['git','show',source+':experiments/conv-ns2d/v2/'+path])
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
    if task in ('span','train'):
        names.add('bank.npz')
    assert set(files)=={'output/'+k for k in names}=={'output/'+p.name for p in out.iterdir()}
    assert all(transfer['./'+k]==v for k,v in files.items())
    gate = load(out/'gate.json')
    assert gate==json.loads(next(t for t in log.splitlines() if t.startswith('independent gate ')).removeprefix("independent gate "))
    assert gate['hashes']=={p:files['output/'+p] for p in names-{'COMPLETE','gate.json'}}
    rows = res['rows']
    assert set(rows)==expected(task) and gate['status']=='pass' and gate["compared"]==sum(len(r["scores"]) for r in rows.values())
    for k,v in rows.items():
        if v.get("nonfinite"):
            assert not v["valid"] and not v["scores"] and task=="match" and v["seconds"]["total"]>0
            continue
        assert len(v["scores"])==(21 if task=="match" else 6) and np.isfinite(v['scores']).all()
        assert min(v['scores'])>=0
        if 'max_res' in v:
            assert (v["max_res"]<=C["newton"])==v["valid"]
        if k.startswith('cost/'):
            assert min(v['seconds'].values())>0
            if 'model' in k:
                t = v['seconds']
                assert abs(t['total']-sum(t[f] for f in ('project','evolve','decode')))<1e-10
    if task.startswith('flor') or task in ("scale","match","span"):
        assert sha(Path("frozen.npz"))==prov["frozen.npz"] and gate["bank_gap"]<1e-9
    if task in ("scale","match"):
        order=res["meta"]["timing_order"]
        assert len(order)==len(set(order)) and set(order)==set(rows)
    if task=='train':
        assert gate['bank_gap']<1e-9 and len(res['meta']['training'])==C['train_count']
    if task=='span':
        assert res['meta']['quadrature']==QUAD
        assert gate['bank_gap']<1e-9
        for r in C['widths']:
            b = res['meta']['bank'][str(r)]
            assert b['M']>r+2 and b['min_seen']>=C['energy'] and b['tensor_gap']<1e-9
    assert len(gate['controls'])==(4 if task=='span' else 1 if task=="train" else 3 if task=="match" else 2)
    assert min(min(z) for z in gate['controls'].values())>C['control']
    if not predelete:
        assert (D/'deleted').read_text().strip()==jid+' '+wd
    record = dict(attempt=a,job=jid,seconds=int(secs),gpu=res['gpu'],commit=source,
                  manifest=sha(root/'OUTPUTS.sha256'),transfer=sha(D/'TRANSFER.sha256'),
                  gate=gate,rows=len(rows),invalid=sum(not v['valid'] for v in rows.values()))
    return record,res


if __name__=='__main__':
    attempt = sys.argv[1]
    pre = '--predelete' in sys.argv
    rec,_ = verify(attempt,pre)
    if not pre:
        Path(f'checks/accept-{attempt}.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    print('VERIFIED' if pre else 'ACCEPTED',attempt,rec)
