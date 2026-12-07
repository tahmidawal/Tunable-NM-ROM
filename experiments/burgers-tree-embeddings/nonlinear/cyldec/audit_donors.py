"""Check retained donor provenance and explicit training arrays before fitting."""
import common as C
import argparse,json
import numpy as np
from analyze_run import audit
from data import FORBIDDEN_REYNOLDS
from measure import assess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args();assert a.job.startswith('cy') and a.job.isalnum()
    root=C.HERE/'out/cluster'/a.job/'output';source=root/'result.json';result=json.loads(source.read_text())
    checked=audit(a.job,result);assert checked['accepted'] and result['status']=='complete'
    rows=[]
    for donor in result['donors']:
        assert donor['status']=='complete' and donor['reynolds'] not in FORBIDDEN_REYNOLDS
        folder=root/donor['subdirectory'];child=folder/'result.json';r=json.loads(child.read_text())
        assert C.sha(child)==donor['result_sha256'] and r['status']=='complete'
        file=folder/'training_leaves.npz';assert C.sha(file)==r['dataset_sha256']==donor['dataset_sha256']
        with np.load(file) as v:
            assert np.unique(v['reynolds']).tolist()==[donor['reynolds']]
            assert not np.isin(v['reynolds'],FORBIDDEN_REYNOLDS).any()
            assert np.isfinite(v['coefficients']).all() and np.isfinite(v['x']).all()
            count={int(l):int((v['level']==l).sum()) for l in np.unique(v['level'])}
            q=int(v['q']);base=int(v['base']);first=float(v['t'].min());last=float(v['t'].max())
        with np.load(folder/'flow_history.npz') as v:flow=assess(v['history'],None)
        rows.append(dict(reynolds=donor['reynolds'],dataset=str(file.relative_to(C.HERE)),dataset_sha256=C.sha(file),
                         samples_by_level=count,q=q,base=base,first_snapshot_time=first,last_snapshot_time=last,
                         reservoir_seed=int(r['meta']['seed'])+int(donor['reynolds']),statistics=flow['statistics'],
                         note='Independent donor; no Re100 reference comparison or force admission is assigned.'))
    C.save(C.HERE/'evidence'/f'{a.job}-data.json',dict(evidence_audit=checked,result_sha256=C.sha(source),
           donors=rows,scored_reynolds_excluded=list(FORBIDDEN_REYNOLDS),accepted=True))
    for row in rows:print(row['reynolds'],row['samples_by_level'],row['first_snapshot_time'],row['last_snapshot_time'])
if __name__=='__main__':main()
