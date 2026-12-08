"""Summarize retained nonoverlapping online clock categories, without retiming."""
import common as C
import argparse,json
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--out',required=True);a=ap.parse_args()
    assert a.job.startswith('cy') and a.job.isalnum()
    ev=C.HERE/'evidence'/f'{a.job}-forces.json';data=json.loads(ev.read_text());assert data['evidence_audit']['accepted']
    rawfile=C.HERE/'out/cluster'/a.job/'output/result.json';raw=json.loads(rawfile.read_text());rows=[]
    for row in raw['rows']:
        if row['status']!='ok' or 'intervals' not in row:continue
        intervals=np.asarray(row['intervals']);changes=np.asarray(row.get('changes',[]))
        advance=float(intervals[:,2].sum());adapt=float(changes[:,-1].sum()) if changes.size else 0.
        initial=row['initial_seconds'];configuration=row.get('configuration_seconds',0.);whole=row['wall_seconds']
        other=whole-advance-adapt-initial-configuration
        assert other>=-1e-6,(row['key'],other)
        rows.append(dict(key=row['key'],panel=row.get('panel'),repeat=row['repeat'],setting=row['setting'],
                         whole_seconds=whole,advance_seconds=advance,adapt_seconds=adapt,initial_seconds=initial,
                         configuration_seconds=configuration,other_seconds=other,
                         advance_fraction=advance/whole,adapt_fraction=adapt/whole,other_fraction=other/whole,
                         mean_unknowns=row['mean_unknowns'],steps=row['steps'],fit_count=row.get('fit_count'),
                         latent_fraction=row.get('mean_latent_unknowns',0.)/row['mean_unknowns'],
                         active_leaf_fraction=row.get('mean_reduced_leaves',0.)/row['mean_leaves']))
    C.save(a.out,dict(job=a.job,evidence_sha256=C.sha(ev),raw_sha256=C.sha(rawfile),rows=rows,
        note='Advance includes implicit velocity/pressure, full weak coupling and coordinate rates. Adapt includes prediction, leaf selection, fitting, transfer and new geometry/factors. Other includes diagnostics, CFL/decode work and retention. Categories do not isolate neural inference, and no runtime is borrowed from another solve.'))
    print('Profiled',len(rows),'retained invocations')
if __name__=='__main__':main()
