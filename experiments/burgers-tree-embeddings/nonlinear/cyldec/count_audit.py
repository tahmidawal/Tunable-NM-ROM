"""Independently integrate stored leaf/type changes to audit evolved counts."""
import common as C
import argparse,json
import numpy as np

def average(events,begin,end):
    times=events[:,0];stop=np.r_[times[1:],end]
    duration=np.maximum(0.,np.minimum(stop,end)-np.maximum(times,begin))
    assert abs(duration.sum()-(end-begin))<1e-10
    return duration@events[:,1:]/(end-begin)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--out',required=True);a=ap.parse_args()
    assert a.job.startswith('cy') and a.job.isalnum()
    ev=C.HERE/'evidence'/f'{a.job}-forces.json';data=json.loads(ev.read_text());assert data['evidence_audit']['accepted']
    rawfile=C.HERE/'out/cluster'/a.job/'output/result.json';raw=json.loads(rawfile.read_text());rows=[]
    for row in raw['rows']:
        if row['status']!='ok' or not row.get('changes'):continue
        derived=next(v for v in data['rows'] if (v.get('panel'),v['key'])==(row.get('panel'),row['key']))
        history=C.HERE/derived['history_path'];assert C.sha(history)==derived['history_sha256']
        with np.load(history) as h:initial_leaves=int(h['leaves'][0])
        mixed='leaf_low_velocity_coefficients' in row;p=int(row['setting'].split(':')[0])
        bulk=row['leaf_low_velocity_coefficients'] if mixed else 2*(p+1)**2
        high=row['leaf_enrichment_dimension'] if mixed else 0
        events=[[0.,initial_leaves,0.]]
        for change in row['changes']:events.append([change[0],change[1],change[2] if mixed else 0.])
        events=np.asarray(events);cfg=row.get('invocation_config',raw['config']);end=cfg['end']
        full=average(events,0.,end);developed=average(events,max(0.,end-2.),end)
        unknowns=bulk*full[0]+high*full[1];late=bulk*developed[0]+high*developed[1]
        gap=abs(unknowns-row['mean_unknowns'])/max(1.,row['mean_unknowns']);assert gap<1e-10,(row['key'],gap)
        pressure=(cfg.get('pressure_degree')+1 if cfg.get('pressure_degree') is not None else p)**2
        rows.append(dict(key=row['key'],panel=row.get('panel'),repeat=row['repeat'],
            whole_mean_unknowns=float(unknowns),developed_mean_unknowns=float(late),
            whole_mean_pressure_coefficients=float(pressure*full[0]),developed_mean_pressure_coefficients=float(pressure*developed[0]),
            whole_mean_enriched_leaves=float(full[1]),developed_mean_enriched_leaves=float(developed[1]),
            relative_difference_from_solver_count=float(gap),bulk_coordinates_per_leaf=bulk,enrichment_coordinates_per_active_leaf=high))
    C.save(a.out,dict(accepted=True,job=a.job,evidence_sha256=C.sha(ev),raw_sha256=C.sha(rawfile),rows=rows,
        note='Independent integration of stored post-regrid leaf/type events and the initial recorded mesh. Whole means match the solver accumulator; developed means cover its last two simulated time units. Pressure and reconstructed/work arrays remain auxiliary.'))
    print('Count audit accepted for',len(rows),'complete invocations; maximum relative gap',max(v['relative_difference_from_solver_count'] for v in rows))
if __name__=='__main__':main()
