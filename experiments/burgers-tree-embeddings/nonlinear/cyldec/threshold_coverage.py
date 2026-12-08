"""Expose completed, failed, interrupted and unrun points in the primary grid."""
import common as C
import json

METHODS=('trained','pod','native');THRESHOLDS=(.03,.01,.003,.001)

def method(row):
    if row.get('kind') in ('trained','pod','bubble','poly'):return row['kind']
    if row.get('panel')=='native_polynomial' or row.get('panel','').startswith('native_'):return 'native'
    return row.get('scheme','unknown')

def main():
    observations=[];sources=[]
    model=C.sha(C.HERE/'models/selected.pkl')
    for file in sorted((C.HERE/'evidence').glob('cy*-forces.json')):
        data=json.loads(file.read_text())
        if not data.get('evidence_audit',{}).get('accepted'):continue
        for row in data['rows']:
            cfg=row.get('invocation_config',data['config']);m=method(row)
            if cfg.get('re') not in (100.,95.) or cfg.get('end')!=8. or row['repeat']!=0:continue
            if cfg.get('pressure_backend')!='direct' or cfg.get('dt_factor')!=1.6:continue
            if cfg.get('startup_factor')!=.8 or cfg.get('startup_until')!=.5:continue
            p,tol,lmax=row['setting'].split(':');tol=float(tol)
            if int(p)!=2 or int(lmax)!=5:continue
            if m in ('trained','pod') and row.get('model_sha256')!=model:continue
            if m not in (*METHODS,'bubble','poly'):continue
            observations.append(dict(reynolds=cfg['re'],method=m,threshold=tol,status=row['status'],
                force_admitted=bool(row.get('single_cycle_force_admitted')),key=row['key'],panel=row.get('panel'),
                file=str(file.relative_to(C.HERE)),file_sha256=C.sha(file),
                observed_final_time=row.get('observed_final_time'),errors=row.get('single_cycle_errors'),
                mean_unknowns=row.get('mean_unknowns'),seconds_per_time=row.get('seconds_per_time'),gpu=data['meta']['gpu']))
        sources.append(dict(file=str(file.relative_to(C.HERE)),sha256=C.sha(file)))
    grids={}
    for re in (100.,95.):
        grid=[]
        for m in METHODS:
            for t in THRESHOLDS:
                rows=[v for v in observations if v['reynolds']==re and v['method']==m and v['threshold']==t]
                complete=[v for v in rows if v['status']=='ok' and abs((v['observed_final_time'] or 0.)-8.)<1e-10]
                status='complete' if complete else 'numerical failure' if any(v['status']=='failed' for v in rows) else 'interrupted' if rows else 'unrun'
                grid.append(dict(reynolds=re,method=m,threshold=t,coverage=status,observations=rows))
        grids[re]=grid
    grid=grids[100.]
    C.save(C.HERE/'evidence/threshold-coverage.json',dict(primary_grid=grid,held_out_grid=grids[95.],all_observations=observations,sources=sources,
        all_primary_points_attempted=all(v['coverage']!='unrun' for v in grid),
        all_primary_points_completed=all(v['coverage']=='complete' for v in grid),
        note='Primary recipe: end8, low degree2/L5, direct pressure, factor1.6 with .8 startup until .5. Re100 primary coverage and prospective Re95 descriptive coverage are separate. Re95 outcomes cannot select configurations. Extra accuracy-frontier and optional format-control points remain visible. Different allocation times must not be ranked.'))
    print({m:{str(v['threshold']):v['coverage'] for v in grid if v['method']==m} for m in METHODS})
if __name__=='__main__':main()
