"""Bind the retained natural-polynomial ladder to unchanged current equations."""
import common as C
import numpy as np
import hashlib,subprocess
from analyze_run import analyze
from measure import assess
from bench import cylinder_case as CY

PHYSICS=['solver.py','implicit.py','direct_implicit.py','viscous.py','pressure.py','direct_pressure.py','step_schedule.py']

def driver_online(source):
    text=source[source.index("    schemes=['explicit'"):]
    return text.replace('assessment=assess(hist,reference,a.window)','assessment=assess(hist,CY.REFERENCE if a.re==100. else None,a.window)')

def main():
    rows=[];sources=[]
    for name in ('cycmpfront17','cycmp0110','cycmpn00319'):
        result=analyze(name);assert result['evidence_audit']['accepted']
        for file in PHYSICS:assert C.sha(C.HERE/file)==result['meta']['sources']['nonlinear/cyldec/'+file],file
        old=subprocess.check_output(['git','show',result['meta']['commit']+':experiments/burgers-tree-embeddings/nonlinear/cyldec/job_poly.py'],text=True)
        current=(C.HERE/'job_poly.py').read_text();assert driver_online(old)==driver_online(current),'Changed online invocation block'
        source=dict(job=name,source_commit=result['meta']['commit'],audit=result['evidence_audit'],raw=result['derived_from'],
                    driver_online_sha256=hashlib.sha256(driver_online(current).encode()).hexdigest(),
                    driver_note='The timed invocation block is identical after normalizing the Re100 reference expression. An earlier wrapper lacks the later Re95-only reference/freeze arguments; no Re100 evolution or timing code changed.')
        sources.append(source)
        for row in result['rows']:
            cfg=row['invocation_config']
            if cfg.get('scheme')!='implicit' or row.get('kind') is not None or not row['setting'].startswith('2:'):continue
            assert cfg['re']==100. and row['status']=='ok'
            with np.load(C.HERE/row['history_path']) as v:h=np.column_stack([v[k] for k in ('t','cd','cl','dp','leaves','divergence')])
            row.update(assess(h,CY.REFERENCE,max_error=.01));row['single_cycle_force_admitted']=bool(row['force_admitted'] and all(v<=.01 for v in row['single_cycle_errors'].values()))
            row.update(joint_force_admitted=row['single_cycle_force_admitted'],kind='natural',retained_job=name,retained_source=result['meta']['commit'],physics_reuse_verified=True)
            rows.append(row)
    C.save(C.HERE/'evidence/r2-retained-native-sweep.json',dict(rows=rows,sources=sources,physics_sha256={f:C.sha(C.HERE/f) for f in PHYSICS},
        note='Complete retained natural-polynomial invocations with unchanged equations. Force/count/time remain paired within each row. Different allocations: never use their times for cross-job ratios. Final selected controls must be remeasured alongside trained/POD/untrained leaves.'))
    for row in rows:print(row['retained_job'],row['setting'],row['joint_force_admitted'],row['mean_unknowns'])
if __name__=='__main__':main()
