"""Construct the held-out numerical reference from audited full trajectories."""
import common as C
import argparse,json
from pathlib import Path

KEYS=('CD_max','CL_max','St','dp')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    file=Path(a.evidence);result=json.loads(file.read_text());assert result['evidence_audit']['accepted']
    rows={row['panel']:row for row in result['rows']}
    primary=rows['reference95'];half=rows['reference95_half'];order=rows['reference95_order']
    reasons=[]
    for name,row in rows.items():
        config=row['invocation_config'];assert config['re']==95. and config['poisson_tol']==1e-8
        stats=row.get('statistics',{})
        if row['status']!='ok' or stats.get('cycles',0)<4:reasons.append(name+': incomplete trajectory/cycles')
        if stats.get('period_spread',1)>=.005 or stats.get('cycle_amplitude_spread',1)>=.005:reasons.append(name+': nonstationary cycles')
        if row.get('poisson_residual_max',1)>1.1e-8:reasons.append(name+': pressure residual')
    statistics={key:primary['statistics'][key] for key in KEYS}
    time={key:abs(half['statistics'][key]-statistics[key])/abs(statistics[key]) for key in KEYS}
    space={key:abs(order['statistics'][key]-statistics[key])/abs(statistics[key]) for key in KEYS}
    single=primary['single_cycle_statistics']
    single_time={key:abs(half['single_cycle_statistics'][key]-single[key])/abs(single[key]) for key in KEYS}
    single_space={key:abs(order['single_cycle_statistics'][key]-single[key])/abs(single[key]) for key in KEYS}
    if max(time.values())>=.003:reasons.append('half-step change at least 0.3%')
    if max(space.values())>=.01:reasons.append('order check change at least 1%')
    if max(single_time.values())>=.003:reasons.append('single-cycle half-step change at least 0.3%')
    if max(single_space.values())>=.01:reasons.append('single-cycle order change at least 1%')
    C.save(a.out,dict(reynolds=95.,qualified_reference=not reasons,qualification_reasons=reasons,
           statistics=statistics,relative_half_step_changes=time,relative_order_changes=space,
           single_cycle_statistics=single,single_cycle_interval=primary['single_cycle_interval'],
           single_cycle_relative_half_step_changes=single_time,single_cycle_relative_order_changes=single_space,
           source_evidence_sha256=C.sha(file),source_evidence=str(file),
           note='Numerical reference, not external truth. Order check uses the same finest immersed geometry and a different polynomial degree/step factor; observed differences are a sensitivity envelope, not rigorous error bounds. Report them next to all Re95 errors. Pressure uses tight CG in all three trajectories; independent Re100 tolerance evidence is reported separately.'))
    print('qualified_reference',not reasons,'time',time,'order',space,'reasons',reasons)
if __name__=='__main__':main()
