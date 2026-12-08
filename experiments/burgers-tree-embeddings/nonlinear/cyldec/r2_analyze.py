"""Strict one-percent force screens and independent replacement-count audit."""
import common as C
import argparse,json
import numpy as np
from analyze_run import analyze
from measure import assess,repetition_summary
from bench import cylinder_case as CY
from r2_metrics import event_metrics,energy_diagnostic,natural_event_metrics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args();result=analyze(a.job)
    raw=json.loads((C.HERE/'out/cluster'/a.job/'output/result.json').read_text())
    assert raw.get('round')==2,'Use the original analyzer for historical enrichment-only panels'
    groups={}
    for row in result['rows']:
        config=row.get('invocation_config',raw['config']);ref=CY.REFERENCE if config['re']==100. else row.get('reference',raw.get('reference'))
        if row['status']=='ok':
            matches=[r for r in raw['rows'] if r['key']==row['key'] and r.get('panel')==row.get('panel')]
            if not matches:
                child=json.loads((C.HERE/'out/cluster'/a.job/'output'/row['subdirectory']/'result.json').read_text())
                matches=[r for r in child['rows'] if r['key']==row['key']]
            assert len(matches)==1;rr=matches[0]
            with np.load(C.HERE/row['history_path']) as v:h=np.column_stack([v[k] for k in ('t','cd','cl','dp','leaves')+(('divergence',) if 'divergence' in v else ())])
            row.update(assess(h,ref,max_error=.01))
            errors=row.get('single_cycle_errors')
            row['single_cycle_force_admitted']=bool(row['force_admitted'] and errors and all(v<=.01 for v in errors.values()))
            row['joint_force_admitted']=row['force_admitted'] and row['single_cycle_force_admitted']
            row['single_cycle_note']='Literal last complete developed period; stationary and literal force errors must both pass one percent.'
            if row.get('kind')!='released':
                advance=sum(interval[2] for interval in rr.get('intervals',[]))
                adapt=sum(event[3 if row.get('replacement_state') else 2] for event in rr.get('changes',[]))
                initial=row.get('initial_seconds',0.);configuration=row.get('configuration_seconds',0.)
                other=row['wall_seconds']-advance-adapt-initial-configuration
                assert other>=-1e-6,('Overlapping timing components',other)
                row['timing_components_seconds']=dict(configuration=configuration,initialization=initial,
                    batched_time_advances=advance,adaptation_fits_and_rebuilds=adapt,other_measured_overhead=max(0.,other),
                    note='Disjoint recorded wall-clock components from this complete invocation. Other includes field reconstruction outside advances, diagnostics, sample callbacks and retained output. Pressure/velocity solves inside advances and rebuilds are included there, not separately subtracted.')
        if row.get('replacement_state') and row['status']=='ok':
            end=config['end'];last=0.;count=18*rr['initial_leaves'];total=0.;latent=0.;lc=0.
            for change in rr['changes']:
                t,L,R=change[:3];total+=(t-last)*count;latent+=(t-last)*lc
                count=18*(L-R)+change[7]+change[8];lc=change[8];last=t
            total+=(end-last)*count;latent+=(end-last)*lc
            gaps=dict(mean_unknowns=abs(total/end-row['mean_unknowns']),mean_reduced_coordinates=abs(latent/end-row['mean_reduced_coordinates']))
            assert max(gaps.values())<1e-6,gaps
            row['event_count_audit']=dict(passed=True,absolute_gaps=gaps)
            whole=event_metrics(rr,end);developed=event_metrics(rr,end,max(0.,end-2.))
            assert abs(whole['mean_unknowns']-row['mean_unknowns'])<1e-6
            row['event_replayed_whole_counts']=whole;row['developed_counts']=developed
            row['coordinate_energy_diagnostic']=energy_diagnostic(rr,max(0.,end-2.))
            row['wake_region_definition']='All levels of whole interior leaves with xlo>=.26, xhi<=1.8, ylo>0 and yhi<.41. This denominator includes native fine leaves and is not restricted to supported decoder levels.'
        elif row['status']=='ok' and row.get('kind')!='released':
            end=config['end'];degree=int(row['setting'].split(':')[0]);pressure_degree=config.get('pressure_degree')
            if pressure_degree is None:pressure_degree=degree-1
            whole=natural_event_metrics(rr,end,0.,h[0,4],degree,pressure_degree)
            late=natural_event_metrics(rr,end,max(0.,end-2.),h[0,4],degree,pressure_degree)
            gaps=dict(mean_unknowns=abs(whole['mean_unknowns']-row['mean_unknowns']),
                mean_pressure_coefficients=abs(whole['mean_pressure_coefficients']-row['mean_pressure_coefficients']))
            assert max(gaps.values())<1e-6,gaps
            row.update(event_count_audit=dict(passed=True,absolute_gaps=gaps),event_replayed_whole_counts=whole,developed_counts=late)
        if row['status']=='ok':
            key=(row.get('panel'),row.get('kind','natural'),row['setting'],config.get('dt_factor'))
            groups.setdefault(key,[]).append(row)
    result['repetition_summaries']=[]
    for key,rows in groups.items():
        warm=[r['seconds_per_time'] for r in rows if r['repeat']>0]
        result['repetition_summaries'].append(dict(panel=key[0],kind=key[1],setting=key[2],dt_factor=key[3],
            warm=repetition_summary(warm) if warm else None,cold_seconds_per_time=next((r['seconds_per_time'] for r in rows if r['repeat']==0),None),
            qualified_warm_count=sum(r['repeat']>0 and r.get('joint_force_admitted',False) for r in rows)))
    C.save(C.HERE/'evidence'/f'{a.job}-r2.json',result)
    for row in result['rows']:print(row.get('panel'),row['key'],row['status'],row.get('joint_force_admitted'),row.get('single_cycle_errors'),row.get('mean_unknowns'),row.get('seconds_per_time'))
if __name__=='__main__':main()
