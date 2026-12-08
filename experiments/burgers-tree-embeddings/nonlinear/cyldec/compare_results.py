"""Pair force/count/cost evidence from complete same-allocation repetitions.

The median warm row is an actual invocation. No force or count observation is
borrowed from a separate solve to label a timing. All repetitions, including
failures and outliers, remain in the derived comparison.
"""
import common as C
import argparse,json
from pathlib import Path
from measure import repetition_summary

def method(row):
    if row.get('scheme')=='weakly_compressible':return 'released'
    if row.get('panel','').startswith('native_'):return 'native'
    return row.get('kind',row.get('scheme','unknown'))

def compact(row):
    keys=('key','panel','kind','scheme','repeat','status','setting','force_admitted','force_admission_reasons',
          'statistics','errors','single_cycle_statistics','single_cycle_errors','single_cycle_interval','single_cycle_force_admitted',
          'wall_seconds','seconds_per_time','developed_seconds_per_time',
          'mean_unknowns','mean_leaves','mean_reduced_leaves','mean_trained_leaves',
          'mean_low_velocity_unknowns','mean_latent_unknowns','mean_polynomial_bubble_unknowns',
          'mean_pressure_coefficients','weak_divergence_max','poisson_residual_max','steps',
          'regrids','fit_count','history_path','history_sha256','model_sha256',
          'reference_sha256','frozen_protocol_sha256','invocation_config','error')
    return {k:row[k] for k in keys if k in row}

def summarize(name):
    path=C.HERE/'evidence'/f'{name}-forces.json';data=json.loads(path.read_text())
    assert data['evidence_audit']['accepted'] and data['evidence_audit']['timing_isolation_verified']
    methods={}
    for row in data['rows']:
        m=method(row);assert row.get('repeat') is not None
        methods.setdefault(m,[]).append(row)
    summaries={}
    for m,rows in methods.items():
        settings={r['setting'] for r in rows};assert len(settings)==1,(m,settings)
        cold=[r for r in rows if r['repeat']==0];assert len(cold)==1
        warm=[r for r in rows if r['repeat']>0];ok=[r for r in warm if r['status']=='ok']
        summary=dict(cold=compact(cold[0]),all_repetitions=[compact(r) for r in rows],
                     complete=len(warm)>=3 and len(ok)==len(warm) and cold[0]['status']=='ok',
                     all_force_admitted=all(r.get('force_admitted',False) and r.get('single_cycle_force_admitted',False) for r in rows))
        if ok:
            times=[r['seconds_per_time'] for r in ok];s=repetition_summary(times)
            median_row=min(ok,key=lambda r:abs(r['seconds_per_time']-s['median']))
            # Three completed warm runs have an observed median. If a run
            # failed, retain the partial distribution without inventing an
            # accuracy/count observation at an unobserved averaged timing.
            if abs(median_row['seconds_per_time']-s['median'])<1e-12:
                summary['median_warm_invocation']=compact(median_row)
            summary.update(warm=s,
                           warm_whole_seconds=repetition_summary([r['wall_seconds'] for r in ok]),
                           warm_developed_seconds_per_unit=repetition_summary([r['developed_seconds_per_time'] for r in ok]))
        summaries[m]=summary
    comparisons=[]
    if 'trained' in summaries:
        trained=summaries['trained']
        for control in ('pod','native','bubble'):
            if control not in summaries:continue
            other=summaries[control]
            for phase in ('cold','median_warm_invocation'):
                if phase not in trained or phase not in other:continue
                a=trained[phase];b=other[phase]
                if a['status']!='ok' or b['status']!='ok':continue
                comparisons.append(dict(control=control,phase=phase,trained_key=a['key'],control_key=b['key'],
                    trained_over_control_unknowns=a['mean_unknowns']/b['mean_unknowns'],
                    trained_over_control_seconds_per_unit=a['seconds_per_time']/b['seconds_per_time'],
                    trained_over_control_developed_seconds_per_unit=a['developed_seconds_per_time']/b['developed_seconds_per_time'],
                    both_force_admitted=bool(a['force_admitted'] and b['force_admitted'] and a.get('single_cycle_force_admitted') and b.get('single_cycle_force_admitted')),
                    note='Both rows from this same allocation; numerical qualification is reported separately.'))
    return dict(job=name,source_evidence_sha256=C.sha(path),source_commit=data['meta']['commit'],
                gpu=data['meta']['gpu'],job_id=data['meta']['job'],evidence_audit=data['evidence_audit'],
                methods=summaries,comparisons=comparisons,
                all_repeated_methods_complete=all(r['complete'] for r in summaries.values()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('jobs',nargs='+');ap.add_argument('--out',required=True);a=ap.parse_args()
    assert all(name.startswith('cy') and name.isalnum() for name in a.jobs)
    panels=[summarize(name) for name in a.jobs]
    C.save(a.out,dict(panels=panels,note='Actual paired cold and median-warm invocations; every warm repetition retained. Admission and numerical checks are separate gates.'))
    for panel in panels:
        print(panel['job'],{m:(v['complete'],v['all_force_admitted'],v.get('warm',{}).get('median')) for m,v in panel['methods'].items()})
if __name__=='__main__':main()
