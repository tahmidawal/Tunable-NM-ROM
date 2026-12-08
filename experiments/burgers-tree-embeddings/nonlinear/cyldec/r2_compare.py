"""Same-allocation repeated comparison with exact numerical certificates."""
import common as C
import argparse,json
from r2_evidence import read_job,pointer,signature,row_at
from measure import repetition_summary

KINDS=('trained','pod','bubble','poly','natural')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',required=True)
    ap.add_argument('--sensitivity',default='evidence/r2-sensitivity.json');a=ap.parse_args()
    sensitivity=json.loads((C.HERE/a.sensitivity).read_text());certificates=[]
    for check in sensitivity['checks']:
        base=row_at(check['base']);row_at(check['check_row'])
        assert signature(base)==check['base_signature']
        certificates.append(check)
    panels=[]
    for name in a.jobs.split(','):
        file,data=read_job(name);assert 'A100' in data['meta']['gpu']
        isolation=data['evidence_audit']['timing_isolation_verified'];methods={}
        for kind in KINDS:
            rows=[r for r in data['rows'] if r.get('kind','natural')==kind]
            assert rows,kind
            sig=signature(rows[0]);assert all(signature(r)==sig for r in rows)
            complete=len(rows)==4 and sorted(r['repeat'] for r in rows)==[0,1,2,3] and all(r['status']=='ok' for r in rows)
            cold=next(r for r in rows if r['repeat']==0);warm=[r for r in rows if r['repeat']>0 and r['status']=='ok']
            whole=repetition_summary([r['seconds_per_time'] for r in warm]) if warm else None
            developed=repetition_summary([r['developed_seconds_per_time'] for r in warm]) if warm else None
            median=sorted(warm,key=lambda r:r['seconds_per_time'])[len(warm)//2] if warm else None
            force=complete and all(r.get('joint_force_admitted',False) for r in rows)
            structural=kind!='trained' or complete and all(min(r['event_replayed_whole_counts']['wake_reduced_coordinate_fraction'],
                r['event_replayed_whole_counts']['wake_reduced_area_fraction'],r['developed_counts']['wake_reduced_coordinate_fraction'],
                r['developed_counts']['wake_reduced_area_fraction'])>.5 for r in rows)
            certs={variant:[check for check in certificates if check['base_signature']==sig and check['check']==variant] for variant in ('half','tight_cg')}
            numerical=all(values and all(v['qualified'] for v in values) for values in certs.values())
            methods[kind]=dict(complete=complete,all_force_admitted=force,structural_qualified=structural,
                numerically_qualified=numerical,qualified=bool(complete and force and numerical and structural and isolation),
                numerical_checks=certs,cold=cold,median_warm_invocation=median,warm_whole=whole,warm_developed=developed,
                repetitions=[pointer(file,data,row) for row in rows])
        ratios=[]
        for phase in ('cold','median_warm_invocation'):
            learned=methods['trained'][phase]
            for control in ('pod','bubble','poly','natural'):
                baseline=methods[control][phase]
                if learned is None or baseline is None or learned['status']!='ok' or baseline['status']!='ok':continue
                ratios.append(dict(phase=phase,control=control,
                    qualified=methods['trained']['qualified'] and methods[control]['qualified'],
                    trained_over_control_unknowns=learned['mean_unknowns']/baseline['mean_unknowns'],
                    trained_over_control_whole_time=learned['seconds_per_time']/baseline['seconds_per_time'],
                    trained_over_control_developed_time=learned['developed_seconds_per_time']/baseline['developed_seconds_per_time']))
        wins={}
        for phase in ('cold','median_warm_invocation'):
            relevant=[r for r in ratios if r['phase']==phase and r['control'] in ('pod','bubble','natural')]
            wins[phase]=len(relevant)==3 and all(r['qualified'] and r['trained_over_control_unknowns']<1. for r in relevant) and next(r for r in relevant if r['control']=='natural')['trained_over_control_whole_time']<=1.
        re=methods['trained']['cold']['invocation_config']['re']
        panels.append(dict(job=name,reynolds=re,meta=data['meta'],timing_isolation_verified=isolation,methods=methods,ratios=ratios,learned_win=wins))
    complete_re={p['reynolds'] for p in panels}=={95.,100.} and len(panels)==2
    win=complete_re and all(all(p['learned_win'].values()) for p in panels)
    details=[]
    for panel in panels:
        parts=[]
        for kind,method in panel['methods'].items():
            if not method['qualified']:
                failures=[tag for tag,key in [('complete repeats','complete'),('joint force screens','all_force_admitted'),('wake majority','structural_qualified'),('numerical checks','numerically_qualified')] if not method[key]]
                parts.append(kind+' lacks '+', '.join(failures))
        if parts:details.append(f"Re{panel['reynolds']:g}: "+'; '.join(parts)+'.')
        for ratio in panel['ratios']:
            if ratio['phase']=='median_warm_invocation' and ratio['control'] in ('pod','bubble','natural'):
                details.append(f"Re{panel['reynolds']:g} trained/{ratio['control']} evolved count {ratio['trained_over_control_unknowns']:.6g}, warm whole-run time {ratio['trained_over_control_whole_time']:.6g}; matched qualification {ratio['qualified']}.")
    verdict=('The trained replacement leaves meet the declared learned-win criterion on Re100 and frozen Re95.' if win else 'No learned-leaf win is established under the declared qualification and comparison criteria.')+' '+' '.join(details)
    C.save(C.HERE/'evidence/r2-comparison.json',dict(panels=panels,sensitivity_sha256=C.sha(C.HERE/a.sensitivity),learned_win=win,
        note='Every ratio pairs complete actual invocations on one allocation. Warm whole and developed timing medians are separate descriptive arrays; warm comparison uses the actual invocation at the median whole-run time. No timing sample is discarded.'))
    C.save(C.HERE/'evidence/r2-verdict.json',dict(learned_win=win,complete_reynolds_panels=complete_re,plain_verdict=verdict))
    print(verdict)
if __name__=='__main__':main()
