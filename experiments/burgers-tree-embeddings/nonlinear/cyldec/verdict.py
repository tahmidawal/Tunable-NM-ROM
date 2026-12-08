"""Derive the comparison verdict from actual repeated rows and exact checks.

This is an offline audit. It neither selects configurations nor fits a model.
Numerical checks can support a repeated row only when their base has the same
physical configuration, representation, and force reference.
"""
import common as C
import argparse,json
from pathlib import Path

PRIMARY=('trained','pod','native')

def audit_core(path):
    data=json.loads(Path(path).read_text());sources=data['meta']['sources']
    frozen=json.loads((C.HERE/'plans/re95-frontier-freeze.json').read_text())
    expected={'nonlinear/cyldec/'+k:v for k,v in frozen['physics_sha256'].items()
              if not k.startswith('job_') and k!='freeze.py'}
    expected.update(frozen['dependency_sha256'])
    assert all(sources.get(k)==v for k,v in expected.items()),('Different online equations',str(path))
    return expected

def method(row):
    return 'native' if row.get('panel','').startswith('native_') else row.get('kind')

def signature(row):
    cfg=dict(row['invocation_config'])
    for k in ('out','repeat','clear_cache','plan','kinds','tolerances','model'):
        cfg.pop(k,None)
    p,t,l=row['setting'].split(':')
    return dict(config=cfg,setting=[int(p),float(t),int(l)],method=method(row),
                model_sha256=row.get('model_sha256'),reference_sha256=row.get('reference_sha256'),
                frozen_protocol_sha256=row.get('frozen_protocol_sha256'))

def row_at(entry):
    path=Path(entry['file']);assert C.sha(path)==entry['sha256'],path
    d=json.loads(path.read_text());assert d['evidence_audit']['accepted']
    rows=[r for r in d['rows'] if r['key']==entry['key'] and r.get('panel')==entry.get('panel')]
    assert len(rows)==1,(entry,len(rows));return rows[0]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--comparison',default=str(C.HERE/'evidence/final-comparison.json'))
    ap.add_argument('--out',default=str(C.HERE/'evidence/verdict.json'));a=ap.parse_args()
    file=Path(a.comparison);comparison=json.loads(file.read_text());certificates=[]
    for f in sorted((C.HERE/'evidence').glob('*sensitivity.json')):
        for check in json.loads(f.read_text()).get('checks',[]):
            base=row_at(check['base']);row_at(check['check'])
            certificates.append(dict(file=str(f.relative_to(C.HERE)),sha256=C.sha(f),
                kind=check['kind'],qualified=check['qualified'],signature=signature(base),
                base_file=check['base']['file'],check_file=check['check']['file']))
    panels=[]
    for panel in comparison['panels']:
        core=audit_core(C.HERE/'evidence'/f"{panel['job']}-forces.json")
        methods={}
        for m in PRIMARY:
            if m not in panel['methods']:continue
            s=panel['methods'][m];sig=signature(s['cold'])
            assert all(signature(row)==sig for row in s['all_repetitions'])
            checks={k:[{n:v for n,v in c.items() if n!='signature'} for c in certificates
                       if c['signature']==sig and c['kind']==k] for k in ('half_step','backend')}
            for matches in checks.values():
                for c in matches:
                    audit_core(c['base_file']);audit_core(c['check_file'])
            # Retain every failed certificate. A retry cannot erase a failed
            # exact-base check or turn an incomplete check set into a pass.
            qualified=all(v and all(c['qualified'] for c in v) for v in checks.values())
            methods[m]=dict(complete=s['complete'],all_force_admitted=s['all_force_admitted'],
                            checks=checks,numerically_qualified=qualified,
                            qualified_for_comparison=qualified and s['complete'] and s['all_force_admitted'])
        ratios=[]
        for r in panel['comparisons']:
            qualified=methods.get('trained',{}).get('qualified_for_comparison',False) and methods.get(r['control'],{}).get('qualified_for_comparison',False)
            ratios.append(dict(**r,comparison_qualified=qualified,
                lower_evolved_count=r['trained_over_control_unknowns']<1.,
                lower_whole_run_time=r['trained_over_control_seconds_per_unit']<1.,
                lower_developed_time=r['trained_over_control_developed_seconds_per_unit']<1.))
        phases={}
        for phase in ('cold','median_warm_invocation'):
            required=[r for r in ratios if r['phase']==phase and r['control'] in ('pod','native')]
            phases[phase]=len(required)==2 and all(r['comparison_qualified'] and r['lower_evolved_count'] and r['lower_whole_run_time'] for r in required)
        re=next(iter(panel['methods'].values()))['cold']['invocation_config']['re']
        panels.append(dict(job=panel['job'],reynolds=re,online_core_sha256=core,methods=methods,ratios=ratios,
                           beats_both_primary_controls=phases,
                           all_selected_checks_measured=all(all(v['checks'][k] for k in ('half_step','backend')) for v in methods.values()) and len(methods)==3,
                           all_repetitions_complete=all(v['complete'] for v in methods.values()) and len(methods)==3))
    C.save(a.out,dict(comparison_sha256=C.sha(file),panels=panels,
        primary_win_in_both_phases_and_reynolds=len(panels)==2 and {v['reynolds'] for v in panels}=={95.,100.} and all(all(v['beats_both_primary_controls'].values()) for v in panels),
        note='Ratios use actual same-allocation cold or median-warm invocations. A win additionally needs the full untrained-complement control if the primary controls are beaten. No cross-hardware equal-accuracy speedup follows from cited context.'))
    print([(v['reynolds'],v['beats_both_primary_controls'],{m:s['qualified_for_comparison'] for m,s in v['methods'].items()}) for v in panels])
if __name__=='__main__':main()
