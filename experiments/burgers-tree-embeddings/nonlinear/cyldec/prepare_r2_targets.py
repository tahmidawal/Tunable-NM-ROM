"""Create complete target ladders only from finished independent validation."""
import common as C
import argparse,json

PHYSICS=['r2_nested_solver.py','r2_nested_space.py','r2_nested_adapt.py','r2_linear.py','r2_interfaces.py','model.py','solver.py','hp_flux.py','pressure.py','direct_pressure.py','step_schedule.py','r2_nested_job.py']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validation',default='cyr2nval27');a=ap.parse_args()
    result=json.loads((C.HERE/f'evidence/{a.validation}-validation.json').read_text());assert result['evidence_audit']['accepted']
    assert result['status']=='complete' and result['trained_numerically_eligible']
    assert C.sha(C.HERE/'models/selected_r2.pkl')==result['model_sha256']
    weight=json.loads((C.HERE/'evidence/r2-weight-selection.json').read_text());assert weight['selected']==result['selected'] and weight['candidates']==result['candidates']
    for file in PHYSICS:assert C.sha(C.HERE/file)==result['meta']['sources']['nonlinear/cyldec/'+file],file
    protocol=json.loads((C.HERE/'plans/r2-target-protocol.json').read_text());assert protocol['fixed_before_any_replacement_target_score']
    selected=result['selected_online'];assert set(selected)=={'trained','pod','bubble','poly'}
    def args(kind,tolerances):
        return ['--model','{model}','--kinds',kind,'--tolerances',','.join(f'{t:g}' for t in tolerances),
            '--re','100','--end',str(protocol['full_startup_end']),'--lmax','5','--reduced-max-level',str(selected[kind]['reduced_max_level']),
            '--dt-factor',str(selected[kind]['dt_factor']),'--native-step-factor','1.6','--startup-factor','.8','--startup-until','.5',
            '--poisson-tol','1e-7','--pressure-backend','direct','--regrid-time','.05','--sample','.002','--repeat','1','--clear-cache']
    natural=['--plan','2:0.04:5','--scheme','implicit','--pressure-backend','direct','--re','100','--end',str(protocol['full_startup_end']),
        '--dt-factor','1.6','--startup-factor','.8','--startup-until','.5','--poisson-tol','1e-7','--regrid-time','.05','--sample','.002','--repeat','1','--clear-cache']
    ladder=protocol['thresholds']
    for name,tols in [('primary',ladder[:-1]),('fine',ladder[-1:])]:
        plan=[dict(name=kind,driver='nested',args=args(kind,tols)) for kind in ('trained','pod','bubble','poly')]
        plan.append(dict(name='natural',driver='natural_r2',args=natural))
        C.save(C.HERE/f'plans/r2-100-{name}.json',plan)
    C.save(C.HERE/'evidence/r2-target-preparation.json',dict(validation_job=a.validation,validation_sha256=C.sha(C.HERE/f'evidence/{a.validation}-validation.json'),
        model_sha256=result['model_sha256'],selected_training_model=result['selected_training_model'],selected_online=selected,
        physics_sha256={f:C.sha(C.HERE/f) for f in PHYSICS},protocol_sha256=C.sha(C.HERE/'plans/r2-target-protocol.json'),
        target_score_observed=False,note='Full initial ladder and identical selected natural control. Timing ratios are allowed only within one allocation; all final selected settings require new same-allocation repetitions.'))
    print(selected)
if __name__=='__main__':main()
