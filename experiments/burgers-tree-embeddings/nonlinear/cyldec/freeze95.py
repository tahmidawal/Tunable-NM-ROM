"""Freeze the held-out grid and verification variants before reduced Re95 scores."""
import common as C
import json
from freeze import signature,validate

PHYSICS=('solver.py','pressure.py','viscous.py','implicit.py','mixed.py','mixed_viscous.py','hp_flux.py','solenoidal.py',
         'model.py','space.py','adapt.py','direct_pressure.py','direct_implicit.py','direct_mixed.py','step_schedule.py',
         'measure.py','job_mixed.py','job_poly.py','job_panel.py','freeze.py')

def main():
    provenance=json.loads((C.HERE/'models/provenance.json').read_text());selected=provenance['selection']['selected']
    assert C.sha(C.HERE/'models/selected.pkl')==selected['model_sha256']
    # Exact parser defaults plus prospective scored settings, independent of
    # any Re95 velocity/force output. Both reference paths are excluded from
    # the signature because they only score an already completed trajectory.
    mixed=dict(out='unused',pressure_backend=provenance['backend_selection']['selected'],startup_factor=.8,startup_until=.5,
               clear_cache=True,model='unused',kinds='trained,pod,bubble,poly',tolerances='.01',lmax=5,reduced_max_level=2,
               end=8.,re=95.,repeat=1,dt_factor=1.6,poisson_tol=1e-7,regrid_time=.05,
               reference_statistics='unused',frozen_protocol='unused',q=selected['q'],base=selected['base'])
    native=dict(out='unused',pressure_backend=mixed['pressure_backend'],startup_factor=.8,startup_until=.5,clear_cache=True,
                plan='2:.01:5',end=8.,re=95.,eta=5e-5,smooth=.15,inset=2.,dt_factor=1.6,poisson_tol=1e-7,
                regrid_time=.05,sample=.002,window=2.,repeat=1,no_body=False,pressure_degree=None,scheme='implicit',
                reference_statistics='unused',frozen_protocol='unused')
    invocations=[]
    for tol in ('.03','.01','.003','.001'):
        for kinds in ('trained,pod,bubble,poly','trained','pod','bubble','poly'):
            for repeat in (1,4):
                for variant in ('primary','half_step','tight_cg'):
                    if repeat==4 and variant!='primary':continue
                    cfg={**mixed,'tolerances':tol,'kinds':kinds,'repeat':repeat}
                    if variant=='half_step':cfg.update(dt_factor=.8,startup_factor=.4)
                    if variant=='tight_cg':cfg.update(pressure_backend='cg',poisson_tol=1e-8)
                    invocations.append(signature(cfg,selected['model_sha256']))
        for repeat in (1,4):
            for variant in ('primary','half_step','tight_cg'):
                if repeat==4 and variant!='primary':continue
                cfg={**native,'plan':f'2:{tol}:5','repeat':repeat}
                if variant=='half_step':cfg.update(dt_factor=.8,startup_factor=.4)
                if variant=='tight_cg':cfg.update(pressure_backend='cg',poisson_tol=1e-8)
                invocations.append(signature(cfg,None))
    target=C.HERE/'plans/re95-freeze.json'
    assert not target.exists(),'Never overwrite an existing held-out freeze'
    sources=['models/provenance.json','plans/compare100.json']+[f'plans/compare100tol{tag}.json' for tag in ('03','01','003','001')]
    C.save(target,dict(held_out_reynolds=95.,frozen_before_any_re95_reduced_score=True,
             physics_sha256={name:C.sha(C.HERE/name) for name in PHYSICS},
             dependency_sha256={str(path.relative_to(C.LANE)):C.sha(path) for path in
                 sorted((C.LANE/'release/adaptive-patch-tree/atree').glob('*.py'))+[C.LANE/'release/adaptive-patch-tree/bench/cylinder_case.py']},
             selection_evidence=[dict(file=name,sha256=C.sha(C.HERE/name)) for name in sources],
             policy='Transfer each reported Re100 configuration unchanged to Re95. Choose the coarsest Re100 force-admitted threshold that passes selected numerical checks, using only Re100 evidence. Re95 outcomes cannot select or refit weights, thresholds, timesteps or backend. The full fixed ladder is descriptive; half-step/tight-CG entries verify the transferred choice and cannot silently replace a failed primary held-out row.',
             invocations=invocations))
    cfg={**mixed,'frozen_protocol':str(target)};assert validate(cfg,selected['model_sha256'])==C.sha(target)
    print('Frozen Re95 signatures',len(invocations),'sha256',C.sha(target))
if __name__=='__main__':main()
