"""Choose force-qualified Re100 candidates and generate explicit follow-up plans.

No Re95 outcome is read. The prospective policy is the coarsest force-admitted
threshold; independent checks qualify that choice before it is called final.
Finer pending thresholds cannot change the coarsest already observed success.
"""
import common as C
import argparse,json
from pathlib import Path

JOBS=('cycmp0311','cycmp0110','cycmp00312','cycmp00113','cycmpfront17','cycmpn00319')
METHODS=('trained','pod','bubble','native')
PRIMARY=('trained','pod','native')

def kind(row):
    return 'native' if row.get('panel')=='native_polynomial' else row['kind']

def arguments(method,tol,re=100.,variant='primary',repeat=1):
    half=variant=='half_step';cg=variant=='tight_cg'
    args=['--end','8','--re',str(float(re)),'--dt-factor','.8' if half else '1.6',
          '--startup-factor','.4' if half else '.8','--startup-until','.5',
          '--pressure-backend','cg' if cg else 'direct','--poisson-tol','1e-8' if cg else '1e-7',
          '--regrid-time','.05','--repeat',str(repeat),'--clear-cache']
    if method=='native':args+=['--scheme','implicit','--plan',f'2:{tol:g}:5','--sample','.002']
    else:args+=['--model','{model}','--kinds',method,'--tolerances',f'{tol:g}',
                '--lmax','5','--reduced-max-level','2']
    if re==95.:
        args+=['--reference-statistics','nonlinear/cyldec/evidence/reference95.json',
               '--frozen-protocol','nonlinear/cyldec/plans/'+('re95-frontier-freeze.json' if (C.HERE/'plans/re95-frontier-freeze.json').exists() else 're95-freeze.json')]
        # The freeze pins exact parser strings, including leading decimal dots.
        if method=='native':args[args.index('--plan')+1]=f'2:{str(tol).lstrip("0")}:5'
        else:args[args.index('--tolerances')+1]=str(tol).lstrip('0')
    return args

def panel(method,tol,re,variant,repeat):
    return dict(name=f'{method}_{variant}',driver='poly' if method=='native' else 'mixed',
                args=arguments(method,tol,re,variant,repeat))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--require-full',action='store_true')
    ap.add_argument('--numerical-checks',action='append',default=[],help='Explicit Re100 sensitivity JSON; reject a configuration with any failed check, including duplicate observations')
    a=ap.parse_args()
    from verdict import signature,row_at
    rejected=[];check_sources=[]
    for name in a.numerical_checks:
        path=Path(name);data=json.loads(path.read_text());check_sources.append(dict(file=str(path),sha256=C.sha(path)))
        for check in data['checks']:
            base=row_at(check['base']);row_at(check['check'])
            assert base['invocation_config']['re']==100.,'Held-out evidence cannot select configurations'
            if not check['qualified']:
                rejected.append(dict(signature=signature(base),certificate=str(path),certificate_sha256=C.sha(path),kind=check['kind']))
    observations=[];sources=[];pending=[]
    for job in JOBS:
        path=C.HERE/'evidence'/f'{job}-forces.json'
        if not path.exists():pending.append(job);continue
        data=json.loads(path.read_text());assert data['evidence_audit']['accepted']
        assert all(row['invocation_config']['re']==100. for row in data['rows'])
        sources.append(dict(file=str(path.relative_to(C.HERE)),sha256=C.sha(path)))
        for row in data['rows']:
            failures=[{k:v for k,v in r.items() if k!='signature'} for r in rejected if r['signature']==signature(row)]
            observations.append(dict(method=kind(row),threshold=float(row['setting'].split(':')[1]),numerical_rejections=failures,
                force_admitted=bool(row.get('force_admitted') and row.get('single_cycle_force_admitted')),key=row['key'],panel=row['panel'],
                file=str(path.relative_to(C.HERE)),errors=row.get('errors'),status=row['status']))
    assert all(any(r['threshold']==t for r in observations) for t in (.03,.01)), 'Retain both coarse panels first'
    if a.require_full:assert not pending,pending
    selected={}
    for method in METHODS:
        eligible=[r for r in observations if r['method']==method and r['force_admitted'] and not r['numerical_rejections']]
        assert eligible,('No force-qualified candidate',method)
        selected[method]=max(eligible,key=lambda r:r['threshold'])
    selection=dict(rule='Coarsest force-admitted Re100 threshold, subject to independent numerical checks. No runtime ranking across jobs; no Re95 evidence. Include every retained force-frontier refinement.',
                   sources=sources,numerical_check_sources=check_sources,pending_sweeps=pending,selected=selected,observations=observations)
    C.save(C.HERE/'evidence/re100-candidates.json',selection)
    for re in (100.,95.):
        checks=[panel(m,v['threshold'],re,variant,1) for variant in ('half_step','tight_cg') for m,v in selected.items() if m in PRIMARY]
        warm=[panel(m,v['threshold'],re,'primary',4) for m,v in selected.items() if m in PRIMARY]
        C.save(C.HERE/'plans'/f'checks{int(re)}.json',checks)
        C.save(C.HERE/'plans'/f'final{int(re)}.json',warm)
    # Same-allocation released row is optional: keep its actual cost/accuracy
    # separate if resource limits prevent inclusion in the final Re100 panel.
    released=dict(name='released_primary',driver='released',args=['--end','8','--re','100','--repeat','4','--clear-cache','--plan','3:.01:5:.1'])
    C.save(C.HERE/'plans/final100-with-release.json',[*json.loads((C.HERE/'plans/final100.json').read_text()),released])
    # The extra untrained enriched-format control keeps its complete cold
    # threshold ladder; final warm repetitions prioritize the three requested
    # methods. These held-out sweeps are descriptive and cannot select settings.
    for tag,tol in (('03',.03),('01',.01),('003',.003),('001',.001)):
        items=[dict(name=f'{m}_threshold_{tag}',driver='mixed',args=arguments(m,tol,95.,repeat=1)) for m in ('trained','pod','bubble')]
        items.append(panel('native',tol,95.,'primary',1))
        C.save(C.HERE/'plans'/f'compare95tol{tag}.json',items)
    frontier=[panel(m,tol,95.,'primary',1) for m in ('trained','pod','bubble') for tol in (.025,.02,.015)]
    for entry in frontier:
        tol=entry['args'][entry['args'].index('--tolerances')+1]
        entry['name']+=f'_tol{tol}'
    for tol in (.05,.04,.03):
        entry=panel('native',tol,95.,'primary',1);entry['name']+=f'_tol{tol:g}';frontier.append(entry)
    # Directory names use decimal points; job_panel deliberately restricts them.
    for entry in frontier:entry['name']=entry['name'].replace('.','p')
    C.save(C.HERE/'plans/frontier95.json',frontier)
    print('Re100 candidates:',{m:r['threshold'] for m,r in selected.items()},'pending sweeps',pending)
if __name__=='__main__':main()
