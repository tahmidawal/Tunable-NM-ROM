"""Actual-policy donor selection and measured Re80 step-cost options only."""
import common as C
import argparse,json,sys,shutil,traceback
from pathlib import Path
import numpy as np
import diagnose_r2_policy,r2_job,job_poly

RULE='Before target scores: replace intermediate proxy by actual valid Re80 snapshot policy. Minimize geometric mean evolved count across .03/.01/.003; require learned majority in wake and majority wake area at every point, reconstruction error <=1.5 times best candidate at each point. Within2% best choose smaller q then k. Numerical fallback only on Re80. Step choices must be stable and end-field relative gap <=.001 versus factor1.6; choose fastest measured post-startup seconds/unit. Rmax2 is an additional independent policy option, with the same gap and wake-majority conditions.'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--inputs',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);inp=Path(a.inputs)
    result=dict(meta=C.metadata(),rule=RULE,config=vars(a),status='running',candidates=[],rows=[]);C.save(out/'result.json',result)
    for q in (6,8):
        for k in (12,16):
            name=f'q{q}_f8_k{k}';model=inp/f'{name}.pkl';dest=out/name
            sys.argv=['diagnose','--out',str(dest),'--model',str(model),'--field',str(inp/'validation_field.npz'),'--kinds','trained']
            try:
                diagnose_r2_policy.main();rows=json.loads((dest/'result.json').read_text())['rows']
                entry=dict(name=name,q=q,k=k,model_sha256=C.sha(model),status='complete',rows=rows)
            except Exception as exc:
                traceback.print_exc();entry=dict(name=name,q=q,k=k,status='failed',error=repr(exc))
            result['candidates'].append(entry);C.save(out/'result.json',result)
    complete=[v for v in result['candidates'] if v['status']=='complete'];assert complete
    for entry in complete:
        reject=[]
        for row in entry['rows']:
            best=min(r['relative_velocity_reconstruction_error'] for v in complete for r in v['rows'] if r['threshold']==row['threshold'])
            if row['relative_velocity_reconstruction_error']>1.5*best:reject.append('validation field accuracy')
            if row['wake_coordinate_fraction']<=.5 or row['wake_area_fraction']<=.5:reject.append('wake majority')
        entry['rejections']=sorted(set(reject));entry['count_score']=float(np.exp(np.mean(np.log([r['evolved_unknowns'] for r in entry['rows']]))))
    eligible=[v for v in complete if not v['rejections']];assert eligible,'No independently valid broad model'
    best=min(v['count_score'] for v in eligible);chosen=min([v for v in eligible if v['count_score']<=1.02*best],key=lambda v:(v['q'],v['k']))
    model=inp/(chosen['name']+'.pkl');shutil.copyfile(model,out/'selected.pkl');result['selected']=chosen['name'];result['model_sha256']=C.sha(model);C.save(out/'result.json',result)
    plans=[('base',r2_job,['--model',str(model),'--kinds','trained','--dt-factor','1.6']),
           ('step32',r2_job,['--model',str(model),'--kinds','trained','--dt-factor','3.2']),
           ('step64',r2_job,['--model',str(model),'--kinds','trained','--dt-factor','6.4']),
           ('level2',r2_job,['--model',str(model),'--kinds','trained','--reduced-max-level','2','--dt-factor','1.6']),
           ('natural',job_poly,['--plan','2:.04:5','--scheme','implicit','--pressure-backend','direct','--dt-factor','1.6','--regrid-time','.05','--startup-until','.5'])]
    for name,module,args in plans:
        common=['--out',str(out/name),'--re','80','--end','1.2','--repeat','1','--clear-cache']
        if module is r2_job:common+=['--tolerances','.01']
        sys.argv=[name,*common,*args];module.main();child=json.loads((out/name/'result.json').read_text())
        for row in child['rows']:row.update(panel=name,subdirectory=name,invocation_config=child['config']);result['rows'].append(row)
        C.save(out/'result.json',result)
    base=next(r for r in result['rows'] if r['panel']=='base');assert base['status']=='ok','Selected donor model fails baseline evolution'
    with np.load(out/'base'/f"{base['key']}_state.npz") as v:bl=v['lev'].copy();bi=v['idx'].copy();bu=v['u'].copy()
    from adapt import Moments
    from atree import dg
    ref=dg.Ref(chosen['q']-1,2*chosen['q']);h=2.**-bl[:,None]*np.array([2.2/16,.41/3])[None];vol=h.prod(1)
    options=[]
    for row in result['rows']:
        if row['panel']=='natural' or row['status']!='ok':continue
        with np.load(out/row['panel']/f"{row['key']}_state.npz") as v:back=Moments(ref,v['lev'],v['idx'],v['u']).batch(bl,bi)
        gap=float(np.sqrt(np.sum(vol[:,None,None,None]*(back-bu)**2)/np.sum(vol[:,None,None,None]*bu**2)))
        trace=np.asarray(row['sample_wall_trace']);begin=.6;elapsed=trace[-1,1]-np.interp(begin,trace[:,0],trace[:,1]);cost=float(elapsed/(1.2-begin))
        row['validation_gap_from_base']=gap;row['validation_post_startup_seconds_per_time']=cost
        good=gap<=.001 and row['wake_reduced_coordinate_fraction']>.5 and row['wake_reduced_area_fraction']>.5
        options.append(dict(panel=row['panel'],eligible=good,gap=gap,cost=cost,dt_factor=row['invocation_config']['dt_factor'],reduced_max_level=row['invocation_config']['reduced_max_level']))
    valid=[r for r in options if r['eligible']]
    selected=min(valid,key=lambda r:r['cost']) if valid else next(r for r in options if r['panel']=='base')
    result.update(status='complete',step_options=options,selected_online=selected,online_wake_majority_established=bool(valid),
                  selection_limitation=None if valid else 'No evolved option passes wake majority; retain baseline as a negative full-comparison candidate, not a qualified learned win.')
    C.save(out/'result.json',result);print('SELECTED',result['selected'],result['selected_online'],flush=True)
if __name__=='__main__':main()
