"""Donor-only nested model/rank choice and fair per-method stable-step tests."""
import common as C
import argparse,json,pickle,sys,shutil,traceback
from pathlib import Path
import numpy as np
import diagnose_r2_nested,r2_nested_job
from r2_interfaces import projected_pod

RULE='Before targets: compare nested widths32/64 and retained constant-rank fallback on actual Re80 policy. Require projected tangent p99<=1e4, parameter change>=.001, median additivity>=1e-4; require majority wake coordinates/area and field error<=1.5 best per threshold; minimize geometric mean counts across .03/.01/.003, within2% prefer smaller width then fewer rank choices. Select each control own fastest stable Re80 step with field gap<=.001; learned wake majority required only for trained candidate.'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--inputs',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);inp=Path(a.inputs)
    result=dict(meta=C.metadata(),config=vars(a),rule=RULE,status='running',candidates=[],rows=[]);C.save(out/'result.json',result)
    donors=[]
    for re in (90,110):
        path=inp/f'Re{re}.npz'
        with np.load(path) as v:
            assert np.all(v['reynolds']==re);donors.append((v['coefficients'].copy(),v['level'].copy(),C.sha(path)))
    for name in ('width32','width64','constant'):
        path=inp/f'{name}.pkl'
        with path.open('rb') as f:artifact=pickle.load(f)
        assert set(artifact['training_reynolds'])=={90.,110.} and artifact['q']==6
        reject=[]
        if name=='constant':artifact.update(hierarchical=True,rank_options=[16])
        else:
            metrics=json.loads((inp/f'{name}.json').read_text());assert metrics['model_sha256']==C.sha(path)
            assert metrics['training_reynolds']==[90.,110.] and metrics['validation_reynolds']==[80.]
            if metrics['parameter_relative_change']<.001:reject.append('parameter change')
            for row in metrics['validation_tangent']:
                if row['level'] not in (1,2,3):continue
                if row['p99_condition']>1e4:reject.append('tangent condition')
                if row['median_additivity']<1e-4:reject.append('nonlinearity')
        cov={l:np.zeros((artifact['E'].shape[1],)*2) for l in range(4)}
        for fields,level,_ in donors:
            x=fields[:,:,:6,:6].reshape(len(fields),-1)@artifact['E'];norm=np.linalg.norm(x,axis=1)
            for l in range(4):
                ids=(level==l)&(norm>1e-9);xx=x[ids]/norm[ids,None];cov[l]+=xx.T@xx
        artifact['pod_pattern']=projected_pod(cov,artifact['interfaces'],16);artifact['interface_control_optimal']=True
        artifact['control_rebuild_sources']=[v[2] for v in donors];artifact['control_rebuild_note']='Optimal covariance eigenvectors inside the exact saved admissible basis, not the ambient projected matrix.'
        dest=out/name;dest.mkdir(exist_ok=True)
        with (dest/'model.pkl').open('wb') as f:pickle.dump(artifact,f)
        entry=dict(name=name,width=artifact['width'],rank_options=artifact['rank_options'],status='running',rejections=sorted(set(reject)),
                   input_model_sha256=C.sha(path),model_sha256=C.sha(dest/'model.pkl'))
        result['candidates'].append(entry);C.save(out/'result.json',result)
        if reject:entry['status']='rejected';C.save(out/'result.json',result);continue
        try:
            sys.argv=[name,'--model',str(dest/'model.pkl'),'--field',str(inp/'validation_field.npz'),'--out',str(dest/'policy'),'--kinds','trained']
            diagnose_r2_nested.main();entry.update(status='complete',rows=json.loads((dest/'policy/result.json').read_text())['rows'])
        except Exception as exc:
            traceback.print_exc();entry.update(status='failed',error=repr(exc))
        C.save(out/'result.json',result)
    complete=[v for v in result['candidates'] if v['status']=='complete'];assert complete
    for entry in complete:
        for row in entry['rows']:
            best=min(r['relative_velocity_reconstruction_error'] for v in complete for r in v['rows'] if r['threshold']==row['threshold'])
            if row['relative_velocity_reconstruction_error']>1.5*best:entry['rejections'].append('validation reconstruction accuracy')
            if min(row['wake_coordinate_fraction'],row['wake_area_fraction'])<=.5:entry['rejections'].append('wake majority')
        entry['count_score']=float(np.exp(np.mean(np.log([r['evolved_unknowns'] for r in entry['rows']]))))
    eligible=[v for v in complete if not v['rejections']];assert eligible
    best=min(v['count_score'] for v in eligible);chosen=min([v for v in eligible if v['count_score']<=1.02*best],key=lambda v:(v['width'],len(v['rank_options'])))
    model=out/chosen['name']/'model.pkl';shutil.copyfile(model,out/'selected.pkl');result['selected']=chosen['name'];result['model_sha256']=C.sha(model);C.save(out/'result.json',result)
    for kind in ('trained','pod','bubble','poly'):
        factors=(1.6,3.2,6.4) if kind=='trained' else (1.6,3.2) if kind in ('pod','bubble') else (1.6,)
        for factor in factors:
            name=f'{kind}_{factor:g}';sys.argv=[name,'--out',str(out/name),'--model',str(model),'--re','80','--end','1.2','--kinds',kind,
                '--dt-factor',str(factor),'--tolerances','.01','--repeat','1','--clear-cache']
            r2_nested_job.main();child=json.loads((out/name/'result.json').read_text())
            for row in child['rows']:row.update(panel=name,subdirectory=name,invocation_config=child['config']);result['rows'].append(row)
            C.save(out/'result.json',result)
    from adapt import Moments
    from atree import dg
    ref=dg.Ref(5,12);options=[];selected={}
    for kind in ('trained','pod','bubble','poly'):
        rows=[r for r in result['rows'] if r['kind']==kind];base=next(r for r in rows if r['invocation_config']['dt_factor']==1.6)
        if base['status']!='ok':continue
        with np.load(out/base['panel']/f"{base['key']}_state.npz") as v:bl=v['lev'].copy();bi=v['idx'].copy();bu=v['u'].copy()
        h=2.**-bl[:,None]*np.array([2.2/16,.41/3])[None];vol=h.prod(1)
        candidates=[]
        for row in rows:
            if row['status']!='ok':continue
            with np.load(out/row['panel']/f"{row['key']}_state.npz") as v:back=Moments(ref,v['lev'],v['idx'],v['u']).batch(bl,bi)
            gap=float(np.sqrt(np.sum(vol[:,None,None,None]*(back-bu)**2)/np.sum(vol[:,None,None,None]*bu**2)))
            trace=np.asarray(row['sample_wall_trace']);cost=float((trace[-1,1]-np.interp(.6,trace[:,0],trace[:,1]))/.6)
            good=gap<=.001 and (kind!='trained' or min(row['wake_reduced_coordinate_fraction'],row['wake_reduced_area_fraction'])>.5)
            option=dict(kind=kind,panel=row['panel'],eligible=good,gap=gap,cost=cost,dt_factor=row['invocation_config']['dt_factor'],reduced_max_level=3)
            options.append(option)
            if good:candidates.append(option)
        if candidates:selected[kind]=min(candidates,key=lambda r:r['cost'])
    result.update(status='complete',step_options=options,selected_online=selected,selected_training_model=chosen['name'],
                  trained_numerically_eligible='trained' in selected)
    C.save(out/'result.json',result);print('SELECTED',result['selected_training_model'],selected,flush=True)
if __name__=='__main__':main()
