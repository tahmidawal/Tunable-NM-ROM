"""Frontier plus donor-backed conservative POD fallback after actual instability."""
import common as C
import argparse,copy,json,sys
from pathlib import Path
import numpy as np
import r2_panel
from measure import assess,interval_maximum
from bench import cylinder_case as CY

def admitted(directory,row):
    if row['status']!='ok':return False
    with np.load(directory/row['subdirectory']/f"{row['key']}_history.npz") as data:
        h=np.column_stack([data[k] for k in ('t','cd','cl','dp','leaves')])
    result=assess(h,CY.REFERENCE,max_error=.01)
    if not result['force_admitted']:return False
    cycle=result['statistics']['complete_cycles'][-1];begin,end=cycle['begin'],cycle['end']
    literal=dict(CD_max=interval_maximum(h[:,0],h[:,1],begin,end),CL_max=interval_maximum(h[:,0],h[:,2],begin,end),
        St=CY.DIAMETER/((end-begin)*CY.UMEAN),dp=float(np.interp((begin+end)/2,h[:,0],h[:,3])))
    return all(abs(literal[k]/value-1)<=.01 for k,value in CY.REFERENCE.items())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--plan',required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);plan=json.loads(Path(a.plan).read_text())
    result=dict(meta=C.metadata(),round=2,config=dict(plan=plan,plan_sha256=C.sha(a.plan),fallback_factor=1.6,
        known_complete_primary_pod_instabilities=[.01],excluded_finer_failure=.003),status='running',rows=[],panels=[],fallback_decision=None)
    def save():C.save(out/'result.json',result)
    def run(tag,entries,path):
        # Pre-register child locations so terminal interruption recovery can
        # retain complete children even if their outer controller is incomplete.
        records=[]
        for entry in entries:
            record=dict(name=tag+'/'+entry['name'],driver=entry['driver'],status='running');records.append(record);result['panels'].append(record)
        save();sys.argv=['r2_panel','--out',str(out/tag),'--plan',str(path),'--model',a.model];r2_panel.main()
        child=json.loads((out/tag/'result.json').read_text())
        for record,panel in zip(records,child['panels']):record.update(panel,name=tag+'/'+panel['name'])
        for row in child['rows']:
            row['panel']=tag+'/'+row['panel'];row['subdirectory']=tag+'/'+row['subdirectory'];result['rows'].append(row)
        save()
    save();run('frontier',plan,a.plan)
    pod=[r for r in result['rows'] if r.get('kind')=='pod']
    good=[r for r in pod if admitted(out,r)]
    best=min(good,key=lambda r:r['mean_unknowns']) if good else None
    failed={.01}|{float(r['setting'].split(':')[1]) for r in pod if r['status']=='failed'}
    # Failed finer settings cannot replace a lower-count, force-qualified
    # frontier candidate. If none qualifies, repair every unstable frontier
    # point and the known .01 failure; stable force failures remain failures.
    chosen=sorted((t for t in failed if best is None or t>=float(best['setting'].split(':')[1])),reverse=True)
    result['fallback_decision']=dict(failed_thresholds=sorted(failed,reverse=True),force_candidate=best['key'] if best else None,
        thresholds_to_rerun=chosen,rule='Only actual unstable settings at or coarser than the best complete force-qualified frontier setting; include known primary .01 if none qualifies. Use donor-validated reduced factor1.6, unchanged native cap/startup/model. No Re95 observation.')
    save()
    if chosen:
        entry=copy.deepcopy(next(e for e in plan if e['name']=='pod'));entry['name']='pod_conservative'
        args=entry['args'];args[args.index('--tolerances')+1]=','.join(f'{t:g}' for t in chosen);args[args.index('--dt-factor')+1]='1.6'
        path=out/'conservative-pod-plan.json';C.save(path,[entry]);run('conservative',[entry],path)
    result['status']='complete';save()
if __name__=='__main__':main()
