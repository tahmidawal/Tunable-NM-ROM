"""Select solely on donors, then test reconstruction and short Re80 evolution."""
import common as C
import argparse,json,sys,traceback
from pathlib import Path
import r2_prepare,diagnose_r2_policy,r2_job

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--inputs',required=True);ap.add_argument('--model');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);result=dict(meta=C.metadata(),status='running',rows=[])
    C.save(out/'result.json',result)
    if a.model:
        model=a.model;result['selection']='Previously selected independent artifact; no reselection'
    else:
        sys.argv=['r2_prepare','--out',str(out/'selection'),'--inputs',a.inputs];r2_prepare.main()
        selection=json.loads((out/'selection/result.json').read_text());model=str(out/'selection/selected.pkl')
        result['selection']=selection['selected']
    result['model_sha256']=C.sha(model);C.save(out/'result.json',result)
    try:
        sys.argv=['diagnose','--model',model,'--field',str(Path(a.inputs)/'validation_field.npz'),'--out',str(out/'reconstruction')]
        diagnose_r2_policy.main();result['reconstruction']='complete'
    except Exception as exc:
        traceback.print_exc();result['reconstruction']='failed';result['reconstruction_error']=repr(exc)
    C.save(out/'result.json',result)
    sys.argv=['r2_job','--out',str(out/'pilot'),'--model',model,'--re','80','--end','.6','--tolerances','.03,.01','--kinds','trained,pod,bubble','--clear-cache']
    r2_job.main();result['rows']=json.loads((out/'pilot/result.json').read_text())['rows'];result['status']='complete'
    C.save(out/'result.json',result)
if __name__=='__main__':main()
