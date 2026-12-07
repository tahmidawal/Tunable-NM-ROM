"""One-allocation startup step ladder; every attempted step is retained."""
import common as C
import argparse,json,sys
from pathlib import Path
import numpy as np
import job_poly
from error import gap

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--plan',default='3:.01:4');ap.add_argument('--end',type=float,default=.3)
    ap.add_argument('--factors',default='.4,.8,1.6,3.2');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=dict(end=a.end,re=100.,scheme='implicit',plan=a.plan,factors=a.factors),status='running',rows=[])
    reference=None
    for factor in map(float,a.factors.split(',')):
        target=out/f'step{factor:g}'
        sys.argv=['job_poly.py','--out',str(target),'--scheme','implicit','--plan',a.plan,'--end',str(a.end),'--dt-factor',str(factor),'--regrid-time','.05']
        job_poly.main();child=json.loads((target/'result.json').read_text());row=child['rows'][0];row['dt_factor']=factor;row['subdirectory']=target.name
        if row['status']=='ok':
            with np.load(target/f"{row['key']}_state.npz") as f:state={k:f[k].copy() for k in f.files}
            if reference is None:reference=state;row['reference_step']=True
            row['final_velocity_gap_to_smallest_step']=gap(state,reference)
        result['rows'].append(row);C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
