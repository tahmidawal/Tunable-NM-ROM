"""Fit the complete predeclared round-two architecture panel on donors only."""
import common as C
import argparse,json,sys,traceback
from pathlib import Path
import r2_train

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--datasets',nargs='+',required=True)
    ap.add_argument('--steps',type=int,default=30000);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=vars(a),status='running',round=2,rows=[],models=[])
    C.save(out/'result.json',result)
    for q in (6,8):
        for k in (10,12,16):
            name=f'q{q}_f8_k{k}';target=out/name;entry=dict(name=name,status='running')
            result['models'].append(entry);C.save(out/'result.json',result)
            try:
                sys.argv=['r2_train','--out',str(target),'--datasets',*a.datasets,'--q',str(q),'--k',str(k),'--steps',str(a.steps),'--levels','0,1,2,3','--width','64']
                r2_train.main();r=json.loads((target/'result.json').read_text())
                entry.update(status='complete',result_sha256=C.sha(target/'result.json'),model_sha256=r['model_sha256'],
                             q=q,k=k,validation_by_level=r['validation_by_level'],validation_tangent=r['validation_tangent'],
                             parameter_relative_change=r['parameter_relative_change'],parameter_count=r['parameter_count'])
            except Exception as exc:
                traceback.print_exc();entry.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
            C.save(out/'result.json',result)
    result['status']='complete' if all(v['status']=='complete' for v in result['models']) else 'failed'
    C.save(out/'result.json',result)
    if result['status']!='complete':raise SystemExit(1)
if __name__=='__main__':main()
