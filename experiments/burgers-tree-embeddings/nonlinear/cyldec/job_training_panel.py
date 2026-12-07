"""Fit a prospective architecture list on identical independent donor datasets."""
import common as C
import argparse,json,sys,traceback
from pathlib import Path
import job_train

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--datasets',nargs='+',required=True)
    ap.add_argument('--architectures',default='6:3:4;8:3:8');ap.add_argument('--steps',type=int,default=12000)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    result=dict(meta=C.metadata(),config=vars(a),status='running',rows=[],models=[]);C.save(out/'result.json',result)
    for spec in a.architectures.split(';'):
        q,base,k=map(int,spec.split(':'));name=f'q{q}_b{base}_k{k}';target=out/name
        entry=dict(name=name,status='running');result['models'].append(entry);C.save(out/'result.json',result)
        try:
            sys.argv=['job_train','--out',str(target),'--datasets',*a.datasets,'--q',str(q),'--base',str(base),'--k',str(k),'--steps',str(a.steps),'--levels','0,1,2']
            job_train.main();r=json.loads((target/'result.json').read_text())
            entry.update(status='complete',result_sha256=C.sha(target/'result.json'),model_sha256=r['model_sha256'],
                         validation_by_level=r['validation_by_level'],validation_tangent=r['validation_tangent'])
        except Exception as exc:
            traceback.print_exc();entry.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
