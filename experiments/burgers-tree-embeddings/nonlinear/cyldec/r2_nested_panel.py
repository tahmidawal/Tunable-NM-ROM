"""Fit both predeclared sizes of the shared nested-coordinate network."""
import common as C
import argparse,json,sys,traceback
from pathlib import Path
import r2_nested_train

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--datasets',nargs='+',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);result=dict(meta=C.metadata(),config=vars(a),status='running',rows=[],models=[])
    C.save(out/'result.json',result)
    for width in (32,64):
        name=f'width{width}';entry=dict(name=name,status='running');result['models'].append(entry);C.save(out/'result.json',result)
        try:
            sys.argv=[name,'--out',str(out/name),'--datasets',*a.datasets,'--width',str(width),'--steps','30000'];r2_nested_train.main()
            child=json.loads((out/name/'result.json').read_text());entry.update(status='complete',model_sha256=child['model_sha256'],
                result_sha256=C.sha(out/name/'result.json'),width=width,parameter_relative_change=child['parameter_relative_change'],validation_mse=child['validation_mse'])
        except Exception as exc:
            traceback.print_exc();entry.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        C.save(out/'result.json',result)
    result['status']='complete' if all(v['status']=='complete' for v in result['models']) else 'failed';C.save(out/'result.json',result)
    if result['status']!='complete':raise SystemExit(1)
if __name__=='__main__':main()
