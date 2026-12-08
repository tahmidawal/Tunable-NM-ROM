"""Same-allocation round-two methods and the natural polynomial implementation."""
import common as C
import argparse,importlib,json,re,sys,traceback
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--plan',required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);path=Path(a.plan);plan=json.loads(path.read_text());names=set()
    result=dict(meta=C.metadata(),round=2,config=dict(plan=plan,plan_sha256=C.sha(path)),status='running',rows=[],panels=[])
    C.save(out/'result.json',result)
    for entry in plan:
        name=entry['name'];assert re.fullmatch(r'[A-Za-z0-9_-]+',name) and name not in names;names.add(name)
        module={'r2':'r2_job','nested':'r2_nested_job','poly':'job_poly','natural_r2':'job_natural_r2','released':'job_released'}[entry['driver']]
        args=[a.model if x=='{model}' else x for x in entry['args']];assert '--out' not in args
        record=dict(name=name,driver=module,args=args,status='running');result['panels'].append(record);C.save(out/'result.json',result)
        try:
            target=out/name;sys.argv=[module,'--out',str(target),*args];importlib.import_module(module).main()
            child=json.loads((target/'result.json').read_text());record.update(status='complete',config=child['config'],result_sha256=C.sha(target/'result.json'))
            for row in child['rows']:
                row.update(panel=name,subdirectory=name,invocation_config=child['config'])
                for key in ('reference','reference_sha256','model_sha256','model_storage','frozen_protocol_sha256'):
                    if key in child:row[key]=child[key]
                result['rows'].append(row)
        except Exception as exc:
            traceback.print_exc();record.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
