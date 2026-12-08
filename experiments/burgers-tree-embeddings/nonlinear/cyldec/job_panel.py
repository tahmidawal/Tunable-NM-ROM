"""Committed same-allocation panels of complete polynomial and mixed solves.

Each plan entry supplies a driver and an argument list. The driver retains its
whole raw result in its own output subdirectory. No costs or errors are paired
across invocations. This outer result is only an index of those observations.
"""
import common as C
import argparse,importlib,json,re,sys,traceback
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--plan',required=True)
    ap.add_argument('--model',help='Optional staged artifact substituted for {model} in arguments')
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);plan_path=Path(a.plan)
    plan=json.loads(plan_path.read_text());assert isinstance(plan,list)
    allowed={'poly':'job_poly','mixed':'job_mixed','released':'job_released'}
    result=dict(meta=C.metadata(),config=dict(plan=plan,plan_sha256=C.sha(plan_path)),status='running',rows=[],panels=[])
    C.save(out/'result.json',result);names=set()
    for entry in plan:
        name=entry['name'];assert re.fullmatch(r'[A-Za-z0-9_-]+',name) and name not in names;names.add(name)
        driver=allowed[entry['driver']];args=entry['args'];assert isinstance(args,list) and all(isinstance(x,str) for x in args) and '--out' not in args
        if '{model}' in args:assert a.model;args=[a.model if x=='{model}' else x for x in args]
        target=out/name;record=dict(name=name,driver=driver,args=args,status='running');result['panels'].append(record);C.save(out/'result.json',result)
        try:
            sys.argv=[driver,'--out',str(target),*args];importlib.import_module(driver).main()
            child=json.loads((target/'result.json').read_text());record.update(status='complete',config=child['config'],result_sha256=C.sha(target/'result.json'))
            for row in child['rows']:
                row.update(panel=name,subdirectory=name,invocation_config=child['config'])
                for key in ('reference','reference_sha256','model_sha256','frozen_protocol_sha256','model_storage'):
                    if key in child:row[key]=child[key]
                result['rows'].append(row)
        except Exception as exc:
            traceback.print_exc();record.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        C.save(out/'result.json',result)
    result['status']='complete';C.save(out/'result.json',result)
if __name__=='__main__':main()
