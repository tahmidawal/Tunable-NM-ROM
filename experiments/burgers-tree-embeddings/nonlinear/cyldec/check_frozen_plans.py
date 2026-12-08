"""CPU-only check that prospective held-out plans match the frozen signatures."""
import common as C
import json
from freeze import validate

frozen_path=C.HERE/'plans/re95-frontier-freeze.json'
if not frozen_path.exists():frozen_path=C.HERE/'plans/re95-freeze.json'
frozen=json.loads(frozen_path.read_text())
model_hash=C.sha(C.HERE/'models/selected.pkl');checked=[]
for name in ('checks95.json','final95.json',*[f'compare95tol{t}.json' for t in ('03','01','003','001')],'frontier95.json'):
    plan_path=C.HERE/'plans'/name
    if not plan_path.exists():continue
    for entry in json.loads(plan_path.read_text()):
        mixed=entry['driver']=='mixed'
        template=next(v for v in frozen['invocations'] if ('kinds' in v['settings'])==mixed)
        cfg=dict(template['settings'],out='unused',model='unused',re=95.,reference_statistics='unused',frozen_protocol=str(frozen_path))
        args=entry['args'];i=0
        while i<len(args):
            key=args[i].removeprefix('--').replace('-','_');assert args[i].startswith('--') and key in cfg,key
            if key=='clear_cache':cfg[key]=True;i+=1;continue
            value=args[i+1];old=cfg[key]
            cfg[key]=float(value) if isinstance(old,float) else int(value) if isinstance(old,int) else value
            i+=2
        expected=model_hash if mixed else None
        assert validate(cfg,expected)==C.sha(frozen_path)
        checked.append(dict(plan=name,panel=entry['name'],driver=entry['driver']))
C.save(C.HERE/'evidence/frozen-plan-validation.json',dict(accepted=True,freeze_sha256=C.sha(frozen_path),model_sha256=model_hash,checked=checked,
       note='Argument/signature and online-source check only; no Re95 state or force was generated or inspected.'))
print('Validated',len(checked),'prospective held-out invocations; no flow score.')
