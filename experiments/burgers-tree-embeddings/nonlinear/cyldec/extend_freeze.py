"""Prospectively add force-frontier thresholds before any held-out leaf score.

Preserve the original freeze. No online equation, model weight, scoring gate or
reference is changed; only the fixed permitted threshold grid is expanded.
"""
import common as C
import copy,json
from freeze import validate

old_path=C.HERE/'plans/re95-freeze.json';old=json.loads(old_path.read_text())
target=C.HERE/'plans/re95-frontier-freeze.json';assert not target.exists()
for name,digest in old['physics_sha256'].items():assert C.sha(C.HERE/name)==digest,name
for name,digest in old['dependency_sha256'].items():assert C.sha(C.LANE/name)==digest,name
for path in (C.HERE/'evidence').glob('cy*-forces.json'):
    data=json.loads(path.read_text())
    for row in data['rows']:
        assert not row.get('frozen_protocol_sha256'),'A held-out score already exists; cannot refreeze'
own=[r for r in json.loads((C.LANE/'cluster/ledger.json').read_text()) if r['name'].startswith('cy')]
for row in own:
    # No guarded Re95 plan has been submitted. The independent Re95 reference
    # is polynomial generation, with no scoring reference or trained artifact.
    assert not (row['name'].startswith('cyheld') or row['name'].startswith('cyfinal95'))
new=copy.deepcopy(old);invocations=list(new['invocations']);seen={json.dumps(v,sort_keys=True) for v in invocations}
for template in old['invocations']:
    mixed='kinds' in template['settings']
    for tol in ('.025','.02','.015') if mixed else ('.05','.04','.025','.02','.015'):
        value=copy.deepcopy(template)
        if mixed:value['settings']['tolerances']=tol
        else:value['settings']['plan']=f'2:{tol}:5'
        encoded=json.dumps(value,sort_keys=True)
        if encoded not in seen:invocations.append(value);seen.add(encoded)
new.update(invocations=invocations,parent_freeze=dict(file=str(old_path.relative_to(C.HERE)),sha256=C.sha(old_path)),
           amendment='Expand the Re100 accuracy frontier: trained/POD/full-complement thresholds .025/.02/.015 and polynomial .05/.04/.03. Include all failures. No reduced Re95 score or submission exists; its permitted grid is expanded now, before any such score.',
           amendment_evidence=[dict(file=name,sha256=C.sha(C.HERE/name)) for name in
               ('plans/frontier100.json','evidence/cycmp0311-forces.json','evidence/cycmp0110-forces.json')])
C.save(target,new)
template=new['invocations'][-1];cfg=dict(template['settings'],out='unused',model='unused',re=95.,reference_statistics='unused',frozen_protocol=str(target))
assert validate(cfg,template['model_sha256'])==C.sha(target)
print('Expanded prospective freeze',len(invocations),'signatures',C.sha(target))
