"""Expose measured and unexecuted physical settings in the frozen Re95 set."""
import common as C
import json
from r2_freeze import signature

def physical(value):
    value=json.loads(json.dumps(value))
    # A complete cold-plus-warm invocation covers its identical single-run
    # physical setting too; compilation policy does not change the equations.
    value['settings'].pop('repeat',None);value['settings'].pop('clear_cache',None)
    return json.dumps(value,sort_keys=True)

def main():
    path=C.HERE/'plans/r2-re95-freeze.json';frozen=json.loads(path.read_text())
    expected={physical(v):v for v in frozen['invocations']};observed={};sources={}
    index=json.loads((C.HERE/'evidence/r2-target-index.json').read_text())
    for entry in index['jobs']:
        file=C.HERE/f"evidence/{entry['name']}-r2.json"
        if not file.exists():continue
        data=json.loads(file.read_text());assert data['evidence_audit']['accepted'];sources[str(file.relative_to(C.HERE))]=C.sha(file)
        for row in data['rows']:
            cfg=row['invocation_config']
            if cfg['re']!=95. or row.get('kind')=='released':continue
            assert row['frozen_protocol_sha256']==C.sha(path)
            key=physical(signature(cfg,row.get('model_sha256')));assert key in expected
            observed.setdefault(key,[]).append(dict(job=entry['name'],key=row['key'],panel=row.get('panel'),repeat=row['repeat'],
                status=row['status'],force_admitted=bool(row.get('joint_force_admitted'))))
    rows=[]
    for key,invocation in expected.items():
        cfg=invocation['settings'];runs=observed.get(key,[]);kind=cfg.get('kinds','natural')
        phase='tight_cg' if cfg['pressure_backend']=='cg' else 'half' if cfg['startup_factor']<.8 else 'primary_or_ladder'
        rows.append(dict(kind=kind,setting=cfg.get('tolerances',cfg.get('plan')),dt_factor=cfg['dt_factor'],
            native_step_factor=cfg.get('native_step_factor'),phase=phase,attempted=bool(runs),complete_count=sum(v['status']=='ok' for v in runs),
            failed_count=sum(v['status']!='ok' for v in runs),runs=runs,physical_signature=json.loads(key)))
    C.save(C.HERE/'evidence/r2-execution-inventory.json',dict(freeze_sha256=C.sha(path),sources=sources,rows=rows,
        physical_settings=len(rows),attempted_physical_settings=sum(v['attempted'] for v in rows),unexecuted_physical_settings=sum(not v['attempted'] for v in rows),
        note='All prospective settings remain visible. A four-run panel covers its identical single-run setting; failed attempts never become complete trajectories. Unexecuted settings have no measured force or cost.'))
    print('Frozen physical settings',len(rows),'attempted',sum(v['attempted'] for v in rows),'unexecuted',sum(not v['attempted'] for v in rows))
if __name__=='__main__':main()
