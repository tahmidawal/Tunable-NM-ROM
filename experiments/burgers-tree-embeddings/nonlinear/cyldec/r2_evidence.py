"""CPU-only bindings shared by replacement comparison audits."""
import common as C
import copy,json

ONLINE=('common.py','solver.py','pressure.py','viscous.py','implicit.py','direct_implicit.py',
        'direct_pressure.py','adapt.py','data.py','solenoidal.py','hp_flux.py','model.py','r2_basis.py','r2_interfaces.py',
        'r2_space.py','r2_nested_space.py','r2_nested_adapt.py','r2_linear.py',
        'r2_nested_solver.py','step_schedule.py','measure.py','r2_nested_job.py',
        'job_poly.py','job_natural_r2.py','r2_panel.py','r2_freeze.py')

def read_job(name):
    file=f'evidence/{name}-r2.json';data=json.loads((C.HERE/file).read_text())
    assert data['evidence_audit']['accepted']
    for name in ONLINE:
        key='nonlinear/cyldec/'+name
        assert data['meta']['sources'][key]==C.sha(C.HERE/name),('Changed online source',name)
    for path in sorted((C.LANE/'release/adaptive-patch-tree/atree').glob('*.py'))+[C.LANE/'release/adaptive-patch-tree/bench/cylinder_case.py']:
        assert data['meta']['sources'][str(path.relative_to(C.LANE))]==C.sha(path)
    for row in data['rows']:
        if row.get('replacement_state'):assert row['model_sha256']==C.sha(C.HERE/'models/selected_r2.pkl')
        cfg=row['invocation_config']
        if cfg['re']==95.:
            freeze=C.LANE/cfg['frozen_protocol'];assert freeze.resolve().is_relative_to(C.HERE)
            assert C.sha(freeze)==row['frozen_protocol_sha256']
            frozen=json.loads(freeze.read_text())
            for item in frozen['selection_evidence']:assert C.sha(C.HERE/item['file'])==item['sha256']
            selected=json.loads((C.HERE/'evidence/r2-selected100.json').read_text())
            for item in selected['sources']+selected.get('numerical_check_sources',[]):assert C.sha(C.HERE/item['file'])==item['sha256']
    return file,data

def pointer(file,data,row):
    return dict(file=file,sha256=C.sha(C.HERE/file),key=row['key'],panel=row.get('panel'),job=data['derived_from']['job'])

def row_at(entry):
    assert C.sha(C.HERE/entry['file'])==entry['sha256']
    data=json.loads((C.HERE/entry['file']).read_text());assert data['evidence_audit']['accepted']
    rows=[r for r in data['rows'] if r['key']==entry['key'] and r.get('panel')==entry.get('panel')]
    assert len(rows)==1;return rows[0]

def signature(row):
    cfg=copy.deepcopy(row['invocation_config'])
    for k in ('out','model','repeat','clear_cache','plan','kinds','tolerances','reference_statistics','frozen_protocol'):cfg.pop(k,None)
    p,t,l=row['setting'].split(':')
    return dict(config=cfg,setting=[int(p),float(t),int(l)],kind=row.get('kind','natural'),
        model_sha256=row.get('model_sha256'),reference_sha256=row.get('reference_sha256'),
        frozen_protocol_sha256=row.get('frozen_protocol_sha256'))

def expected_check(row,variant):
    value=signature(row);cfg=value['config']
    if variant=='half':
        for key in ('dt_factor','startup_factor','native_step_factor'):
            if key in cfg:cfg[key]/=2
    elif variant=='tight_cg':cfg.update(pressure_backend='cg',poisson_tol=1e-10)
    else:raise ValueError(variant)
    return value
