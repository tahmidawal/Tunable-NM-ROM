"""Prospectively bind the complete Re95 transfer before its first flow score.

Reads Re100 selection/configuration evidence only; it never opens a Re95 flow
array. The separately qualified, immutable numerical reference is hash-pinned.
"""
import common as C
import copy,datetime,json
from r2_evidence import ONLINE
from r2_select_targets import argv,normalized_config
from r2_freeze import signature,validate

FREEZE='plans/r2-re95-freeze.json'

def main():
    target=C.HERE/FREEZE;assert not target.exists(),'Never replace a held-out freeze'
    selection_file='evidence/r2-selected100.json'
    selection=json.loads((C.HERE/selection_file).read_text());assert selection['reynolds']==100.
    protocol=json.loads((C.HERE/'plans/r2-target-protocol.json').read_text())
    selected=selection['selected'];assert set(selected)=={'trained','pod','bubble','poly','natural'}
    model_sha=C.sha(C.HERE/'models/selected_r2.pkl');reference=json.loads((C.HERE/'evidence/reference95.json').read_text())
    assert reference['qualified_reference'] and reference['reynolds']==95.
    # Include every threshold already run on Re100, including failures, plus
    # the original ladder. No post-freeze threshold addition is permitted.
    thresholds={kind:set(protocol['thresholds']) for kind in selected};observed={kind:{} for kind in selected};templates={}
    for item in selection['sources']:
        path=C.HERE/item['file'];assert C.sha(path)==item['sha256']
        data=json.loads(path.read_text());assert data['evidence_audit']['accepted']
        for row in data['rows']:
            assert row['invocation_config']['re']==100.
            kind=row.get('kind','natural');thresholds[kind].add(float(row['setting'].split(':')[1]))
            cfg=normalized_config(row);cfg.update(repeat=1,clear_cache=True)
            templates.setdefault(kind,cfg)
            observed[kind][json.dumps(signature(cfg,None if kind=='natural' else model_sha),sort_keys=True)]=cfg
    for value in (.04,):thresholds['natural'].add(value)
    invocations=[];encoded=set();plans={'ladder_coarse':[],'ladder_fine':[],'repeat':[],'checks':[]}
    def add(kind,cfg,phase,name):
        cfg=copy.deepcopy(cfg);cfg.update(re=95.,reference_statistics='nonlinear/cyldec/evidence/reference95.json',frozen_protocol='nonlinear/cyldec/'+FREEZE)
        sig=signature(cfg,None if kind=='natural' else model_sha);key=json.dumps(sig,sort_keys=True)
        if key not in encoded:invocations.append(sig);encoded.add(key)
        plans[phase].append(dict(name=name,driver='natural_r2' if kind=='natural' else 'nested',args=argv(cfg)))
    for kind,choice in selected.items():
        cfg=choice['config'];assert cfg['re']==100. and cfg['end']==protocol['full_startup_end']
        # Preserve each actual Re100 time-step variant, including unstable
        # POD3.2 and any conservative1.6 repairs, rather than silently changing
        # all ladder points to the selected point's time step on transfer.
        for tol in sorted(thresholds[kind],reverse=True):
            current=copy.deepcopy(templates[kind]);current.update(repeat=1,clear_cache=True)
            if kind=='natural':current['plan']=f'2:{tol:g}:5'
            else:current.update(kinds=kind,tolerances=f'{tol:g}')
            observed[kind].setdefault(json.dumps(signature(current,None if kind=='natural' else model_sha),sort_keys=True),current)
        for i,current in enumerate(observed[kind].values()):
            tol=float((current['plan'].split(':')[1]) if kind=='natural' else current['tolerances'])
            name=f"{kind}_tol{tol:g}_dt{current['dt_factor']:g}_{i}".replace('.','p')
            add(kind,current,'ladder_fine' if tol<=.003 else 'ladder_coarse',name)
        current=copy.deepcopy(cfg);current.update(repeat=4,clear_cache=True)
        add(kind,current,'repeat',kind)
        # Register and retain the selected transfer's checks even if the
        # target fails. They never silently replace its primary settings.
        for variant in ('half','tight_cg'):
            current=copy.deepcopy(cfg);current.update(repeat=1,clear_cache=True)
            if variant=='half':
                for key in ('dt_factor','startup_factor','native_step_factor'):
                    if key in current:current[key]/=2
            else:current.update(pressure_backend='cg',poisson_tol=1e-10)
            add(kind,current,'checks',kind+'_'+variant)
    sources=[selection_file,'models/r2_provenance.json','plans/r2-target-protocol.json','R2_PROTOCOL.md']
    frozen=dict(round=2,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),held_out_reynolds=95.,
        frozen_before_any_re95_score=True,selection_evidence=[dict(file=f,sha256=C.sha(C.HERE/f)) for f in sources],
        physics_sha256={name:C.sha(C.HERE/name) for name in (*ONLINE,'evidence/reference95.json')},
        dependency_sha256={str(p.relative_to(C.LANE)):C.sha(p) for p in sorted((C.LANE/'release/adaptive-patch-tree/atree').glob('*.py'))+[C.LANE/'release/adaptive-patch-tree/bench/cylinder_case.py']},
        model_sha256=model_sha,thresholds={k:sorted(v,reverse=True) for k,v in thresholds.items()},invocations=invocations,
        policy='Transfer the complete Re100 ladder and selected settings unchanged. Re95 cannot select weights, thresholds, time steps, horizon, pressure backend or a replacement primary row. Retain failures. No frozen primary can be replaced by a sensitivity run.')
    C.save(target,frozen)
    checked=[]
    for phase,plan in plans.items():
        name=f'plans/r2-95-{phase}.json';C.save(C.HERE/name,plan)
        for entry in plan:
            natural=entry['driver']=='natural_r2';template=selected['natural' if natural else entry['name'].split('_')[0]]['config']
            cfg=copy.deepcopy(template);cfg['out']='unused';args=entry['args'];i=0
            while i<len(args):
                key=args[i].removeprefix('--').replace('-','_');assert args[i].startswith('--') and key in cfg,key
                if key=='clear_cache':cfg[key]=True;i+=1;continue
                old=cfg[key];value=args[i+1]
                cfg[key]=float(value) if isinstance(old,float) else int(value) if isinstance(old,int) and not isinstance(old,bool) else value
                i+=2
            assert validate(cfg,None if natural else model_sha)==C.sha(target)
            checked.append(dict(plan=name,panel=entry['name']))
    # The full prospective set remains frozen even when the fixed compute
    # budget requires a staged execution. Missing runs stay explicitly absent.
    primary_order={'trained':0,'natural':1,'pod':2}
    primary=sorted([e for e in plans['checks'] if e['name'].split('_')[0] in primary_order],key=lambda e:primary_order[e['name'].split('_')[0]])
    C.save(C.HERE/'plans/r2-95-checks-primary.json',primary)
    C.save(C.HERE/'plans/r2-95-checks-trained-natural.json',[e for e in primary if e['name'].split('_')[0] in ('trained','natural')])
    for kind in primary_order:
        C.save(C.HERE/f'plans/r2-95-checks-{kind}.json',[e for e in primary if e['name'].split('_')[0]==kind])
    C.save(C.HERE/'plans/r2-95-checks-controls.json',[e for e in plans['checks'] if e['name'].split('_')[0] in ('bubble','poly')])
    for tag,methods in [('core',('trained','pod','bubble','natural')),('poly',('poly',))]:
        for resolution in ('coarse','fine'):
            C.save(C.HERE/f'plans/r2-95-ladder-{tag}-{resolution}.json',[e for e in plans['ladder_'+resolution] if e['name'].split('_')[0] in methods])
    C.save(C.HERE/'evidence/r2-re95-freeze-validation.json',dict(accepted=True,freeze_sha256=C.sha(target),checked=checked,
        scope='CPU argument/source/reference check only. No Re95 flow array opened, generated or scored.'))
    print('Frozen',len(invocations),'exact signatures;',len(checked),'planned held-out invocations;',C.sha(target))
if __name__=='__main__':main()
