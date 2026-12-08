"""Plan per-method checks from complete child grids while other methods run.

These previews never become accepted report rows. Final sensitivity binding
requires checksum-retained terminal parents and an exact matching selection.
"""
import common as C
import argparse,copy,json,re,shlex,subprocess
import numpy as np
from r2_evidence import ONLINE
from r2_select_targets import normalized_config,argv
from r2_metrics import event_metrics
from measure import assess,interval_maximum
from bench import cylinder_case as CY

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['trained','bubble','poly'],required=True);a=ap.parse_args();kind=a.kind
    ledger={r['name']:r for r in json.loads((C.LANE/'cluster/ledger.json').read_text()) if r['name'].startswith('cy')}
    sources=[];rows=[];model_sha=C.sha(C.HERE/'models/selected_r2.pkl')
    for name,child in [('cyr2main28',kind),('cyr2fine29',kind),('cyr2front31','frontier/'+kind)]:
        job=ledger[name];retained=C.HERE/'out/cluster'/name/'output'/child
        local=C.HERE/'out/planning'/kind/name;local.mkdir(parents=True,exist_ok=True)
        remote=job['remote']+'/output/'+child
        def obtain(filename):
            assert re.fullmatch(r'[A-Za-z0-9_.-]+',filename) and not filename.lower().startswith('test')
            if (retained/filename).exists():return retained/filename
            target=local/filename;source=remote+'/'+filename
            subprocess.run(['scp','-q','tufts-login:'+source,str(target)],check=True)
            checksum=subprocess.check_output(['ssh','tufts-login','sha256sum '+shlex.quote(source)],text=True).split()[0]
            assert checksum==C.sha(target),('Preview transfer mismatch',filename)
            return target
        file=obtain('result.json');data=json.loads(file.read_text())
        assert data['status'] in ('complete','complete_with_failures'),('Wait for this complete method grid',name,child,data['status'])
        assert data['config']['re']==100. and data['model_sha256']==model_sha and str(data['meta']['job'])==str(job['id'])
        assert data['meta']['backend']=='gpu' and data['meta']['x64'] and data['meta']['matmul_precision']=='highest'
        for module in ONLINE:assert data['meta']['sources']['nonlinear/cyldec/'+module]==C.sha(C.HERE/module),module
        sources.append(dict(job=name,child=child,file=str(file.relative_to(C.HERE)),sha256=C.sha(file),source_commit=data['meta']['commit']))
        for raw in data['rows']:
            row=dict(key=raw['key'],kind=kind,setting=raw['setting'],status=raw['status'],source=len(sources)-1,
                invocation_config=data['config'],mean_unknowns=raw.get('mean_unknowns'),error=raw.get('error'))
            if raw['status']=='ok':
                history=obtain(raw['key']+'_history.npz')
                with np.load(history) as values:h=np.column_stack([values[k] for k in ('t','cd','cl','dp','leaves')])
                assert abs(h[-1,0]-data['config']['end'])<1e-10
                result=assess(h,CY.REFERENCE,max_error=.01);row.update(result)
                cycles=result['statistics']['complete_cycles'];literal=None
                if cycles:
                    cycle=cycles[-1];begin,end=cycle['begin'],cycle['end']
                    literal=dict(CD_max=interval_maximum(h[:,0],h[:,1],begin,end),CL_max=interval_maximum(h[:,0],h[:,2],begin,end),
                        St=CY.DIAMETER/((end-begin)*CY.UMEAN),dp=float(np.interp((begin+end)/2,h[:,0],h[:,3])))
                errors={k:abs(literal[k]/v-1) for k,v in CY.REFERENCE.items()} if literal else None
                row['single_cycle_errors']=errors;row['joint_force_admitted']=bool(result['force_admitted'] and errors and max(errors.values())<=.01)
                whole=event_metrics(raw,data['config']['end']);late=event_metrics(raw,data['config']['end'],data['config']['end']-2.)
                assert abs(whole['mean_unknowns']-raw['mean_unknowns'])<1e-6
                row.update(whole_counts=whole,developed_counts=late,history_sha256=C.sha(history))
                row['structural_qualified']=bool(kind!='trained' or min(whole['wake_reduced_coordinate_fraction'],whole['wake_reduced_area_fraction'],late['wake_reduced_coordinate_fraction'],late['wake_reduced_area_fraction'])>.5)
            rows.append(row)
    expected={.05,.03,.01,.003}|({.04} if kind=='poly' else {.025,.02,.015})
    assert {float(r['setting'].split(':')[1]) for r in rows}==expected,'Do not select from a partial method ladder'
    eligible=[r for r in rows if r['status']=='ok' and r['joint_force_admitted'] and r['structural_qualified']]
    selected=min(eligible,key=lambda r:r['mean_unknowns']) if eligible else None
    evidence=dict(planning_only=True,accepted_for_report=False,parent_terminal_audits_required=True,sources=sources,kind=kind,rows=rows,selected=selected,
        rule='Complete fixed per-method Re100 ladder, joint one-percent force and trained whole/developed wake-majority gates, then lowest evolved count. No time ranking across jobs. Final selected configuration and full terminal audits must match before a certificate is accepted.')
    C.save(C.HERE/f'evidence/r2-early-{kind}-selection.json',evidence)
    if selected is None:print(kind,'has no complete eligible candidate; no check plan generated');return
    cfg=normalized_config(selected);cfg.update(repeat=1,clear_cache=True);plans=[]
    for variant in ('half','tight_cg'):
        current=copy.deepcopy(cfg)
        if variant=='half':
            for key in ('dt_factor','startup_factor','native_step_factor'):current[key]/=2
        else:current.update(pressure_backend='cg',poisson_tol=1e-10)
        plans.append(dict(name=kind+'_'+variant,driver='nested',args=argv(current)))
    C.save(C.HERE/f'plans/r2-early-{kind}-checks100.json',plans)
    print('Provisional planning candidate:',kind,selected['setting'],selected['mean_unknowns'],'not accepted report evidence')
if __name__=='__main__':main()
