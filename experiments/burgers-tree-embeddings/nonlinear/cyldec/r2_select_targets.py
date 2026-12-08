"""Count-based Re100 selection; no held-out observation can enter this rule."""
import common as C
import argparse,copy,json,math
from r2_evidence import read_job,row_at,signature

KINDS=('trained','pod','bubble','poly','natural')

def normalized_config(row):
    cfg=copy.deepcopy(row['invocation_config']);kind=row.get('kind','natural')
    if kind=='natural':cfg['plan']=row['setting']
    else:cfg.update(kinds=kind,tolerances=f"{float(row['setting'].split(':')[1]):g}")
    return cfg

def argv(config):
    args=[]
    for key,value in config.items():
        if key=='out' or value is None or value is False:continue
        args.append('--'+key.replace('_','-'))
        if value is True:continue
        args.append('{model}' if key=='model' else str(value))
    return args

def ref(file,result,row):
    return dict(file=file,sha256=C.sha(C.HERE/file),key=row['key'],panel=row.get('panel'),job=result['derived_from']['job'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',default='cyr2main28,cyr2fine29,cyr2front31')
    ap.add_argument('--numerical-checks',action='append',default=[],help='Immutable Re100-only sensitivity JSON; reject every failed exact-base certificate and reuse every passing one')
    a=ap.parse_args();records=[];sources=[];certificates=[];check_sources=[]
    for name in a.numerical_checks:
        path=C.HERE/name;data=json.loads(path.read_text());check_sources.append(dict(file=str(path.relative_to(C.HERE)),sha256=C.sha(path)))
        for check in data['checks']:
            base=row_at(check['base']);row_at(check['check_row']);assert base['invocation_config']['re']==100.,'No held-out observation may select Re100 settings'
            assert signature(base)==check['base_signature'];certificates.append(check)
    def matching(row):return [v for v in certificates if v['base_signature']==signature(row)]
    def failures(row):return [v for v in matching(row) if not v['qualified']]
    for name in a.jobs.split(','):
        file,result=read_job(name)
        sources.append(dict(file=file,sha256=C.sha(C.HERE/file)))
        for row in result['rows']:
            if row['status']!='ok':continue
            assert row['invocation_config']['re']==100. and abs(row['observed_final_time']-row['invocation_config']['end'])<1e-10
            kind=row.get('kind','natural');records.append((kind,file,result,row))
    selected={};plans=[];checks=[]
    for kind in KINDS:
        candidates=[v for v in records if v[0]==kind];assert candidates,kind
        force=[v for v in candidates if v[3].get('joint_force_admitted') and not failures(v[3])]
        broad=[v for v in force if kind!='trained' or min(v[3]['wake_reduced_coordinate_fraction'],v[3]['wake_reduced_area_fraction'],
            v[3]['developed_counts']['wake_reduced_coordinate_fraction'],v[3]['developed_counts']['wake_reduced_area_fraction'])>.5]
        if broad:chosen=min(broad,key=lambda v:v[3]['mean_unknowns']);reason='Lowest evolved count among joint force-screened structurally eligible rows'
        elif force:chosen=min(force,key=lambda v:v[3]['mean_unknowns']);reason='Force screen passes but no trained row meets wake majority; negative deliverable evidence'
        else:
            def badness(item):
                row=item[3];stats=row['statistics'];drift=stats.get('cycle_amplitude_spread');stationary=stats.get('cycles',0)>=4 and stats.get('period_spread',1)<.005 and drift is not None and drift<.005
                errors=[*(row.get('errors') or {}).values(),*(row.get('single_cycle_errors') or {}).values()]
                maximum=max((x if x is not None else math.inf) for x in errors) if errors else math.inf
                return (not stationary,maximum,row['mean_unknowns'])
            chosen=min(candidates,key=lambda item:(bool(failures(item[3])),badness(item)));reason='No unrejected joint one-percent force candidate; explicitly unqualified least-bad complete row'
        _,file,result,row=chosen;cfg=normalized_config(row)
        matches=matching(row);rejected=failures(row)
        complete_checks=all(any(v['check']==variant for v in matches) for variant in ('half','tight_cg')) and not rejected
        selected[kind]=dict(base=ref(file,result,row),reason=reason,force_candidate=bool(row.get('joint_force_admitted') and not rejected),
            force_screen_passed=bool(row.get('joint_force_admitted')),numerically_qualified=complete_checks,numerical_rejections=rejected,
            trained_majority_qualified=kind!='trained' or bool(broad),config=cfg,mean_unknowns=row['mean_unknowns'],errors=row.get('single_cycle_errors'))
        repeated=copy.deepcopy(cfg);repeated.update(repeat=4,clear_cache=True)
        plans.append(dict(name=kind,driver='natural_r2' if kind=='natural' else 'nested',args=argv(repeated)))
        if row.get('joint_force_admitted') and not rejected:
            half=copy.deepcopy(cfg);half.update(repeat=1,clear_cache=True);half['dt_factor']/=2;half['startup_factor']/=2
            if 'native_step_factor' in half:half['native_step_factor']/=2
            tight=copy.deepcopy(cfg);tight.update(repeat=1,clear_cache=True,pressure_backend='cg',poisson_tol=1e-10)
            for tag,config in [('half',half),('tight_cg',tight)]:
                if not any(v['check']==tag for v in matches):checks.append(dict(name=kind+'_'+tag,driver='natural_r2' if kind=='natural' else 'nested',args=argv(config)))
    result=dict(reynolds=100.,sources=sources,numerical_check_sources=check_sources,selection_rule='Force/structural screens, reject every failed exact numerical certificate, then lowest complete-run evolved count; never cross-job timing or a Re95 score.',selected=selected,
        natural_checks_note='Reuse only exact-matching complete cyr2nat30 checks; otherwise generate the missing checks. Unqualified rows do not acquire a numerical certificate.')
    C.save(C.HERE/'evidence/r2-selected100.json',result);C.save(C.HERE/'plans/r2-repeat100.json',plans);C.save(C.HERE/'plans/r2-check100.json',checks)
    C.save(C.HERE/'plans/r2-check100-primary.json',[e for e in checks if e['name'].split('_')[0] in ('trained','pod','natural')])
    C.save(C.HERE/'plans/r2-check100-controls.json',[e for e in checks if e['name'].split('_')[0] in ('bubble','poly')])
    released=dict(name='released',driver='released',args=['--plan','3:.01:5:.1','--re','100','--end','8','--repeat','1','--clear-cache'])
    C.save(C.HERE/'plans/r2-repeat100-with-release.json',[*plans,released])
    for kind,row in selected.items():print(kind,row['config'].get('tolerances',row['config'].get('plan')),row['mean_unknowns'],row['force_candidate'],row['reason'])
if __name__=='__main__':main()
