"""Derive force qualification from explicitly named retained raw histories."""
import common as C
import argparse,json,re,hashlib,subprocess
from pathlib import Path
import numpy as np
from measure import assess,repetition_summary,interval_maximum
from bench import cylinder_case as CY


def audit(name,result):
    manifest=C.LANE/'manifests'/f'retention-{name}.json';retention=json.loads(manifest.read_text())
    root=C.HERE/'out/cluster'/name;job=str(result['meta']['job'])
    stdout=(root/'logs'/f'{job}.out').read_text();stderr=(root/'logs'/f'{job}.err').read_text()
    findings=[]
    if 'jax_backend=gpu' not in stdout:findings.append('GPU preflight marker absent')
    if not result['meta'].get('x64') or result['meta'].get('matmul_precision')!='highest':findings.append('numeric precision not established')
    if not retention.get('local_and_remote_verified') or not retention.get('remote_removed'):findings.append('retention or remote cleanup incomplete')
    bad=re.findall(r'(?im)^.*(?:captured.large.constant|out.of.memory|RESOURCE_EXHAUSTED|no space left on device|disk quota exceeded).*$','\n'.join([stdout,stderr]))
    if bad:findings.append('prohibited warning/error in log')
    mismatches=[]
    for path,expected in result['meta']['sources'].items():
        raw=subprocess.check_output(['git','show',result['meta']['commit']+':experiments/burgers-tree-embeddings/'+path])
        if hashlib.sha256(raw).hexdigest()!=expected:mismatches.append(path)
    if mismatches:findings.append('runtime content differs from recorded git source')
    devices=set(re.findall(r'GPU-[0-9a-f-]+',result['meta'].get('gpu','')))
    processes=[]
    for line in result['meta'].get('gpu_processes','').splitlines():
        fields=[v.strip() for v in line.split(',')]
        if len(fields)>=2 and fields[0].isdigit() and fields[1] in devices:
            processes.append(int(fields[0]))
    other=[pid for pid in processes if pid!=result['meta'].get('pid')]
    isolation=bool(devices and processes and not other)
    return dict(accepted=not findings,findings=findings,source_mismatches=mismatches,log_flags=bad,
                timing_isolation_verified=isolation,other_same_device_processes=other,
                source_commit=result['meta']['commit'],stdout_sha256=C.sha(root/'logs'/f'{job}.out'),
                stderr_sha256=C.sha(root/'logs'/f'{job}.err'),retention_manifest_sha256=C.sha(manifest))

def analyze(name):
    assert re.fullmatch(r'cy[A-Za-z0-9]+',name),name
    directory=C.HERE/'out/cluster'/name/'output';source=directory/'result.json'
    original=json.loads(source.read_text());derived=json.loads(source.read_text())
    derived['evidence_audit']=audit(name,original)
    derived['derived_from']=dict(job=name,result_sha256=C.sha(source),retained_path=str(source.relative_to(C.HERE)))
    # A terminal Slurm interruption may occur after complete child invocations
    # but before job_panel copies their index. Recover only exact retained child
    # rows, keeping the raw root/child JSON unchanged and hashed. An incomplete
    # trajectory never becomes an admitted full solve.
    recovered=[];seen={(r.get('panel'),r['key']) for r in derived['rows']}
    for panel in original.get('panels',[]):
        childfile=directory/panel['name']/'result.json'
        if not childfile.exists():continue
        child=json.loads(childfile.read_text())
        assert child['meta']['commit']==original['meta']['commit'] and child['meta']['sources']==original['meta']['sources']
        added=0
        for row in child.get('rows',[]):
            if (panel['name'],row['key']) in seen:continue
            row.update(panel=panel['name'],subdirectory=panel['name'],invocation_config=child['config'])
            for key in ('reference','reference_sha256','model_sha256','frozen_protocol_sha256','model_storage'):
                if key in child:row[key]=child[key]
            if row['status']=='running':row.update(original_status='running',status='interrupted')
            derived['rows'].append(row);seen.add((panel['name'],row['key']));added+=1
        if added:recovered.append(dict(file=str(childfile.relative_to(C.HERE)),sha256=C.sha(childfile),rows=added))
    derived['derived_from']['recovered_child_indices']=recovered
    for row in derived['rows']:
        config=row.get('invocation_config',original['config'])
        reference=CY.REFERENCE if config.get('re')==100. else row.get('reference',original.get('reference'))
        child=directory/row.get('subdirectory','');file=child/f"{row['key']}_history.npz"
        if file.is_file():
            with np.load(file) as v:
                keys=['t','cd','cl','dp','leaves']+(['divergence'] if 'divergence' in v else [])
                h=np.column_stack([v[k] for k in keys])
            row.update(assess(h,reference,config.get('window',2.)))
            row['observed_final_time']=float(h[-1,0])
            if row['status']=='ok':assert abs(h[-1,0]-config['end'])<1e-10,'Incomplete trajectory labeled ok'
            else:
                row['force_admitted']=False;row['force_admission_reasons'].append('trajectory did not complete')
            cycles=row['statistics']['complete_cycles']
            if cycles:
                cycle=cycles[-1];begin,end=cycle['begin'],cycle['end'];period=end-begin
                single=dict(CD_max=interval_maximum(h[:,0],h[:,1],begin,end),
                            CL_max=interval_maximum(h[:,0],h[:,2],begin,end),
                            St=CY.DIAMETER/(period*CY.UMEAN),
                            dp=float(np.interp((begin+end)/2,h[:,0],h[:,3])))
                single_ref=reference
                if config.get('re')!=100. and config.get('reference_statistics'):
                    reference_file=Path(config['reference_statistics'])
                    assert C.sha(reference_file)==row.get('reference_sha256',original.get('reference_sha256'))
                    single_ref=json.loads(reference_file.read_text())['single_cycle_statistics']
                errors={k:abs(single[k]/v-1) for k,v in single_ref.items()} if single_ref else None
                row.update(single_cycle_statistics=single,single_cycle_interval=[begin,end],single_cycle_errors=errors,
                           single_cycle_force_admitted=bool(row['force_admitted'] and errors and all(v<=.02 for v in errors.values())),
                           single_cycle_note='Literal last complete developed period. Added diagnostic and stricter force screen; original stationary-cycle estimator/gates remain unchanged.')
            row['history_sha256']=C.sha(file);row['weak_divergence_max']=float(h[:,5].max()) if h.shape[1]>5 else None
            row['history_path']=str(file.relative_to(C.HERE))
            if 'implicit_force_gaps' in row:
                gaps=np.asarray(row['implicit_force_gaps']);late=gaps[gaps[:,0]>=h[-1,0]-2.]
                row['developed_tentative_force_gap_max']=dict(CD=float(abs(late[:,1]).max()),CL=float(abs(late[:,2]).max()))
            row['raw_sample_count']=len(h)
        elif row['status']=='ok':raise FileNotFoundError(file)
        else:
            partial=child/f"{row['key']}_partial_history.npz"
            if partial.is_file():
                with np.load(partial) as v:retained=np.asarray(v['history'])
                assert retained.ndim==2 and len(retained)>0 and np.all(np.isfinite(retained[:,0]))
                row.update(last_observed_time=float(retained[-1,0]),partial_sample_count=len(retained),
                    retained_partial_history_path=str(partial.relative_to(C.HERE)),retained_partial_history_sha256=C.sha(partial),
                    last_observed_time_note='Last retained checkpoint sample; stdout may advance further. Incomplete trajectory is never force-qualified.',
                    force_admitted=False,force_admission_reasons=['trajectory did not complete'])
    for row in derived['rows']:
        row['retained_raw_arrays']=[k for k in ('intervals','changes','implicit_force_gaps','sample_wall_trace') if k in row]
        for key in row['retained_raw_arrays']:row.pop(key)
    groups={}
    for row in derived['rows']:
        if row['status']!='ok':continue
        group=(row.get('scheme',row.get('kind','unknown')),row['setting'],row.get('dt_factor',row.get('invocation_config',original['config']).get('dt_factor')),row.get('panel'))
        groups.setdefault(group,[]).append(row)
    derived['repetition_summaries']=[]
    for key,rows in groups.items():
        warm=[r['seconds_per_time'] for r in rows if r['repeat']>0]
        derived['repetition_summaries'].append(dict(method=key[0],setting=key[1],dt_factor=key[2],panel=key[3],
             warm_count=len(warm),warm=repetition_summary(warm) if warm else None,
             qualified_warm_count=sum(r['repeat']>0 and r.get('force_admitted',False) for r in rows),
             cold_seconds_per_time=next((r['seconds_per_time'] for r in rows if r['repeat']==0),None)))
    return derived


def sensitivity(first,second,reference=CY.REFERENCE,tolerance=.003):
    differences={k:abs(first['statistics'][k]-second['statistics'][k])/v
                 for k,v in reference.items() if k in first.get('statistics',{}) and k in second.get('statistics',{})}
    complete=set(differences)==set(reference)
    return dict(differences=differences,threshold=tolerance,all_below_threshold=complete and all(v<=tolerance for v in differences.values()),
                both_force_admitted=bool(first.get('force_admitted') and second.get('force_admitted')),
                note='Statistic agreement alone does not establish spatial convergence or equal accuracy.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--out');a=ap.parse_args()
    result=analyze(a.job);target=Path(a.out) if a.out else C.HERE/'evidence'/f'{a.job}-forces.json'
    assert target.resolve().is_relative_to(C.HERE)
    C.save(target,result)
    for row in result['rows']:
        print(row['key'],row['status'],row.get('errors'),row.get('force_admission_reasons'))
