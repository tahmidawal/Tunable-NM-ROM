"""Verify retained source provenance, precision, GPU preflight and timing eligibility."""
import hashlib
import json
import re
import subprocess
import pickle
from pathlib import Path
import numpy as np
import common as C

prefix='experiments/burgers-tree-embeddings/'
roots=tuple(prefix+s for s in ('nonlinear/nsdec2/','nonlinear/nsdec/','release/adaptive-patch-tree/'))
datasets={};trained={}
for path in (C.HERE/'out').glob('ns2*/data.json'):
    d=json.loads(path.read_text())
    datasets[d['config']['tag']]=d
for path in (C.HERE/'out').glob('ns2*/train*.json'):
    d=json.loads(path.read_text())
    if d.get('status')!='complete' or 'model_sha256' not in d:continue
    data=datasets[d['config']['data']]
    files={f['path']:f['sha256'] for f in data['files']}
    assert all(files[f['path']]==f['sha256'] for f in d['provenance']),path
    trained[d['model_sha256']]=dict(file=str(path.relative_to(C.HERE)),commit=d['meta']['commit'],
                                  data_tag=d['config']['data'],data_storage=data['config'].get('storage','float32'))
for path in (C.HERE/'out').glob('ns2*/distill.json'):
    d=json.loads(path.read_text())
    assert d['status']=='complete' and d['teacher_sha256'] in trained,path
    teacher=trained[d['teacher_sha256']]
    files={f['path']:f['sha256'] for f in datasets[teacher['data_tag']]['files']}
    assert all(files[f['path']]==f['sha256'] for f in d['provenance']),path
    trained[d['model_sha256']]=dict(file=str(path.relative_to(C.HERE)),commit=d['meta']['commit'],
                                  data_tag=teacher['data_tag'],data_storage=teacher['data_storage'],teacher=teacher)
for path in (C.HERE/'out').glob('ns2*/encoder*.json'):
    d=json.loads(path.read_text())
    assert d['status']=='complete' and d['teacher_sha256'] in trained,path
    teacher=trained[d['teacher_sha256']]
    files={f['path']:f['sha256'] for f in datasets[teacher['data_tag']]['files']}
    assert all(files[f['path']]==f['sha256'] for f in d['provenance']),path
    trained[d['model_sha256']]=dict(file=str(path.relative_to(C.HERE)),commit=d['meta']['commit'],
                                  data_tag=teacher['data_tag'],data_storage=teacher['data_storage'],teacher=teacher)
known_files={f['path']:f['sha256'] for d in datasets.values() for f in d['files']}
for d in datasets.values():
    for f in d.get('parent_files',[]):assert known_files[f['path']]==f['sha256'],f
    if d.get('parent_dataset')=='rates1':
        assert d['parent_data_manifest_sha256']==C.sha(C.HERE/'out/ns2rates1/data.json')
        for key in ('seed','times','cases'):assert d[key]==datasets['rates1'][key],key
for path in (C.HERE/'out').glob('ns2*/train*.json'):
    d=json.loads(path.read_text())
    if d.get('status')=='complete' and d.get('resume_model_sha256'):
        assert d['resume_model_sha256'] in trained,path
        trained[d['model_sha256']]['resume_from']=d['resume_model_sha256']
        trained[d['model_sha256']]['resume_training']=trained[d['resume_model_sha256']]
# The regenerated rate dataset uses identical state trajectories and sampling.
# Its resolution qualification is inherited only after this exact check.
if 'rates1' in datasets and 'v1' in datasets:
    for key in ('seed','times','cases'):assert datasets['rates1'][key]==datasets['v1'][key],key
records=[]
for keep in sorted((C.HERE/'out').glob('ns2*/retained.json')):
    p=json.loads(keep.read_text());root=C.LANE/'results'/p['name']
    manifest=json.loads((C.LANE/'manifests'/f"retention-{p['name']}.json").read_text())
    assert manifest['remote_removed'] and manifest['local_and_remote_verified']
    for f in manifest['files']:assert C.sha(root/f['file'])==f['sha256'],(p['name'],f)
    checked=0
    for line in (root/'SOURCE.sha256').read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        if path.startswith(roots) and path.endswith('.py'):
            content=subprocess.check_output(['git','show',p['source_commit']+':'+path],cwd=C.LANE)
            assert hashlib.sha256(content).hexdigest()==digest,(p['name'],path)
            checked+=1
    stdout=(root/'logs'/f"{p['job']}.out").read_text()
    stderr=(root/'logs'/f"{p['job']}.err").read_text()
    assert 'jax_backend=gpu' in stdout,p['name']
    bad=re.findall(r'^.*(?:captured.*constant|large.*constant|out of memory|RESOURCE_EXHAUSTED|No space left on device|cuInit).*$',stdout+'\n'+stderr,flags=re.I|re.M)
    assert not bad,(p['name'],bad)
    stats=dict(name=p['name'],job=p['job'],source_commit=p['source_commit'],source_files_verified=checked,
               output_checksums_verified=len(manifest['files']),gpu_preflight=True,
               stderr_lines=[s for s in stderr.splitlines() if s],accepted_timing_rows=0,failed_or_ineligible_rows=[],models=[])
    for r in p['files']:
        assert C.sha(C.HERE/r['file'])==r['sha256'],r['file']
        original=root/'output'/Path(r['file']).name
        assert C.sha(original)==r['source_sha256'],r['file']
        if r.get('transform','').startswith('compact JSON'):
            assert json.loads(original.read_text())==json.loads((C.HERE/r['file']).read_text()),r['file']
        if r['file'].endswith('.pkl'):
            with (C.HERE/r['file']).open('rb') as f:model=pickle.load(f)
            def arrays(v):
                if isinstance(v,np.ndarray):return [v]
                if isinstance(v,dict):return [a for x in v.values() for a in arrays(x)]
                if isinstance(v,(tuple,list)):return [a for x in v for a in arrays(x)]
                return []
            weights=arrays(model['params'])
            assert weights and all(v.dtype==np.float64 for v in weights+arrays(model['pod'])),r['file']
            stats['models'].append(dict(file=r['file'],sha256=r['sha256'],all_weights_float64=True,
                                       neural_parameters=sum(v.size for v in weights),bytes=(C.HERE/r['file']).stat().st_size,
                                       architecture=model.get('architecture','standard')))
        if not r['file'].endswith('.json'):continue
        d=json.loads((C.HERE/r['file']).read_text())
        if 'meta' in d:
            assert d['meta']['f64'] and d['meta']['matmul_precision']=='highest',(p['name'],d['meta'])
            assert d['meta']['commit']==p['source_commit'] and str(d['meta']['job'])==str(p['job']),p['name']
            assert 'A100' in d['meta']['gpu'] and d['meta']['device'].startswith('cuda:'),p['name']
        if r['file'].endswith(('solve.json','accuracy.json')) and 'model_sha256' in d:
            assert d['model_sha256'] in trained,(p['name'],d['model_sha256'])
            stats['training_provenance']=trained[d['model_sha256']]
        if Path(r['file']).name.startswith('comparison') and r['file'].endswith('.json'):
            assert d['status'] in ('complete','running') and d['model_sha256'] in trained,p['name']
            if d['status']!='complete':assert manifest['terminal_state'].split()[0]!='COMPLETED'
            stats['training_provenance']=trained[d['model_sha256']]
            stats.setdefault('comparison_training',{})[Path(r['file']).name]=trained[d['model_sha256']]
            cfg=d['config'];expected=len(cfg['cases'].split(','))*sum(1 if sp.split(':')[0].startswith('uniform') or sp.split(':')[0]=='released' else len(cfg['modes'].split(',')) for sp in cfg['specs'].split(';'))
            assert len(d['rows'])<=expected,(p['name'],len(d['rows']),expected)
            if d['status']=='complete':assert len(d['rows'])==expected,(p['name'],len(d['rows']),expected)
            else:stats.setdefault('incomplete_sweeps',[]).append(dict(file=r['file'],completed_rows=len(d['rows']),expected_rows=expected,terminal_state=manifest['terminal_state']))
            for row in d['rows']:
                assert row['case'] in ('nsA_thick','nsB_thin')
                if 'total_elapsed_seconds' in row:
                    work=sum(r['seconds'] for r in row['repetitions'])
                    work+=sum(row[name]['info']['wall_seconds'] for name in ('step_check','quarter_check','elliptic_check') if name in row)
                    assert row['total_elapsed_seconds']>=work
                if 'score_cache_policy' in d:
                    from scorecache import POLICY
                    assert d['score_cache_policy']==POLICY
                    seen=set()
                    for rep in row['repetitions']:
                        cache_records=rep['score_cache_records'];assert len(cache_records)==len(rep['errors'])
                        for record in cache_records:
                            digest=record['state_sha256'];assert len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
                            if record['reused']:assert digest in seen
                            seen.add(digest)
                if row['status']!='ok':
                    stats['failed_or_ineligible_rows'].append({k:v for k,v in row.items() if k not in ('repetitions','traceback')});continue
                assert len(row['repetitions'])==cfg['repeats']
                if 'field_check_repeat' in row:assert row['field_check_repeat']==row['representative_repeat']
                times=[]
                for rep in row['repetitions'][1:]:
                    assert all(v['own_gpu'] and not v['foreign'] for v in rep['contention'])
                    assert np.isfinite(rep['errors']).all() and rep['worst_evolved']==max(rep['errors'][1:])
                    assert rep['seconds']==rep['info']['wall_seconds'] and rep['mean_unknowns']==rep['info']['mean_unknowns']
                    times.append(rep['seconds'])
                    if 'history' in rep['info']:
                        h=rep['info']['history'];mean=sum(v['interval']*v['unknowns'] for v in h)/sum(v['interval'] for v in h)
                        assert abs(mean-rep['mean_unknowns'])<1e-8
                    if row['backend'].startswith('tree'):assert rep['info']['max_poisson_residual']<max(20*cfg['poisson_tol'],1e-7)
                    if 'new_kernel_shapes' in rep['info'] and rep['info']['new_kernel_shapes']>row['repetitions'][0]['info']['new_kernel_shapes']:
                        stats.setdefault('online_kernel_growth',[]).append(dict(case=row['case'],method=row['method'],setting=row['setting'],
                            cold_variants=row['repetitions'][0]['info']['new_kernel_shapes'],variants=rep['info']['new_kernel_shapes'],seconds=rep['seconds'],
                            treatment='all time retained, including online compilation; no repetition excluded'))
                    if 'unknown_history' in rep['info']:
                        h=np.asarray(rep['info']['unknown_history'])
                        mean=np.sum(np.diff(np.r_[0.,h[:,0]])*h[:,1])/cfg['end']
                        assert abs(mean-rep['mean_unknowns'])<1e-8
                assert abs(float(np.median(times))-row['warm_seconds_median'])<1e-12
                paired=row['repetitions'][row['representative_repeat']]
                assert row['mean_unknowns']==paired['mean_unknowns'] and row['worst_evolved']==paired['worst_evolved']
                assert row['max_repeat_error']==max(rep['worst_evolved'] for rep in row['repetitions'][1:])
                if len(times)%2:assert row['warm_seconds_median']==paired['seconds']
                for check_name in ('step_check','quarter_check','elliptic_check'):
                    if check_name not in row:continue
                    check=row[check_name];assert all(v['own_gpu'] and not v['foreign'] for v in check['contention'])
                    assert np.isfinite(check['errors']).all() and np.isfinite(check['gaps']).all()
                stats['accepted_timing_rows']+=1
        if 'rows' in d and 'solve.json' in r['file']:
            assert d['status']=='complete',p['name']
            cfg=d['config']
            expected=len(cfg['cases'].split(','))*(len([x for x in cfg['released'].split(';') if x])+len(cfg['grids'].split(','))*len(cfg['modes'].split(','))*len(cfg['tols'].split(',')))
            assert len(d['rows'])==expected,(p['name'],len(d['rows']),expected)
            for row in d['rows']:
                assert row['case'] in ('nsA_thick','nsB_thin')
                if row['status']!='ok':
                    stats['failed_or_ineligible_rows'].append({k:v for k,v in row.items() if k!='repetitions'});continue
                for rep in row['repetitions'][1:]:
                    assert all(s['own_gpu'] and not s['foreign'] for s in rep['contention'])
                    assert rep['seconds']>0 and rep['mean_unknowns']>0
                    assert np.isfinite(rep['errors']).all() and rep['worst_evolved']==max(rep['errors'][1:])
                    if 'unknown_history' in rep:
                        h=np.array(rep['unknown_history'])
                        mean=np.sum(np.diff(np.r_[0.,h[:,0]])*h[:,1])/cfg['end']
                        assert abs(mean-rep['mean_unknowns'])<1e-8
                    if 'history' in rep['info']:
                        h=rep['info']['history'];mean=sum(v['interval']*v['unknowns'] for v in h)/sum(v['interval'] for v in h)
                        assert abs(mean-rep['mean_unknowns'])<1e-8
                    if 'new_kernel_shapes' in rep['info']:
                        assert rep['info']['new_kernel_shapes']==row['repetitions'][0]['info']['new_kernel_shapes'],(p['name'],'new compilation in a warm pass')
                stats['accepted_timing_rows']+=1
    records.append(stats)
C.save(C.HERE/'out/verification.json',dict(status='passed',jobs=records))
print('verified',len(records),'retained jobs;',sum(r['accepted_timing_rows'] for r in records),'eligible timing rows')
