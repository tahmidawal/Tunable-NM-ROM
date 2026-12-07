"""CPU replay of raw held-out evidence, counts, provenance and frozen selections."""
from pathlib import Path
from collections import Counter
import hashlib,json,subprocess
import numpy as np
import paired_measurement as P
L=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 run=L/'runs/costho-heldout';out=run/'output';prov=read(out/'provenance.json');cfg=prov['config']
 assert read(out/'completion.json')['completed']
 assert prov['backend']=='gpu' and prov['x64'] and prov['precision']=='highest' and 'L40S' in prov['gpu']
 assert prov['job_id']==(run/'JOB_ID.txt').read_text().strip()
 assert prov['source_commit']==(run/'COMMIT.txt').read_text().strip()
 def committed_hash(rel):
  return hashlib.sha256(subprocess.check_output(['git','show',f"{prov['source_commit']}:experiments/unified-head-span/{rel}"],cwd=L)).hexdigest()
 source_checks={
  'cost/run_costho.py':prov['driver_sha256'],'cost/corrected_subject.py':prov['adapter_sha256'],
  'cost/ns_query.py':prov['query_sha256'],'cost/paired_measurement.py':prov['measurement_sha256'],
  **prov['corrected_sources']}
 assert all(committed_hash(p)==digest for p,digest in source_checks.items())
 assert prov['config_sha256']==sha(L/'configs/costho-heldout.json')
 assert prov['config_sha256']==committed_hash('configs/costho-heldout.json')
 assert cfg['eval_seed']==2026112301 and cfg['case_ids']==list(range(32))
 freeze=read(L/'cost/COSTHO-DEVELOPMENT-FREEZE.json')
 assert sha(L/'cost/COSTHO-DEVELOPMENT-FREEZE.json')==cfg['development_freeze_sha256']
 assert freeze['comparators']==cfg['frozen_comparators']
 cohort=read(out/'cohort_verification.json')
 assert cohort['parameters_equal'] and all(x['exact']==x['rounded12']==0 for x in cohort['overlaps'])
 assert cohort['registration_sha256']==committed_hash('ns/FRESH_COHORT_REGISTRATION.json')
 assert (run/'REMOTE_RESULTS.sha256').read_bytes()==(run/'RESULTS.sha256').read_bytes()
 contract=read(out/'paired/contract.json');result=read(out/'paired/result.json')
 subjects=[P.Subject(x['name'],x['family'],x['mesh'],lambda *_:None) for x in contract['subjects']]
 names=[s.name for s in subjects];targets=contract['target_names'];assert len(names)==108 and len(set(names))==108
 rows=[json.loads(line) for line in (out/'paired/invocations.jsonl').read_text().splitlines()]
 expected=set()
 for block,reps,ids in [('sentinel_before',3,[0]),('selection',3,cfg['case_ids']),('confirmation',5,cfg['case_ids']),('sentinel_after',3,[0])]:
  expected.update((block,n,ci,rep) for n in names for ci in ids for rep in range(reps))
 counts=Counter((r['block'],r['subject'],r['case_id'],r['repetition']) for r in rows)
 assert set(counts)==expected and set(counts.values())=={1}
 summaries={}
 for block in ['sentinel_before','selection','confirmation','sentinel_after']:
  ids=[0] if block.startswith('sentinel') else cfg['case_ids']
  summaries[block]=P.summarize([r for r in rows if r['block']==block],subjects,ids)
 assert summaries['selection']==read(out/'paired/selection.json')
 assert summaries['confirmation']==result['confirmation']
 observed=P.select_comparators(summaries['selection'],targets,cfg['n'])
 assert observed==read(out/'paired/observed_matches.json')['comparators']
 assert cfg['frozen_comparators']==read(out/'paired/frozen_comparators.json')['comparators']
 for key,choices in [('comparisons',cfg['frozen_comparators']),('descriptive_comparisons',observed)]:
  replay=P.confirmation_summary(summaries['confirmation'],choices,cfg['drift_gate_ratio'],summaries['selection'],summaries['sentinel_before'],summaries['sentinel_after'])
  assert replay==result[key],key
 q=read(out/'numerical_qualification.json');assert set(q)==set(names)
 assert all(set(cases)==set(map(str,cfg['case_ids'])) for cases in q.values())
 paired=sum('initializer' in x for cases in q.values() for x in cases.values())
 audit_paths=list((out/'initializer_audits').iterdir());assert len(audit_paths)==paired*5
 checked=0;gradients=[]
 for path in (out/'initializer_audits').glob('*_primary.json'):
  for p in [path,path.with_name(path.name.replace('_primary.json','_secondary.json'))]:
   d=read(p);arrays=p.parent/d['audit_arrays'];assert sha(arrays)==d['audit_array_sha256']
   with np.load(arrays) as z:
    assert np.array_equal(z['returned_code'],np.asarray(d['code']))
    assert all(z[k].dtype==np.float64 for k in z.files)
    for prefix,key in [('', 'direct_returned_check'),('anchored_','anchored_returned_check')]:
     r=z[f'returned_{prefix}residual'];j=z[f'returned_{prefix}jacobian']
     gradient=float(np.max(np.abs(j.T@r)/(np.maximum(np.linalg.norm(j,axis=0),1e-30)*np.maximum(np.linalg.norm(r),1e-30))))
     reported=d['fit'][key]['gradient']
     assert abs(gradient-reported)<=64*np.finfo(np.float64).eps
     if d['qualified']:assert gradient<=d['gtol']
     gradients.append({'gradient':gradient,'reported':reported,'gtol':d['gtol']})
   checked+=1
 for row in rows:
  assert row['elapsed_ms']>0 and row['status'] in ['ok','failed']
  if row['status']=='ok':
   assert row['output_dtype']=='float64' and row['output_shape']==[6,3,64,64,64]
   assert np.isfinite(row['relative_errors']).all()
   diag=row['solver_diagnostics'];assert diag['pre_timing_numerical_qualification']
   if 'initializer' in diag:
    x=diag['initializer'];assert x['qualified'] and x['direct_gradient']<=x['gtol'] and x['anchored_gradient']<=x['gtol']
 log=(run/'job.log').read_text();assert 'jax_backend=gpu' in log and log.rstrip().endswith('RUN_EXIT=0')
 forbidden=['captured large constant','out of memory','out-of-memory','no space left','Traceback']
 assert not any(s.lower() in log.lower() for s in forbidden)
 result_audit={'passed':True,'scope':'CPU replay of complete held-out raw evidence; no additional solver invocations',
  'job_id':prov['job_id'],'source_commit':prov['source_commit'],'subjects':len(subjects),'raw_invocations':len(rows),
  'block_counts':dict(Counter(r['block'] for r in rows)),'unique_invocation_keys':len(counts),
  'initializer_case_setting_pairs':paired,'retained_initializer_files':len(audit_paths),'verified_npz_json_pairs':checked,
  'raw_sha256':sha(out/'paired/invocations.jsonl'),'configuration_sha256':prov['config_sha256'],
  'source_files_matched_to_committed_content':len(source_checks),'cohort_registration_and_nonoverlap_passed':True,
  'cpu_stationarity_records_replayed':len(gradients),
  'cpu_stationarity_records_within_tolerance':sum(x['gradient']<=x['gtol'] for x in gradients),
  'largest_cpu_vs_gpu_gradient_difference':max(abs(x['gradient']-x['reported']) for x in gradients),
  'ordinary_numpy_overflow_warning_lines':[x for x in log.splitlines() if 'RuntimeWarning: overflow' in x],
  'qualification_and_comparator_summaries_recomputed_exactly':True,'no_repetitions_discarded':True}
 P.write_json(L/'report/COSTHO-integrity.json',result_audit);print(json.dumps(result_audit,indent=2))
if __name__=='__main__':main()
