"""Freeze primary choices using development evidence only, before held-out submission."""
from pathlib import Path
import hashlib,json,datetime
L=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if (L/'runs/costho-heldout/JOB_ID.txt').exists():raise RuntimeError('held-out job already submitted; comparator freeze is immutable')
 dev=L/'runs/costho-devfreeze/output';ctrl=L/'runs/costho-control/output'
 assert read(dev/'completion.json')['completed'] and read(ctrl/'completion.json')['completed']
 agg=read(L/'report/COSTHO-aggregates.json')
 targets=[x['name'] for x in read(L/'configs/costho-heldout.json')['targets']]
 rows=[r for r in agg['controls'] if r['subject'] in targets]
 assert set(r['subject'] for r in rows)==set(targets)
 assert all(r['timing_pass'] and r['error_pass'] for r in rows), 'original-fit reproduction control failed'
 assert all(x['passed'] for x in agg['runs']['costho-control']['parity']), 'development parity failed'
 choices=read(dev/'paired/frozen_comparators.json')['comparators']
 result=read(dev/'paired/result.json');dcfg=read(dev/'provenance.json')['config']
 hpath=L/'configs/costho-heldout.json';hcfg=read(hpath)
 for k in ['n','horizon','truth_dt','reference_absolute_gate','reference_fraction_of_target_error','rom','fit_check_gtol',
           'solver_refinement','targets','pod_head_settings','pod_span_ranks','classical_candidates','energy_rule','M_max','trunc_tol',
           'selection_repetitions','confirmation_repetitions','drift_gate_ratio']:
  assert dcfg[k]==hcfg[k],k
 thresholds={n:{k:result['confirmation'][n][k] for k in ['median_case_evolved_max_error','worst_evolved_error']}
             for n in targets if result['confirmation'][n]['complete']}
 manifest={'scope':'Primary comparator choices and accuracy ceilings frozen on corrected-fit development cases only',
  'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'source_job_id':read(dev/'provenance.json')['job_id'],'source_commit':read(dev/'provenance.json')['source_commit'],
  'development_seed':dcfg['eval_seed'],'development_case_ids':dcfg['case_ids'],
  'source_selection_sha256':sha(dev/'paired/selection.json'),'source_result_sha256':sha(dev/'paired/result.json'),
  'source_freeze_sha256':sha(dev/'paired/frozen_comparators.json'),
  'comparators':choices,'thresholds':thresholds,'unqualified_development_targets':[n for n in targets if n not in thresholds],
  'original_fit_control_pass':True,'heldout_has_not_been_submitted':True}
 path=L/'cost/COSTHO-DEVELOPMENT-FREEZE.json';path.write_text(json.dumps(manifest,indent=2)+'\n')
 hcfg.update(frozen_comparators=choices,frozen_thresholds=thresholds,development_freeze_sha256=sha(path))
 hpath.write_text(json.dumps(hcfg,indent=2)+'\n')
 print(json.dumps({'source_job_id':manifest['source_job_id'],'freeze_sha256':sha(path),'unqualified_development_targets':manifest['unqualified_development_targets'],'comparators':choices},indent=2))
if __name__=='__main__':main()
