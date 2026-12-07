"""Generate COSTHO from raw invocations and scheduler records; no typed results."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
L=Path(__file__).resolve().parents[1]; O=Path(__file__).resolve().parent

def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def observed(rows,ids):
 per={}
 for ci in ids:
  rr=[r for r in rows if r['case_id']==ci and r.get('evolved_max_error') is not None]
  if not rr:continue
  tt=[r['elapsed_ms'] for r in rr];q1,q3=np.quantile(tt,[.25,.75])
  per[str(ci)]={'median_ms':float(np.median(tt)),'repetitions_ms':tt,
   'error':max(r['evolved_max_error'] for r in rr),'initial_error':max(r['initial_error'] for r in rr),
   'outliers':int(sum(t<q1-1.5*(q3-q1) or t>q3+1.5*(q3-q1) for t in tt))}
 return {'cases':per,'case_count':len(per),'median_ms':float(np.median([x['median_ms'] for x in per.values()])) if per else None,
  'median_error':float(np.median([x['error'] for x in per.values()])) if per else None,
  'worst_error':max((x['error'] for x in per.values()),default=None),
  'worst_initial_error':max((x['initial_error'] for x in per.values()),default=None),
  'outliers':sum(x['outliers'] for x in per.values()),'invocations':len(rows),
  'failures':sum(r['status']!='ok' for r in rows),'complete':len(per)==len(ids) and all(r['status']=='ok' for r in rows)}

def load(p):
 prov=read(p/'output/provenance.json',{});cfg=prov.get('config',read(L/'configs'/f'{p.name}.json',{}))
 res=read(p/'output/paired/result.json',{});raw=p/'output/paired/invocations.jsonl'
 rr=[json.loads(x) for x in raw.read_text().splitlines()] if raw.exists() else []
 obs={}
 for n in sorted(set(r['subject'] for r in rr)):
  block='confirmation' if any(r['subject']==n and r['block']=='confirmation' for r in rr) else 'selection'
  obs[n]={'block':block,**observed([r for r in rr if r['subject']==n and r['block']==block],cfg['case_ids'])}
 qual=read(p/'output/numerical_qualification.json',{});comparison_sets={}
 for kind in ['comparisons','descriptive_comparisons']:
  comparisons={}
  for n,groups in res.get(kind,{}).items():
   comparisons[n]={}
   for g,e in groups.items():
    e=dict(e);c=e.get('comparator')
    if c and obs[c]['median_ms'] and obs[n]['median_ms']:
     ratios=[obs[c]['cases'][ci]['median_ms']/v['median_ms'] for ci,v in obs[n]['cases'].items() if ci in obs[c]['cases']]
     e.update(observed_ratio=obs[c]['median_ms']/obs[n]['median_ms'],paired_ratio_median=float(np.median(ratios)),
      paired_ratio_min=min(ratios),paired_ratio_max=max(ratios),target_faster_cases=sum(x>1 for x in ratios),paired_cases=len(ratios),
      numerical_pass=all(v['passed'] for arm in [n,c] for v in qual.get(arm,{}).values()) and obs[n]['complete'] and obs[c]['complete'])
     e['qualified']=bool(e['qualified'] and e['numerical_pass'])
     threshold=cfg.get('frozen_thresholds',{}).get(n)
     if threshold:
      flags={arm:bool(obs[arm]['complete'] and obs[arm]['median_error']<=threshold['median_case_evolved_max_error'] and obs[arm]['worst_error']<=threshold['worst_evolved_error']) for arm in [n,c]}
      e.update(frozen_threshold_eligibility=flags,qualified_fixed_threshold=bool(all(flags.values()) and e['numerical_pass'] and e.get('all_drift_gates_pass',False)))
    comparisons[n][g]=e
  comparison_sets[kind]=comparisons
 log=(p/'job.log').read_text(errors='replace') if (p/'job.log').exists() else ''
 issues=[x for x in log.splitlines() if any(t in x.lower() for t in ['captured constant','large constant','out of memory','out-of-memory','no space left','traceback'])]
 accounting=[]
 if (p/'sacct.txt').exists():
  lines=(p/'sacct.txt').read_text().splitlines()
  for line in lines[1:]:
   c=line.split('|')
   if not c[0] or '.' in c[0]:continue
   a=dict(zip(lines[0].split('|'),c));tres=dict(x.split('=',1) for x in a['AllocTRES'].split(',') if '=' in x)
   a['allocated_gpu_seconds']=int(a['ElapsedRaw'])*int(tres.get('gres/gpu',0));accounting.append(a)
  if any(a['State']=='RESIZING' for a in accounting):
   batch=[dict(zip(lines[0].split('|'),line.split('|'))) for line in lines[1:] if line.split('|')[0].endswith('.batch')]
   assert len(batch)==1 and batch[0]['State']=='COMPLETED'
   final=accounting[-1].copy();final['scheduler_parent_elapsed_sum']=sum(int(a['ElapsedRaw']) for a in accounting)
   final['accounting_note']='Memory adjustment arrived after start. Slurm RESIZING parent incorrectly starts at submission; completed batch/extern interval is the actual allocation, independently confirmed by recorded StartTime before resizing.'
   final['ElapsedRaw']=batch[0]['ElapsedRaw'];final['allocated_gpu_seconds']=int(batch[0]['ElapsedRaw'])
   accounting=[final]
 return dict(name=p.name,config=cfg,provenance=prov,result=res,observed=obs,comparisons=comparison_sets['comparisons'],descriptive_comparisons=comparison_sets['descriptive_comparisons'],qualification=qual,
  completed=read(p/'output/completion.json',{}).get('completed',False),accounting=accounting,
  gpu_preflight='jax_backend=gpu' in log,run_exit='RUN_EXIT=0' in log,log_issues=issues,
  parity=read(p/'output/implementation_parity.json',[]),cold=read(p/'output/cold_deployment.json',[]),
  offline_setup=read(p/'output/offline_setup.json',[]),
  failures=dict(Counter(r.get('reason','') for r in rr if r['status']!='ok')),raw_sha256=sha(raw) if raw.exists() else None)

def main():
 runs={p.name:load(p) for p in sorted((L/'runs').glob('costho-*')) if p.is_dir()};h=runs.get('costho-heldout',{});ctrl=runs.get('costho-control',{})
 controls=[]
 for label,path in [('p04',L/'cost/historical/p04-result.json'),('c6',L/'runs/c6-cost-dev16/output/paired/result.json')]:
  hist=read(path,{}) .get('confirmation',{})
  for n,v in ctrl.get('observed',{}).items():
   if n not in hist:continue
   old=hist[n]['cases'];ids=list(v['cases'])
   if not ids or not all(ci in old for ci in ids):continue
   oldms=float(np.median([old[ci]['median_ms'] for ci in ids]));ratio=v['median_ms']/oldms
   diff=max(abs(v['cases'][ci]['error']-old[ci]['evolved_max_error']) for ci in ids)
   controls.append(dict(historical=label,subject=n,cases=len(ids),block=v['block'],current_ms=v['median_ms'],historical_ms=oldms,
    time_ratio=ratio,max_absolute_error_difference=diff,timing_pass=1/1.25<=ratio<=1.25,error_pass=diff<=1e-6))
 init=[];failed=[]
 for n,bycase in h.get('qualification',{}).items():
  for ci,q in bycase.items():
   if not q['passed']:failed.append(dict(subject=n,case=int(ci),checks=q))
   if 'initializer' in q:init.append(dict(subject=n,case=int(ci),**q['initializer']))
 numerical_summary={}
 for name,cases in h.get('qualification',{}).items():
  numerical_summary[name]={'cases':len(cases),'passed':sum(q['passed'] for q in cases.values()),
   'primary_solver_failures':sum(not q['solver'] for q in cases.values()),
   'initializer_failures':sum(not q.get('initializer',{'passed':True})['passed'] for q in cases.values()),
   'solver_refinement_failures':sum(not q.get('solver_refinement',{'passed':True})['passed'] for q in cases.values()),
   'reference_or_nonfinite_failures':sum(not q['reference']['passed'] for q in cases.values())}
 audits=dict(pairs=len(init),passed=sum(r['passed'] for r in init),
  max_primary_gradient=max((max(r['primary']['direct_gradient'],r['primary']['anchored_gradient']) for r in init),default=None),
  max_secondary_gradient=max((max(r['secondary']['direct_gradient'],r['secondary']['anchored_gradient']) for r in init),default=None),
  ordinary_direct_guard_flags=sum(not r[t]['ordinary_direct_objective_guard'] for r in init for t in ['primary','secondary']),
  independent_arithmetic_failures=sum(not r[t]['qualification']['independent_objective_arithmetic'] for r in init for t in ['primary','secondary']),
  primary_stationarity_pass=sum(r['primary']['direct_gradient']<=r['primary']['gtol'] and r['primary']['anchored_gradient']<=r['primary']['gtol'] for r in init),
  secondary_stationarity_pass=sum(r['secondary']['direct_gradient']<=r['secondary']['gtol'] and r['secondary']['anchored_gradient']<=r['secondary']['gtol'] for r in init),
  max_tolerance_gap=max((r['tolerance_pair_field_gap'] for r in init),default=None),
  max_original_compiled_gap=max((r['original_compiled_initial_field_gap'] for r in init),default=None),
  max_original_host_gap=max((r[t]['old_new_initial_field_gap'] for r in init for t in ['primary','secondary']),default=None))
 control_summary={'comparisons':len(controls),'all_time_pass':bool(controls) and all(x['timing_pass'] for x in controls),'all_error_pass':bool(controls) and all(x['error_pass'] for x in controls),
  'max_absolute_error_difference':max((x['max_absolute_error_difference'] for x in controls),default=None),'time_ratio_min':min((x['time_ratio'] for x in controls),default=None),'time_ratio_max':max((x['time_ratio'] for x in controls),default=None)}
 total=sum(a['allocated_gpu_seconds'] for r in runs.values() for a in r['accounting'])
 integrity=read(O/'COSTHO-integrity.json',{})
 agg=dict(status='final' if h.get('completed') and all(r['accounting'] for r in runs.values()) and integrity.get('passed') else 'provisional; incomplete',
  allocated_gpu_seconds=total,allocated_gpu_hours=total/3600,runs=runs,controls=controls,control_summary=control_summary,initializer_checks=audits,numerical_failures=failed,numerical_summary=numerical_summary)
 agg['integrity']=integrity
 agg['comparison_summary']={kind:{'comparisons':sum(len(g) for g in h.get(kind,{}).values()),
   **{flag:sum(bool(e.get(flag)) for groups in h.get(kind,{}).values() for e in groups.values())
      for flag in ['numerical_pass','accuracy_eligible','all_drift_gates_pass','qualified','qualified_fixed_threshold']}}
   for kind in ['comparisons','descriptive_comparisons']}
 agg['cleanup']=read(O/'COSTHO-cleanup.json',{})
 confirmation=h.get('result',{}).get('confirmation',{})
 agg['completed_methods']={family:{'complete':sum(s['complete'] for s in confirmation.values() if s['family']==family),
  'total':sum(s['family']==family for s in confirmation.values())} for family in ['target','classical','pod']}
 (O/'COSTHO-aggregates.json').write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n')
 manifests={str(p.relative_to(L)):read(p) for p in (L/'runs').glob('costho-*/output/deployed_assets/**/MANIFEST.json')}
 (O/'COSTHO-array-manifest.json').write_text(json.dumps(manifests,indent=2)+'\n')
 def f(x):return '—' if x is None else f'{x:.6g}'
 def pct(x):return f(None if x is None else 100*x)
 lines=['# COSTHO: complete-query cost on held-out Navier–Stokes cases','',f"Status: {agg['status']}. This report measures the frozen corrected fit inside the paper’s complete host-to-host query.",'',
 '## Scope','',
 f"Registered held-out cohort: original family, seed {read(L/'configs/costho-heldout.json')['eval_seed']}, {len(read(L/'configs/costho-heldout.json')['case_ids'])} cases, output mesh ${read(L/'configs/costho-heldout.json')['n']}^3$.",'',
 'Warm times include input transfer, frame, projection or fit, evolution, six reconstructed fields, output transfer and diagnostics. The corrected fit API, including its original-fit controls and arithmetic audits, runs anew inside every timed head query. Assembly and compilation are offline. Errors use the same-mesh discrete reference and exclude the initial output from the main metric. All current speed ratios compare methods within one allocation. Historical times are used only for reproduction diagnostics.','',
 'The [protocol](../COSTHO-PROTOCOL.md) freezes primary comparator choices on corrected-fit development cases. The held-out run tests those choices and their development error ceilings. A separate descriptive table finds matches on the published held-out cohort using the predeclared rule and independent confirmation repetitions; every candidate is confirmed, and these secondary choices do not imply development-to-held-out transfer.','',
 '## Runs and integrity','',
 '| Run | Job | GPU | State | Allocated GPU-seconds | GPU preflight | Normal exit |','|---|---|---|---|---:|---|---|']
 for r in runs.values():
  for a in r['accounting']:lines.append(f"| {r['name']} | {a['JobIDRaw']} | {r['provenance'].get('gpu','unknown').split(',')[0]} | {a['State']} | {a['allocated_gpu_seconds']} | {r['gpu_preflight']} | {r['run_exit']} |")
 lines+=['',f"Total allocated GPU time: {total} seconds ({f(total/3600)} hours).",'',
 f"Independent CPU evidence replay passed: {bool(integrity.get('passed'))}. Raw invocations checked: {integrity.get('raw_invocations','pending')}; retained initializer audit files checked: {integrity.get('retained_initializer_files','pending')}. No timing repetition is discarded.",'',
 f"Cluster namespace removed after checksum-verified pulls: {agg['cleanup'].get('namespace_removed','pending')}; COSTHO jobs still queued or running: {len(agg['cleanup']['queued_jobs']) if 'queued_jobs' in agg['cleanup'] else 'pending'}.",'',
 '## Comparison outcomes','',
 '| Comparison set | Total | Numerical pass | Accuracy match | Timing stability pass | Qualified match | Fixed-ceiling contract passes |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for kind,q in agg['comparison_summary'].items():
  lines.append(f"| {kind} | {q['comparisons']} | {q['numerical_pass']} | {q['accuracy_eligible']} | {q['all_drift_gates_pass']} | {q['qualified']} | {q['qualified_fixed_threshold']} |")
 lines+=['', 'All-case numerical completion: '+ '; '.join(f"{family} {q['complete']}/{q['total']}" for family,q in agg['completed_methods'].items())+'.','',
  'Fully qualified development-frozen comparisons:','']
 for n,groups in h.get('comparisons',{}).items():
  for group,e in groups.items():
   if e['qualified']:lines.append(f"- `{n}` versus `{e['comparator']}` ({group}): comparator/target time ratio {f(e['observed_ratio'])}.")
 failed_timing_targets=[]
 for n,groups in h.get('comparisons',{}).items():
  entries=[e for e in groups.values() if 'comparator' in e]
  if any(e[key].get(n) is None or e[key][n]>h['config']['drift_gate_ratio'] for e in entries for key in ['within_confirmation_drift','sentinel_start_end_drift','selection_confirmation_drift']):failed_timing_targets.append(n)
 if failed_timing_targets:lines+=['', 'Targets failing their own timing-stability gate: '+', '.join(f'`{n}`' for n in failed_timing_targets)+'. Their reported medians and ratios are descriptive; they do not support a qualified timing claim.']
 lines+=['','## Target configurations','',
  '| Target | Representation | Smooth tests before compression | Compressed residual rows | Time step |',
  '|---|---|---:|---:|---:|']
 rule=next((x for x in h.get('offline_setup',[]) if 'M_rule' in x),{})
 for t in h.get('config',{}).get('targets',[]):
  is_rule=t['kind']=='span_c'
  lines.append(f"| {t['name']} | {t['kind']} | {rule.get('M_rule','pending') if is_rule else t['rows']} | {rule.get('compressed_rows','pending') if is_rule else 'uncompressed'} | {f(t['dt'])} |")
 lines+=['',
 '## Held-out targets','',
 '| Target | Median ms | Median error (%) | Largest error (%) | Largest initial error (%) | Failed timed calls | Outliers | Complete numerical pass |',
 '|---|---:|---:|---:|---:|---:|---:|---|']
 for t in h.get('config',{}).get('targets',[]):
  n=t['name'];d=h.get('observed',{}).get(n)
  if d:lines.append(f"| {n} | {f(d['median_ms'])} | {pct(d['median_error'])} | {pct(d['worst_error'])} | {pct(d['worst_initial_error'])} | {d['failures']} | {d['outliers']} | {d['complete']} |")
 lines+=['','Finite failed invocations retain descriptive errors and times. Their values do not support a qualified claim.']
 for kind,title in [('comparisons','Primary comparators frozen on development'),('descriptive_comparisons','Secondary descriptive matches on held-out cases')]:
  lines+=['',f'## {title}','',
   '| Target | Group | Comparator | Median ms | Median / largest error (%) | Observed ratio | Paired ratio range | Target faster cases | Numerical pass | Accuracy match | Drift pass | Qualified match |',
   '|---|---|---|---:|---|---:|---|---:|---|---|---|---|']
  for n,groups in h.get(kind,{}).items():
   for g,e in groups.items():
    c=e.get('comparator');d=h.get('observed',{}).get(c,{})
    lines.append(f"| {n} | {g} | {c or 'none eligible'} | {f(d.get('median_ms'))} | {pct(d.get('median_error'))} / {pct(d.get('worst_error'))} | {f(e.get('observed_ratio'))} | {f(e.get('paired_ratio_min'))}–{f(e.get('paired_ratio_max'))} | {e.get('target_faster_cases','—')}/{e.get('paired_cases','—')} | {e.get('numerical_pass',False)} | {e.get('accuracy_eligible',False)} | {e.get('all_drift_gates_pass',False)} | {e['qualified']} |")
 lines+=['','## Timing stability of compared methods','',
  '| Method | Largest within-confirmation half ratio | Before/after sentinel ratio | Selection/confirmation ratio |',
  '|---|---:|---:|---:|']
 drift={}
 for kind in ['comparisons','descriptive_comparisons']:
  for groups in h.get(kind,{}).values():
   for e in groups.values():
    for arm in e.get('within_confirmation_drift',{}):
     drift[arm]=[e[key][arm] for key in ['within_confirmation_drift','sentinel_start_end_drift','selection_confirmation_drift']]
 for arm,values in sorted(drift.items()):lines.append(f"| {arm} | {' | '.join(f(x) for x in values)} |")
 lines+=['',f"Each timing ratio must be at most {f(h.get('config',{}).get('drift_gate_ratio'))}. A missing value fails qualification."]
 lines+=['','## Fixed development error ceilings','',
  '| Target | Group | Development median / largest error ceiling (%) | Target meets ceiling | Comparator meets ceiling | Numerics, drift and both ceilings pass |',
  '|---|---|---|---|---|---|']
 for n,groups in h.get('comparisons',{}).items():
  th=h.get('config',{}).get('frozen_thresholds',{}).get(n,{})
  for g,e in groups.items():
   flags=e.get('frozen_threshold_eligibility',{});c=e.get('comparator')
   lines.append(f"| {n} | {g} | {pct(th.get('median_case_evolved_max_error'))} / {pct(th.get('worst_evolved_error'))} | {flags.get(n,False)} | {flags.get(c,False)} | {e.get('qualified_fixed_threshold',False)} |")
 lines+=['','The fixed-ceiling contract requires numerical and timing checks plus both methods meeting the development target’s absolute error ceilings. This is a separate test from matching the target’s observed held-out errors.','',
 'Ratios are comparator time divided by target time; above one favors the target. Unqualified ratios are descriptive only. Per-case ratio ranges and all drift values are retained in the aggregates.','',
 '## Initial-fit checks','',f"Passed case–head-setting pairs: {audits['passed']}/{audits['pairs']}. Ordinary and anchored stationarity pass for {audits['primary_stationarity_pass']} pairs at primary tolerance {f(h.get('config',{}).get('rom',{}).get('fit_gtol'))} and {audits['secondary_stationarity_pass']} pairs at secondary tolerance {f(h.get('config',{}).get('fit_check_gtol'))}.",'',
 f"Largest ordinary/anchored normalized gradients: primary {f(audits['max_primary_gradient'])}, secondary {f(audits['max_secondary_gradient'])}. Ordinary direct-objective guard flags: {audits['ordinary_direct_guard_flags']}; independent higher-precision objective-audit failures: {audits['independent_arithmetic_failures']}. The ordinary guard is retained as a cancellation diagnostic; qualification follows the frozen API’s independent audit.",'',
 f"Largest normalized initial-field gaps: between tolerances {f(audits['max_tolerance_gap'])}; versus the original compiled query {f(audits['max_original_compiled_gap'])}; versus the original host fit {f(audits['max_original_host_gap'])}.",'',
 '## Original-fit development controls','',
 '| Historical run | Subject | Cases | Current block | Current ms | Historical subset ms | Time ratio | Max error difference | Time pass | Error pass |',
 '|---|---|---:|---|---:|---:|---:|---:|---|---|']
 for c in controls:lines.append(f"| {c['historical']} | {c['subject']} | {c['cases']} | {c['block']} | {f(c['current_ms'])} | {f(c['historical_ms'])} | {f(c['time_ratio'])} | {f(c['max_absolute_error_difference'])} | {c['timing_pass']} | {c['error_pass']} |")
 parity=[x for x in ctrl.get('parity',[]) if 'pinned_reference' in x]
 lines+=['',f"Stored-state field parity: {sum(x['passed'] for x in parity)}/{len(parity)} control records passed.",'',
 '## Failures, retractions and limits','',f"Held-out pre-timing method/case numerical failures: {len(failed)}. Detailed failed checks and raw invocations are retained."]
 lines+=['','| Method with failed checks | Cases | Passed | Primary solver failures | Initial-fit failures | Tighter-trajectory failures | Reference or nonfinite-field failures |',
  '|---|---:|---:|---:|---:|---:|---:|']
 for name,q in numerical_summary.items():
  if q['passed']<q['cases']:lines.append(f"| {name} | {q['cases']} | {q['passed']} | {q['primary_solver_failures']} | {q['initializer_failures']} | {q['solver_refinement_failures']} | {q['reference_or_nonfinite_failures']} |")
 lines+=['','Failure categories can overlap on a case. The reference column also rejects nonfinite physical errors.','']
 for r in runs.values():
  if not r['completed'] or r['log_issues']:lines.append(f"- {r['name']}: completion={r['completed']}; log issues={r['log_issues']}.")
 lines+=['','The initial smoke attempts failed at an offline import collision, which was fixed before the passing smoke. Some detailed smoke initializer files were overwritten because decimal time-step labels were interpreted as filename suffixes. Compact checks and timed records survived; unique audit naming was fixed and enumerated before real runs. No held-out results were used to choose these repairs.']
 for r in runs.values():
  for a in r['accounting']:
   if a.get('accounting_note'):lines+=['',a['accounting_note']]
 lines+=['','Historical claims remain unchanged. These are costs of the existing audited, host-orchestrated fit API; no optimized compiled anchored initializer is measured. This finite ladder and published cohort do not establish continuum accuracy, accuracy between requested outputs, or optimality outside the registered methods. Cold activation/compilation records are retained separately; their runtime was already initialized.','',
 '## All candidate observations','',
 '| Subject | Block | Cases | Median ms | Median error (%) | Largest error (%) | Failed calls | Outliers |',
 '|---|---|---:|---:|---:|---:|---:|---:|']
 for n,d in h.get('observed',{}).items():lines.append(f"| {n} | {d['block']} | {d['case_count']} | {f(d['median_ms'])} | {pct(d['median_error'])} | {pct(d['worst_error'])} | {d['failures']} | {d['outliers']} |")
 lines+=['','## Cold deployment','',
 '| Method | First-call seconds | Status |','|---|---:|---|']
 for row in h.get('cold',[]):lines.append(f"| {row['subject']} | {f(row.get('elapsed_ms',0)/1000)} | {row['status']} |")
 lines+=['','Activation, compilation and first query in an already initialized runtime; one invocation per method, warm operating-system caches.','',
 '## Glossary','',
 '- **Complete query / ms:** milliseconds from the host input through all returned fields and solver diagnostics.',
 '- **Head / learned head:** a trained nonlinear map from a small code to bank coefficients; the starting code is fitted for each call.',
 '- **POD:** a basis derived from training snapshots. Its head has the same architecture with separately trained weights.',
 '- **Span / rank / bank:** linear combinations of the indicated number of stored basis functions. `span_rule_c` chooses smooth tests using the bank-energy rule and compresses the residual offline.',
 '- **Target names:** `learned_head` without a suffix uses the finest time step among the three learned targets; the configuration table gives every setting. `learned_span64` uses the full learned bank with the original test set. `span_c` is `span_rule_c` with its bank-energy test selection and offline residual compression.',
 '- **Compressed residual rows:** equations retained by the offline singular-value decomposition of the weak residual operator; uncompressed targets retain their original scalar test equations.',
 '- **M / time step / weak residual:** scalar smooth-test count; time between evolution steps; and equation error projected onto smooth tests.',
 '- **Classical / mesh / CNAB2 / RK4:** full-order spectral solver; points in each spatial direction; second-order Crank–Nicolson/Adams–Bashforth; fourth-order Runge–Kutta.',
 '- **Held-out / development:** the published evaluation cohort and the cases allowed for implementation choices and reproduction checks.',
 '- **p04 / c6:** the historical original-fit development cost campaigns; c6 adds the span with the bank-energy test rule.',
 '- **Median / largest / initial error:** middle or largest casewise maximum error at evolved output times, or error at the starting output; percentages are normalized by the original initial-field norm.',
 '- **Selection / confirmation / sentinel / block:** repetitions used to choose comparators; fresh reported repetitions; before/after timing checks; and a group of repetitions.',
 '- **Fixed development ceiling:** the corrected-fit development target’s median and largest errors, used to test transfer of an absolute accuracy contract.',
 '- **Matched / eligible / same mesh / any mesh:** median and largest errors no worse than the target with successful cases; the output grid only, or any candidate grid with timed transforms.',
 '- **Stationarity / tolerance / anchored arithmetic:** normalized gradient at the returned fit; its bound; and equivalent arithmetic designed to reduce cancellation.',
 '- **Numerical pass / drift pass / qualified:** solver, equality and reference checks; timing stability checks; and their conjunction with matching.',
 '- **Within-confirmation / sentinel / selection ratio:** the larger reciprocal ratio of timing medians between halves of the confirmation repetitions, before and after the experiment, or between selection and confirmation. All are tested against the registered bound.',
 '- **Ordinary guard / independent arithmetic audit:** an objective check in ordinary arithmetic that can flag cancellation, and a separate higher-precision evaluation used by the frozen fit API to qualify the result.',
 '- **Outliers / failed calls:** repetitions beyond casewise Tukey fences, all retained; invocations that fail explicit output or numerical checks.',
 '- **GPU-seconds / cold / warm:** allocated GPU count times elapsed scheduler seconds; first activation and compilation; and repeated compiled execution.',
 '- **SHA256 / manifest:** a content checksum and the list of checksums for retained or regenerable files.','']
 (O/'COSTHO.md').write_text('\n'.join(lines));print(json.dumps(dict(status=agg['status'],allocated_gpu_seconds=total,runs=list(runs),initializer_checks=audits)))
if __name__=='__main__':main()
