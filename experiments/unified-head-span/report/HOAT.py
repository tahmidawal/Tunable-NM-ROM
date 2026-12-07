"""Generate the HOAT report and machine-readable aggregates; no hand-entered results."""
from pathlib import Path
import hashlib,json,math,re
import numpy as np
from hoat_plan import collect_models
LANE=Path(__file__).resolve().parents[1]; RUNS=LANE/'runs'; OUT=LANE/'report'
TABLE={'r64_head','r96_head','r128_head','r128_head_fast','r192_head','r192_head_fast'}

def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rng(xs):
 xs=[float(x) for x in xs if x is not None and math.isfinite(x)]
 return dict(min=min(xs),max=max(xs),count=len(xs)) if xs else None

def fmt(x,d=3):return '—' if x is None or not math.isfinite(x) else f'{x:.{d}f}'
def sci(x):
 if x is None or not math.isfinite(x):return '—'
 if x==0:return '0'
 mantissa,exponent=f'{x:.6e}'.split('e')
 return f'${mantissa}\\times10^{{{int(exponent)}}}$'
def rangefmt(r):return 'unavailable' if not r else f'{r["min"]:.3f}–{r["max"]:.3f}× ({r["count"]} rows)'
def widthfmt(r,kind):
 value=rangefmt(r[kind])
 return value+(f'; {r["unqualified_count"]} unqualified rows' if r['unqualified_count'] else '')

def main():
 docs={p.parent.parent.name:read(p) for p in sorted(RUNS.glob('hoat-*/output/summary.json'))}
 complete={k:v for k,v in docs.items() if v.get('complete') and not v['config'].get('smoke')}
 meta={k:dict(job_id=v.get('job_id'),gpu=v.get('gpu'),source_commit=v.get('source_commit'),mode=v['config']['mode'],complete=v.get('complete',False)) for k,v in docs.items()}
 source_hashes={str(p.relative_to(LANE)):digest(p) for p in sorted(RUNS.glob('hoat-*/output/summary.json'))}
 reference_manifest=RUNS/'hoat-references/REFERENCE-MANIFEST.json'
 reference_manifest_sha256=digest(reference_manifest) if reference_manifest.exists() else None
 if reference_manifest.exists():source_hashes[str(reference_manifest.relative_to(LANE))]=reference_manifest_sha256
 for p in (LANE/'hard/hoat-inputs').glob('*AUDIT.json'):
  source_hashes[str(p.relative_to(LANE))]=digest(p)
 integrity={}; host_affinity_warnings=[]
 for name,v in docs.items():
  folder=RUNS/name; log=(folder/'job.log').read_text() if (folder/'job.log').exists() else ''
  for line in log.splitlines():
   if 'hwloc_set_cpubind() failed' in line:
    host_affinity_warnings.append(dict(run=name,job_id=v.get('job_id'),message=line))
  checks=dict(source_commit=v.get('source_commit')==(folder/'COMMIT.txt').read_text().strip(),
   job_id=str(v.get('job_id'))==(folder/'JOB_ID.txt').read_text().strip(),
   gpu_preflight='jax_backend=gpu' in log,precision=v.get('precision')=='float64',
   matmul_precision=v.get('matmul_precision')=='highest',backend=v.get('backend')=='gpu',
   permitted_gpu=any(kind in v.get('gpu','').split(',')[0] for kind in ('A100','H100','H200')))
  if v['config']['mode'] not in ('references','smoke') and not v['config'].get('smoke'):
   checks['reference_manifest']=reference_manifest_sha256 is not None and v.get('reference_manifest_sha256')==reference_manifest_sha256
  if v.get('complete'):
   checks['normal_exit']='RUN_EXIT=0' in log
   checks['no_resource_or_constant_warning']=not bool(re.search(r'large.?constant|closed.over.constants|RESOURCE_EXHAUSTED|OUT_OF_MEMORY|out of memory|No space left|Disk quota exceeded',log,re.I))
  integrity[name]=dict(checks=checks,passed=all(checks.values()))
 complete_integrity_passed=all(integrity[name]['passed'] for name in complete)
 original=[read(LANE/'hard/hoat-inputs'/f'{x}.json') for x in ('fresh_s0b','fresh_s1b','fresh_s2')]
 ladder={key:row for v in complete.values() if v['config']['mode']=='ladder' for key,row in v['ladder'].items()}
 models=collect_models(docs)
 time_items=[(name,v) for name,v in complete.items() if v['config']['mode']=='timing']
 times=[v for name,v in time_items]
 disposition_path=RUNS/'hoat-timing-disposition.json'
 dispositions=read(disposition_path) if disposition_path.exists() else {}
 if dispositions:source_hashes[str(disposition_path.relative_to(LANE))]=digest(disposition_path)
 for name,d in dispositions.items():
  old=complete[name]; newcfg=read(LANE/'configs'/f'{d["replacement_run"]}.json')
  assert not old['gate_passed'] and len(old['attempts'])==3,name
  expected={k:v for k,v in old['config'].items() if k!='technical_replacement_for'}
  assert {k:v for k,v in newcfg.items() if k!='technical_replacement_for'}==expected
  assert newcfg['technical_replacement_for']==name
 active_times=[v for name,v in time_items if name not in dispositions]
 timing_controls=[]
 for name,v in time_items:
  final=v['attempts'][-1]
  checks=[check for case in final['checks'].values() for check in case.values()]
  attempts_detail=[]
  for i,t in enumerate(v['attempts']):
   rejected=[dict(case=int(c),callable=k,inside_before=g['ratio'],end_before=g['end_ratio'])
             for c,cc in t['sentinels'].items() for k,g in cc.items() if not g['passed']]
   attempts_detail.append(dict(attempt=i+1,cases=len(t['cases']),gate_passed=t['gate_passed'],
     agreement_passed=t['agreement_passed'],failed_stability_checks=rejected))
  timing_controls.append(dict(run=name,superseded_by=dispositions.get(name,{}).get('replacement_run'),job_id=v['job_id'],mesh=v['config']['mesh'],intervals=v['config']['intervals'],
   group=v['config'].get('timing_group','all'),attempts=len(v['attempts']),callables=len(v['pooled']),
   attempts_detail=attempts_detail,
   samples_per_callable=sorted({p['n'] for p in v['pooled'].values()}),
   gate_passed=v['gate_passed'],agreement_passed=v['agreement_passed'],
   same_job_error_gap_max=max(c['gap'] for c in checks)))
 timed_arms={}; retired_arms={}
 for name,v in time_items:
  for arm in v['config']['arms']:
   key=(v['config']['mesh'],v['config']['intervals'],arm)
   if name in dispositions:
    retired_arms.setdefault(key,[]).append((name,v));continue
   assert key not in timed_arms,f'overlapping completed timing arms: {key}'
   timed_arms[key]=v
 records=[]; superseded_records=[]; controls=[]; failures=[]
 def measured_row(seed,n,arm,b,tim,stat):
  cfg=tim['config']; key=f'{seed}|{arm}|{stat}'; target=cfg['targets'][key]
  candidates=target['shortlist']; pool=tim['pooled']
  best=min(candidates,key=lambda k:pool['SOLVE|'+k]['median_ms']) if candidates else None
  rms=pool[arm]['median_ms']; fms=pool['SOLVE|'+best]['median_ms'] if best else None
  final=tim['attempts'][-1]
  per_case=[float(np.median(cc['SOLVE|'+best]))/float(np.median(cc[arm])) for cc in final['cases'].values()] if best else []
  return dict(seed=seed,timing_model_seed=0,mesh=n,arm=arm,table_row=arm in TABLE,intervals=b,dt=.2/b,stat=stat,
    error=target['target'],head_ms=rms,solver_ms=fms,speedup=fms/rms if best else None,matched=best,
    matched_solver_stats=ladder[best]['stats'][str(n)][str(b)] if best else None,
    eligible_count=target['eligible_count'],shortlist=candidates,gate_passed=tim['gate_passed'],agreement_passed=tim['agreement_passed'],
    run_integrity_passed=complete_integrity_passed,
    qualified=bool(best and tim['gate_passed'] and tim['agreement_passed'] and complete_integrity_passed),per_case_speedups=per_case,timing_job=tim['job_id'])
 for (seed,n),model in sorted(models.items()):
  for arm,row in model['arms'].items():
   pub=original[seed]['meshes'][str(n)]['arms'][arm]
   controls.append(dict(seed=seed,mesh=n,arm=arm,published_worst=pub['stats']['evolved_worst'],current_worst=row['stats']['5']['worst'],
       error_gap=row['published_error_gap_max'],passed=row['published_error_gap_max']<=1e-7,
       published_speedup=pub['any_mesh_solve']['ratio'] if pub.get('any_mesh_solve') else None,
       published_gate=original[seed]['meshes'][str(n)]['timing']['gate_passed']))
   for b in (5,row['intervals']):
    if (n,b,arm) in timed_arms:
     records += [measured_row(seed,n,arm,b,timed_arms[n,b,arm],stat) for stat in ('worst','median')]
    for name,tim in retired_arms.get((n,b,arm),[]):
     superseded_records += [measured_row(seed,n,arm,b,tim,stat)|dict(run=name,superseded_by=dispositions[name]['replacement_run']) for stat in ('worst','median')]
 for name,v in docs.items():
  if not integrity[name]['passed']:failures.append(f'{name}: run provenance or precision integrity check failed')
  if not v.get('complete'):failures.append(f'{name}: incomplete driver output')
  if v['config']['mode']=='timing' and v.get('complete'):
   if not v['gate_passed']:failures.append(f'{name}: timing stability gate failed after all retained attempts')
   if not v['agreement_passed']:failures.append(f'{name}: timed output agreement failed')
 for p in sorted(RUNS.glob('hoat-*/failure.json')):
  failures.append(f'{p.parent.name}: {read(p)["cause"]}')
 references=[v for v in complete.values() if v['config']['mode']=='references']
 refgap=max((v['reproduction_gap_max'] for v in references),default=None)
 oldrows={}
 for f in ('fomF_0','fomF_64'):
  for row in read(LANE/'hard/hoat-inputs'/f'{f}.json')['rows']:
   key=f'{row["scheme"]}|{row["n"]}|{row["steps"]}'
   oldrows.setdefault(key,{str(n):[] for n in (64,96,128)})
   for n in (64,96,128):oldrows[key][str(n)]+=row['stats'][str(n)]['per_case_worst']
 laddercontrols=[]
 for key,row in ladder.items():
  for n in (64,96,128):
   old=np.asarray(oldrows[key][str(n)]); new=np.asarray(row['stats'][str(n)]['5']['per_case_worst'])
   finite=np.isfinite(old)&np.isfinite(new); stable=finite&(old<=1)&(new<=1)
   laddercontrols.append(dict(key=key,mesh=n,finite_mask_equal=bool(np.array_equal(np.isfinite(old),np.isfinite(new))),
      stable_gap_max=float(np.max(np.abs(old[stable]-new[stable]))) if stable.any() else None,
      stable_cases=int(stable.sum()),current_nonfinite=int((~np.isfinite(new)).sum())))
 calibrations=[v for v in complete.values() if v['config']['mode']=='preliminary']
 calibration_controls=[]
 for cal in calibrations:
  b=cal['config']['intervals']
  for key,v in cal['preliminary'].items():
   if key not in ladder:continue
   ac=ladder[key]
   for n in (64,96,128):
    ss=ac['stats'][str(n)][str(b)]; stable=ss['nonfinite_cases']==0 and ss['worst']<=1
    if not stable:continue
    gap=max(float(np.max(np.abs(np.asarray(e)-np.asarray(ac['errors'][str(n)][int(c)])[::ac['intervals']//b]))) for c,e in v['errors'][str(n)].items())
    calibration_controls.append(dict(job_id=cal['job_id'],intervals=b,key=key,mesh=n,gap=gap,passed=gap<=1e-7))
 if any(not v['passed'] for v in calibration_controls):failures.append('dense-grid calibration: eligible timed-output accuracy disagreement')
 ranges={}
 for scope in ('table','all_requested'):
  for b in (5,10,20):
   for stat in ('worst','median'):
    rr=[r for r in records if (scope!='table' or r['table_row']) and r['intervals']==b and r['stat']==stat]
    ranges[f'{scope}_b{b}_{stat}']=dict(qualified=rng(r['speedup'] for r in rr if r['qualified']),all_measured=rng(r['speedup'] for r in rr),unqualified_count=sum(not r['qualified'] for r in rr))
 width_ranges={}
 for scope in ('table','all_requested'):
  for widths in ('width64','without_width64','all_widths'):
   for b in (5,10,20):
    for stat in ('worst','median'):
     rr=[r for r in records if (scope!='table' or r['table_row']) and r['intervals']==b and r['stat']==stat
         and (widths=='all_widths' or (r['arm'].startswith('r64_'))==(widths=='width64'))]
     width_ranges[f'{scope}_{widths}_b{b}_{stat}']=dict(qualified=rng(r['speedup'] for r in rr if r['qualified']),
       all_measured=rng(r['speedup'] for r in rr),unqualified_count=sum(not r['qualified'] for r in rr),
       qualified_below_one=sum(r['qualified'] and r['speedup']<1 for r in rr))
 control_index={(r['seed'],r['mesh'],r['arm']):r for r in records if r['intervals']==5 and r['stat']=='worst'}
 mesh_ranges={}
 for n in (64,96,128):
  for b in (5,10,20):
   for stat in ('worst','median'):
    mesh_ranges[f'n{n}_b{b}_{stat}']=rng(r['speedup'] for r in records if r['mesh']==n and r['intervals']==b and r['stat']==stat and r['qualified'])
 control_speedups=[]
 for c in controls:
  r=control_index.get((c['seed'],c['mesh'],c['arm'])); published=c['published_speedup']
  if not r or r['speedup'] is None or not published:continue
  ratio=r['speedup']/published
  control_speedups.append(dict(seed=c['seed'],mesh=c['mesh'],arm=c['arm'],table_row=c['arm'] in TABLE,
   current_speedup=r['speedup'],published_speedup=published,current_over_published=ratio,
   percentage_change=100*(ratio-1),qualified=r['qualified'],published_gate=c['published_gate']))
 control_speedup_summary={}
 for label,seeds in (('seed0_table',(0,)),('paper_seeds_table',(0,2))):
  selected=[v for v in control_speedups if v['table_row'] and v['seed'] in seeds and v['qualified'] and v['published_gate']]
  ratios=[v['current_over_published'] for v in selected]; rr=rng(ratios)
  control_speedup_summary[label]=(rr|dict(median=float(np.median(ratios)),percentage_change_min=100*(rr['min']-1),percentage_change_max=100*(rr['max']-1))) if rr else None
 published_table_range=rng(v['published_speedup'] for v in control_speedups if v['table_row'] and v['seed'] in (0,2) and v['published_gate'])
 accounting=read(RUNS/'hoat-accounting.json') if (RUNS/'hoat-accounting.json').exists() else {}
 storage=read(RUNS/'hoat-storage.json') if (RUNS/'hoat-storage.json').exists() else None
 if storage:source_hashes[str((RUNS/'hoat-storage.json').relative_to(LANE))]=digest(RUNS/'hoat-storage.json')
 for r in accounting.get('jobs',[]):
  if r['state'] not in ('COMPLETED','PENDING','RUNNING','CONFIGURING','COMPLETING'):failures.append(f'{r["run"]}: scheduler {r["state"]}')
 expected_heads=sum(sum(v['kind']=='head' for v in read(LANE/'hard/ns3d-hard/frozen_rank'/f'frozen_{n}.json')['arms'].values()) for n in (64,96,128))*3
 measured_heads=sum(len(v['arms']) for v in models.values())
 accuracy_overview=[]
 for b in (5,20,10):
  ss=[v['stats'][str(b)] for panel in models.values() for v in panel['arms'].values() if b==5 or v['intervals']==b]
  accuracy_overview.append(dict(intervals=b,head_settings=len(ss),median_error_range=rng(v['median'] for v in ss),
   worst_error_range=rng(v['worst'] for v in ss),nonfinite_case_arm_pairs=sum(v['nonfinite_cases'] for v in ss),
   above_one_case_arm_pairs=sum(v['above_one_cases'] for v in ss)))
 ladder_stability=[]
 for n in (64,96,128):
  for b in (5,20,10):
   ss=[v['stats'][str(n)][str(b)] for v in ladder.values() if v['intervals']%b==0]
   ladder_stability.append(dict(mesh=n,intervals=b,compatible_configurations=len(ss),
    stable_configurations=sum(v['nonfinite_cases']==0 and v['worst']<=1 for v in ss),
    nonfinite_configurations=sum(v['nonfinite_cases']>0 for v in ss),
    finite_above_one_configurations=sum(v['nonfinite_cases']==0 and v['worst']>1 for v in ss)))
 missing_heads=[]
 missing_timed_arm_grids=[]
 for n in (64,96,128):
  frozen=read(LANE/'hard/ns3d-hard/frozen_rank'/f'frozen_{n}.json')['arms']
  expected={k for k,v in frozen.items() if v['kind']=='head'}
  for name in sorted(expected):
   for b in (5,math.gcd(frozen[name]['steps'],20)):
    if (n,b,name) not in timed_arms:missing_timed_arm_grids.append(dict(mesh=n,arm=name,intervals=b))
  for seed in (0,1,2):
   for name in sorted(expected-models.get((seed,n),{}).get('arms',{}).keys()):
    missing_heads.append(dict(seed=seed,mesh=n,arm=name))
 completed=len(models)==9 and measured_heads==expected_heads and len(records)==4*expected_heads and len(ladder)==450 and len(references)==1
 agg=dict(status='complete' if completed else 'provisional/incomplete',qualification=dict(qualified_rows=sum(r['qualified'] for r in records),unqualified_rows=sum(not r['qualified'] for r in records)),records=records,superseded_records=superseded_records,timing_dispositions=dispositions,ranges=ranges,width_ranges=width_ranges,mesh_ranges=mesh_ranges,controls=controls,control_speedups=control_speedups,control_speedup_summary=control_speedup_summary,published_table_range=published_table_range,ladder_controls=laddercontrols,calibration_controls=calibration_controls,timing_controls=timing_controls,
    calibration_jobs=[dict(job_id=v['job_id'],gpu=v['gpu'],intervals=v['config']['intervals'],configurations=len(v['preliminary'])) for v in calibrations],run_integrity=integrity,
    input_audit=read(LANE/'hard/hoat-inputs/MODEL-COHORT-AUDIT.json'),parent_input_audit=read(LANE/'hard/hoat-inputs/PARENT-MODEL-AUDIT.json') if (LANE/'hard/hoat-inputs/PARENT-MODEL-AUDIT.json').exists() else None,
    reproduction_gap_max=refgap,published_error_gap_max=max((v['error_gap'] for v in controls),default=None),
    published_errors_reproduced=bool(controls) and all(v['passed'] for v in controls),failures=failures,host_affinity_warnings=host_affinity_warnings,accounting=accounting,storage=storage,jobs=meta,
    accuracy_overview=accuracy_overview,ladder_stability=ladder_stability,
    model_outliers=[dict(seed=s,mesh=n,arm=k,stats=v['stats']) for (s,n),mo in models.items() for k,v in mo['arms'].items()],
    coverage=dict(models=len(models),head_settings=measured_heads,expected_head_settings=expected_heads,timing_blocks=len(times),active_timing_blocks=len(active_times),superseded_timing_blocks=len(dispositions),timed_arm_grids=len(timed_arms),expected_timed_arm_grids=2*expected_heads//3,matched_rows=len(records),expected_matched_rows=4*expected_heads,ladder_configurations=len(ladder),references=len(references),dense_calibration_jobs=len(calibrations)),missing_head_settings=missing_heads,missing_timed_arm_grids=missing_timed_arm_grids,source_sha256=source_hashes)
 (OUT/'HOAT-aggregates.json').write_text(json.dumps(agg,indent=2)+'\n')
 lines=['# HOAT: held-out harder-family Navier–Stokes speed at dense times','',
   f'Status: **{agg["status"]}**. This report compares the frozen heads with accuracy-matched classical solvers on the published held-out cohort; every result below is generated from retained run JSONs.','',
   '## Results','',
   'Qualified ranges use only timing blocks passing the registered stability and output-agreement checks. Every-0.02 and every-0.01 rows are separate; these sample the trajectory and do not bound its continuous-time error.','',
   '| Scope | Error statistic | Output times | Every 0.01 | Every 0.02 |','|---|---|---|---|---|']
 if not completed:
  pending=[f'**Incomplete scope:** {len(missing_heads)} head-accuracy settings and {len(missing_timed_arm_grids)} head/grid timing combinations remain unmeasured. The full request requires {expected_heads} head settings and {4*expected_heads} matched-statistic rows; {len(records)} rows are currently available.','']
  if missing_heads:
   pending += ['| Missing model seed | Evaluation mesh | Missing head settings |','|---:|---:|---|']
   for seed,n in sorted({(v['seed'],v['mesh']) for v in missing_heads}):
    names=[v['arm'] for v in missing_heads if v['seed']==seed and v['mesh']==n]
    pending.append(f'| {seed} | {n} | '+', '.join(names)+' |')
   pending += ['']
  parent_allowed=all(read(LANE/'configs'/f'hoat-rom-s0-n{n}-parent.json').get('allow_parent_models') is True for n in (64,96,128))
  if not parent_allowed:
   pending += ['Read-only authorization is still pending for the original seed-0 width-64 models: `/cluster/tufts/paralab/tawal01/rebuttal-ns3d-hard/bankB` and `romdevB_64`, `romdevB_96`, `romdevB_128` under that same parent namespace. These inputs have not been read by HOAT. The missing seed-0 heads also block width-64 timing for the other error seeds, because every timing block must use the seed-0 model.','']
  lines[4:4]=pending
 elif agg['qualification']['unqualified_rows']:
  lines[4:4]=[f'**Measurement coverage is complete, but {agg["qualification"]["unqualified_rows"]} matched-statistic rows failed timing qualification.** Qualified ranges exclude those rows; all-measured ranges and rejected timing attempts are retained below.','']
 for scope in ('table','all_requested'):
  for stat in ('worst','median'):
   vals=[]
   for b in (5,20,10):
    rr=ranges[f'{scope}_b{b}_{stat}']; value=rangefmt(rr['qualified'])
    if rr['qualified'] and not completed:value+='; **provisional: scope incomplete**'
    if rr['unqualified_count']:value+=f'; {rr["unqualified_count"]} rows failed qualification'
    vals.append(value)
   lines.append(f'| {scope} | {stat} | '+ ' | '.join(vals)+' |')
 lines += ['', 'All measured ranges over the active timing panels are retained below, including measurements that failed a registered timing check. Superseded technical runs, if any, are retained separately below. Unqualified rows are descriptive evidence and are not qualified speedup claims.','',
   '| Scope | Error statistic | Grid intervals | All measured speedups | Unqualified rows |',
   '|---|---|---:|---|---:|']
 for scope in ('table','all_requested'):
  for stat in ('worst','median'):
   for b in (5,20,10):
    rr=ranges[f'{scope}_b{b}_{stat}']
    value=rangefmt(rr['all_measured'])
    if rr['all_measured'] and not completed:value+='; **provisional: scope incomplete**'
    lines.append(f'| {scope} | {stat} | {b} | {value} | {rr["unqualified_count"]} |')
 lines += ['', 'The table scope contains the six printed head rows. All requested settings also include fast width 64 and fast width 96. Accuracy comes from each model seed; timing always uses the seed-0 head on the same GPU as its comparator. Published speedup ranges instead used seed-specific timings for the two seeds passing all timing gates.','',
   '## Width breakdown','',
   'The following ranges separate width sixty-four from the larger widths, and give their union. Counts refer to seed–mesh–head rows. '+('**Provisional: measurement coverage is incomplete.**' if not completed else ''),'',
   '| Scope | Width subset | Matching statistic | Output times | Every 0.01 | Every 0.02 |',
   '|---|---|---|---|---|---|']
 for scope in ('table','all_requested'):
  for widths in ('width64','without_width64','all_widths'):
   for stat in ('worst','median'):
    lines.append(f'| {scope} | {widths} | {stat} | '+' | '.join(widthfmt(width_ranges[f'{scope}_{widths}_b{b}_{stat}'],'qualified') for b in (5,20,10))+' |')
 if agg['qualification']['unqualified_rows']:
  lines += ['', 'All-measured width ranges below include the unqualified timing measurements. They document the complete measured scope and are not qualified speedup claims.','',
    '| Scope | Width subset | Matching statistic | Output times | Every 0.01 | Every 0.02 |',
    '|---|---|---|---|---|---|']
  for scope in ('table','all_requested'):
   for widths in ('width64','without_width64','all_widths'):
    for stat in ('worst','median'):
     lines.append(f'| {scope} | {widths} | {stat} | '+' | '.join(widthfmt(width_ranges[f'{scope}_{widths}_b{b}_{stat}'],'all_measured') for b in (5,20,10))+' |')
 lines += ['',
   'The mesh breakdown below uses all requested settings with qualified measurements. '+('These ranges remain **provisional because width-64 timing coverage is incomplete**.' if missing_timed_arm_grids else ''),'',
   '| Mesh | Matching statistic | Output times | Every 0.01 | Every 0.02 |',
   '|---:|---|---|---|---|']
 for n in (64,96,128):
  for stat in ('worst','median'):
   lines.append(f'| {n} | {stat} | '+' | '.join(rangefmt(mesh_ranges[f'n{n}_b{b}_{stat}']) for b in (5,20,10))+' |')
 lines += ['',
   '## Per-setting results','',
   'Speedups below include gate-failed measurements explicitly marked `unqualified`; those do not enter qualified ranges. Error columns are percentages. The dense grid is dictated by the frozen head step count.','',
   '| Mesh | Seed | Head | Dense Δt | Output worst % | Dense worst % | Output worst-match × | Dense worst-match × | Output median-match × | Dense median-match × | Timing qualification |',
   '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
 idx={(r['seed'],r['mesh'],r['arm'],r['intervals'],r['stat']):r for r in records}
 for (seed,n),model in sorted(models.items()):
  for arm,row in model['arms'].items():
   b=row['intervals']; entries=[idx.get((seed,n,arm,bb,st)) for st in ('worst','median') for bb in (5,b)]
   values=[fmt(e['speedup']) if e else 'pending' for e in entries]
   qual='qualified' if all(e and e['qualified'] for e in entries) else 'unqualified/pending'
   lines.append(f'| {n} | {seed} | {arm} | {.2/b:g} | {100*row["stats"]["5"]["worst"]:.4f} | {100*row["stats"][str(b)]["worst"]:.4f} | '+ ' | '.join(values)+f' | {qual} |')
 lines += ['', 'The aggregates file retains each selected solver, target error, eligible count, complete candidate shortlist, per-case ratios and timing job. Raw summaries retain every timing repetition, all timing attempts and each per-time error.','',
   '## Accuracy distributions and exclusions','',
   'Error ranges below span the available head settings. Each median or worst error is computed across cases after taking the maximum over scored evolved times. Nonfinite and above-one counts refer to case–head pairs; an infinite error is counted in both columns. The two dense grids contain different subsets of heads.','',
   '| Grid intervals | Head settings | Median error range % | Worst error range % | Nonfinite pairs | Above-one pairs |',
   '|---:|---:|---|---|---:|---:|']
 def erange(r):return 'unavailable' if not r else f'{100*r["min"]:.4f}–{100*r["max"]:.4f}'
 for r in accuracy_overview:
  lines.append(f'| {r["intervals"]} | {r["head_settings"]} | {erange(r["median_error_range"])} | {erange(r["worst_error_range"])} | {r["nonfinite_case_arm_pairs"]} | {r["above_one_case_arm_pairs"]} |')
 lines += ['', 'Classical configurations excluded by the registered stability filter are retained in the raw results. These exclusions are numerical solver failures, separate from technical job failures.','',
   '| Evaluation mesh | Grid intervals | Compatible configurations | Stable configurations | Nonfinite configurations | Finite but worst error above one |',
   '|---:|---:|---:|---:|---:|---:|']
 for r in ladder_stability:
  lines.append('| '+' | '.join(str(r[k]) for k in ('mesh','intervals','compatible_configurations','stable_configurations','nonfinite_configurations','finite_above_one_configurations'))+' |')
 lines += ['', '## Reproduction controls','',
   f'- Maximum dense-reference reproduction gap: {sci(refgap)} (required below $10^{{-8}}$).',
   f'- Maximum head error-value discrepancy from the published output-time evaluations: {sci(agg["published_error_gap_max"])}. Reproduction check on the {len(controls)} available settings: {agg["published_errors_reproduced"]}.',
   f'- Run provenance, GPU/precision, reference-manifest, normal-exit and warning checks: {sum(v["passed"] for v in integrity.values())} of {len(integrity)} available summaries passed.',
   f'- Completed coverage: {len(models)} seed/mesh model panels, {len(ladder)} classical configurations, {len(times)} timing blocks ({len(active_times)} active and {len(dispositions)} superseded).','',
   '| Mesh | Seed | Head | Published speedup × | Current output speedup × | Current / published | Published timing gate |','|---:|---:|---|---:|---:|---:|---|']
 for c in controls:
  r=idx.get((c['seed'],c['mesh'],c['arm'],5,'worst'));v=r['speedup'] if r else None;p=c['published_speedup']
  lines.append(f'| {c["mesh"]} | {c["seed"]} | {c["arm"]} | {fmt(p)} | {fmt(v)} | {fmt(v/p if v is not None and p else None)} | {c["published_gate"]} |')
 lines += ['', 'The comparison below uses available qualified printed-table rows. Seed 0 is the direct timing control; the paper-seed set additionally includes seed 2, whose new timing uses the seed-0 head as requested. These are descriptive ratios, with no reproduction pass/fail bar for speedup.','',
   '| Control subset | Available rows | Minimum current / published | Median current / published | Maximum current / published |',
   '|---|---:|---:|---:|---:|']
 for label,r in control_speedup_summary.items():
  if r:lines.append(f'| {label} | {r["count"]} | {fmt(r["min"])} | {fmt(r["median"])} | {fmt(r["max"])} |')
 lines += ['',f'Published printed-row worst-matched range from the retained original comparison JSONs: {rangefmt(published_table_range)}. The corresponding current range, including all requested error seeds and using seed-zero timing, is {rangefmt(ranges["table_b5_worst"]["qualified"])}. '+('**Provisional: current scope incomplete.**' if not completed else '')]
 stablegaps=[r['stable_gap_max'] for r in laddercontrols if r['stable_gap_max'] is not None]
 lines += ['',f'Classical output-time control: maximum error-value gap on jointly finite cases with error at most one is {sci(max(stablegaps) if stablegaps else None)}. Unstable/nonfinite configurations are retained in the aggregates rather than treated as matching candidates.','',
   f'Dense calibration control: {len(calibrations)} complete allocations; {sum(v["passed"] for v in calibration_controls)} of {len(calibration_controls)} stable configuration/evaluation-mesh checks passed. Maximum timed-output error-value discrepancy is {sci(max((v["gap"] for v in calibration_controls),default=None))}.','',
   '| Timing job | Mesh | Grid intervals | Group | Retained attempts | Callables | Samples per callable | Stability gate | Output agreement | Same-job error gap |',
   '|---:|---:|---:|---|---:|---:|---|---|---|---:|']
 for c in timing_controls:
  group=c['group']+(' (superseded)' if c['superseded_by'] else '')
  lines.append(f'| {c["job_id"]} | {c["mesh"]} | {c["intervals"]} | {group} | {c["attempts"]} | {c["callables"]} | {", ".join(map(str,c["samples_per_callable"]))} | {c["gate_passed"]} | {c["agreement_passed"]} | {sci(c["same_job_error_gap_max"])} |')
 rejected=[(c['job_id'],t['attempt'],v) for c in timing_controls for t in c['attempts_detail'] for v in t['failed_stability_checks']]
 if rejected:
  lines += ['', 'Registered stability checks that rejected timing attempts are listed below. Every repetition and sentinel measurement from those attempts remains in the raw summaries. The driver stops at the first passing attempt, or after the registered maximum; final qualification and speedups use the final retained attempt.','',
    '| Job | Attempt | Timing case | Callable | Inside / before | End / before |',
    '|---:|---:|---:|---|---:|---:|']
  for job,attempt,v in rejected:
   lines.append(f'| {job} | {attempt} | {v["case"]} | {v["callable"]} | {fmt(v["inside_before"],6)} | {fmt(v["end_before"],6)} |')
 if dispositions:
  lines += ['', '## Technical timing replacements','',
    'The following disposition was committed before its replacement allocation. The replacement retains the exact frozen configuration, error targets, candidate set, cases, repetitions, checks and stopping rule. Primary ranges use the designated replacement; original failed measurements are preserved here and in their complete raw summaries. Selection is by the registered technical disposition, never by the speedup magnitude.','']
  for name,d in dispositions.items():
   lines.append(f'- `{name}` (job {complete[name]["job_id"]}) is superseded by `{d["replacement_run"]}`. {d["reason"]}')
  lines += ['', '| Original job | Mesh | Grid intervals | Error seed | Head | Matching statistic | Measured speedup × | Qualified |',
    '|---:|---:|---:|---:|---|---|---:|---|']
  for r in superseded_records:
   lines.append(f'| {r["timing_job"]} | {r["mesh"]} | {r["intervals"]} | {r["seed"]} | {r["arm"]} | {r["stat"]} | {fmt(r["speedup"])} | {r["qualified"]} |')
 lines += ['',
   '## Method and limits','',
   'Reference, input hashes, frozen settings, scoring grids and deterministic matching are specified in [the protocol](../HOAT-PROTOCOL.md). The error for each case is the largest relative field error over scored evolved times, normalised by the initial reference norm. Worst matching compares maxima over cases; median matching compares medians over cases and does not require the comparator to match the head’s worst case. Every timing callable returns the complete trajectory at the scored times, with solve-only output left on its native mesh.','',
   'Dense-time matching restricts the published step counts to those that hit the requested times exactly. It does not interpolate or retune a solver. The full output-time ladder is retained. As in the paper, a preliminary timing shortlist precedes the final interleaved measurement; therefore “fastest” refers to the measured registered shortlist, not an exhaustive same-job timing of every eligible configuration. Preliminary times never enter the final ratios.','',
   'Changes between the output and dense columns combine denser error sampling, the temporal-compatibility filter on the ladder, and the cost of returning more states. They do not isolate the effect of error sampling alone.','',
   'The published block additionally contained span controls and end-to-end transfer calls. HOAT times heads and solve-only classical calls. Changes in block composition, seed-0 timing for all accuracy seeds, GPU type and current timing variation can change the output-time speedup control even when errors reproduce. Timings across different jobs are never divided. No new held-out cohort is claimed, no model is retrained, and this descriptive test does not establish physical-reference convergence beyond the given discrete reference.','',
   'Amendment 3 registered disjoint core and parent timing groups while access to the original seed-0 width-64 inputs was pending. The user subsequently authorized those exact inputs read-only, and the development parent-model smoke passed before the remaining held-out runs. Each arm and its candidate solvers remain in the same timing allocation. This further changes timing-block composition; all groups and job ids are retained, and missing arms cannot produce a complete coverage status.','',
   'Amendment 4 withdraws the initial plan to rank dense-grid candidates using preliminary times from different solver-mesh jobs. Instead, each dense grid has one complete-ladder calibration allocation. The superseded preliminary arrays remain archived and never enter candidate ranking or a reported speedup. Calibration ranks candidates; final ratios still come from the joint head–solver timing allocation.','',
   '## Failures and retained evidence','']
 lines += ['- '+f for f in failures] or ['No recorded technical failure in the available run records.']
 if host_affinity_warnings:
  lines += ['', 'The following jobs logged a host CPU-affinity warning from `hwloc_set_cpubind`. This is retained as a runtime limitation; the registered GPU-backend, precision, accuracy and timing-gate checks are assessed separately above.','']
  lines += [f'- `{v["run"]}`, job {v["job_id"]}: `{v["message"]}`' for v in host_affinity_warnings]
 lines += ['', 'No scientific result has been retracted by this lane. Incomplete or gate-failed results are not promoted to qualified findings.','', '## GPU accounting','',
   f'Allocated total: {accounting.get("allocated_gpu_seconds",0)} GPU-seconds ({accounting.get("allocated_gpu_seconds",0)/3600:.6f} GPU-hours); budget {accounting.get("budget_gpu_seconds",144000)} GPU-seconds.','',
   '| Run | Job | GPU | State | Allocated GPU-seconds |','|---|---:|---|---|---:|']
 for r in accounting.get('jobs',[]):
  gpu=meta.get(r['run'],{}).get('gpu','not recorded')
  lines.append(f'| {r["run"]} | {r["job_id"]} | {gpu} | {r["state"]} | {r["allocated_gpu_seconds"]} |')
 if storage and storage.get('namespace_removed'):
  lines += ['', '## Cluster cleanup','',
    f'At `{storage["observed_at"]}`, all run results had been checksum-verified locally and no owned GPU jobs remained live. The entire namespace `{storage["namespace"]}`, including shared held-out and development reference arrays, was deleted. Post-deletion existence check: `{storage["namespace_exists_after"]}`. The reference manifests, checksums, all per-time errors and every timing repetition remain in the committed lane outputs.']
 elif storage:
  refs=storage['retained_references']
  lines += ['', '## Remaining work and cluster storage','',
    f'Storage inventory at `{storage["observed_at"]}`: all run results pulled, no live GPU jobs, and all per-job directories removed. Smoke-reference directories were checksum-verified and removed. The shared references remain at `{refs["path"]}` ({refs["bytes"]} bytes); their manifest SHA256 is `{refs["manifest_sha256"]}`.','',
    refs['reason']+' The namespace has therefore not been deleted. After those remaining consumers finish and their results are pulled, remove the shared references and the namespace.','',
    'To complete the request after access is authorized, run the pending seed-zero width-sixty-four accuracy configurations, then generate the disjoint `parent` timing group with `report/hoat_plan.py timing --group parent`. The completed `core` accuracy and timing panels need no rerun. Retained output agreement and full-cohort error arrays remain in the raw run JSONs.']
 lines += ['', '## Glossary','',
   '- **Head / width / seed:** the trained nonlinear coefficient map, its POD bank size, and the independently redrawn training replicate. Fast means the separate development-frozen setting with fewer steps or tests.',
   '- **POD bank:** a fixed collection of spatial basis fields. Mesh is the number of grid points per side of the three-dimensional periodic cube.',
   '- **Reference / relative field error:** the finely resolved numerical trajectory used as the comparison target; the Euclidean norm of the difference in fields divided by the initial reference norm.',
   '- **Classical / reduced / frozen:** a solver evolving the full spatial grid, a model evolving a small coefficient vector, and a setting selected earlier on development cases and left unchanged here.',
   '- **Held-out cohort:** the published collection of cases not used to fit or choose these heads; it is reused here for descriptive remeasurement.',
   '- **Output times / dense Δt:** the benchmark’s original evolved output times, or the spacing between the more frequently sampled states. Initial time is excluded from matching.',
   '- **Grid intervals:** the number of equal intervals across the full time horizon; every scored grid also includes its initial frame.',
   '- **Worst / median error:** respectively the largest or median across cases of each case’s maximum error over the scored times. Percent columns multiply relative errors by one hundred.',
   '- **Ladder / configuration / matched:** the candidate classical solvers; one choice of solver mesh, integrator and step count; the fastest shortlisted candidate at least as accurate by the named statistic.',
   '- **CNAB2 / RK4:** the semi-implicit second-order and explicit fourth-order time integrators in the classical ladder.',
   '- **Speedup / × / current-to-published:** classical median runtime divided by head median runtime, or the ratio of the new and published speedups. A speedup above one favours the head.',
   '- **Timing gate / sentinel / qualified:** a stability check, a callable timed before and after an interleaved block, and a result passing stability plus timed-output agreement.',
   '- **Interleaved / pooled median:** randomly alternating callables in each repetition; taking the median over all recorded timing cases and repetitions.',
   '- **Calibration:** preliminary classical runtime measurements covering a compatible ladder on one GPU, used only to select candidates for final joint timing.',
   '- **Host CPU affinity / hwloc:** binding the host process to particular CPU cores, and the system library attempting that binding. A failed binding may affect host scheduling; the numerical backend and paired timing checks are recorded independently.',
   '- **Callable / sample / retained attempt:** one head or classical solve being timed, one recorded runtime, and one complete timing block preserved whether its stability check passed or failed.',
   '- **Core / parent group:** disjoint timing groups for widths above sixty-four and for width sixty-four, whose original seed-zero inputs require additional read-only access.',
   '- **Active / superseded timing panel:** the designated measurement used in the primary ranges, or a failed technical allocation preserved separately with an explicitly registered replacement.',
   '- **Table / all_requested / seed0_table / paper_seeds_table:** the printed head rows, all requested accurate and fast settings, the printed rows using the original seed-zero timing control, and the printed rows for the seeds whose original timing blocks passed.',
   '- **Width64 / without_width64 / all_widths:** only the width-sixty-four heads, only the widths above sixty-four, and the union of both groups. Dense-time subsets differ because some settings have only ten time steps.',
   '- **Reproduction gap / error-value discrepancy:** difference between regenerated and stored reference fields, or between recomputed and published numerical errors.',
   '- **Nonfinite / above-one case:** an error that is infinite or undefined, or a relative error exceeding one. Such failures remain visible.',
   '- **Case–head pair / compatible / stable configuration:** one held-out case evaluated by one head; a solver whose step count hits every requested time; and a solver with finite errors on every case and worst relative error at most one.',
   '- **GPU-seconds / source commit / SHA256:** scheduler elapsed seconds multiplied by allocated GPUs, the exact code revision, and a content checksum used to verify data integrity.','']
 (OUT/'HOAT.md').write_text('\n'.join(lines))
 print(json.dumps(dict(status=agg['status'],coverage=agg['coverage'],ranges=ranges,failures=failures),indent=2))

if __name__=='__main__':main()
