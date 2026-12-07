"""Generate DHEAD report and aggregates from retained JSONs and Slurm accounting."""
from __future__ import annotations
import hashlib
import ast
import json
from pathlib import Path
import re
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCES = {'control': 'dh20-control', 'training': 'dh21-train-dense',
           'development': 'dh30-development', 'heldout': 'dh40-heldout'}


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def read(name):
    p = ROOT/'runs'/name/'output/summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def cohort_seed(summary):
    """Recover dataset seed from the archived source revision, not a handwritten result."""
    cfg=summary['config']
    if 'seed' in cfg: return cfg['seed']
    source=subprocess.check_output(['git','show',summary['source_commit']+':experiments/unified-head-span/hard/ns3d-hard/pipeline.py'],text=True)
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SEEDS' for t in n.targets))
    seeds={kw.arg:ast.literal_eval(kw.value) for kw in node.value.keywords}
    return seeds['train' if cfg['mode'] in ('data','train') else 'dev']


def metric(values):
    e = np.asarray(values, dtype=float)
    finite = np.isfinite(e)
    return dict(median=float(np.median(e)) if finite.all() else None,
                maximum=float(np.max(e)) if finite.all() else None,
                nonfinite=int((~finite).sum()), above_one_percent=int((e > .01).sum()), per_case=e.tolist())


def extract(row):
    idx = np.asarray(row['indices']); e = np.asarray(row['values'], dtype=float)
    evolved = idx > 0; output = evolved & (idx % 4 == 0)
    return dict(output=metric(e[:,output].max(1)),
                dense=metric(e[:,evolved].max(1)) if len(idx)==21 else None,
                initial=metric(e[:,0]), indices=idx.tolist(),
                per_time_median=np.median(e,axis=0).tolist(), per_time_maximum=np.max(e,axis=0).tolist())


def comparison(a,b):
    x,y=np.asarray(a['per_case']),np.asarray(b['per_case'])
    ratio=x/y; finite=bool(np.isfinite(ratio).all())
    med=float(np.median(ratio)) if finite else None
    worst=float(x.max()/y.max()) if finite else None
    return dict(paired_median_ratio=med, largest_error_ratio=worst, paired_ratios=ratio.tolist(),
                cases_better=int((x<y).sum()), ratios_above_two=int((ratio>2).sum()),
                passed=bool(finite and med<1 and worst<=1))


def safe(obj):
    if isinstance(obj,dict): return {str(k):safe(v) for k,v in obj.items()}
    if isinstance(obj,list): return [safe(v) for v in obj]
    if isinstance(obj,float) and not np.isfinite(obj): return None
    return obj


def fmt(x):
    return 'unavailable' if x is None else f'{x:.6f}'


def main():
    agg=dict(schema='DHEAD-aggregates-v1',sources={},jobs=[],controls={},ranks={},failures=[],retractions=[])
    reports={key:read(name) for key,name in SOURCES.items()}
    for key,name in SOURCES.items():
        path=ROOT/'runs'/name/'output/summary.json'
        agg['sources'][key]=dict(run=name,available=path.exists(),sha256=digest(path) if path.exists() else None)
    for run in sorted((ROOT/'runs').glob('dh*')):
        if not (run/'JOB_ID.txt').exists(): continue
        job=(run/'JOB_ID.txt').read_text().strip(); summary=read(run.name)
        row=dict(run=run.name,job_id=job,state='NOT_YET_PULLED',allocated_gpu_seconds=None,
                 gpu=summary.get('gpu') if summary else None,complete=summary.get('complete',False) if summary else False)
        if summary:
            row.update(cohort_seed=cohort_seed(summary),family=summary['config'].get('family'),
                       mesh=summary['config'].get('mesh'),source_commit=summary['source_commit'])
        if (run/'sacct.txt').exists():
            lines=(run/'sacct.txt').read_text().splitlines()
            keys=lines[0].split('|')
            records=[dict(zip(keys,line.split('|'))) for line in lines[1:] if line]
            record=next(x for x in records if x['JobIDRaw']==job)
            match=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',record['AllocTRES'])
            count=int(match.group(1)) if match else 0
            row.update(state=record['State'],allocated_gpu_seconds=int(record['ElapsedRaw'])*count,
                       allocated_gpus=count,elapsed_seconds=int(record['ElapsedRaw']),node=record['NodeList'],exit_code=record['ExitCode'])
            log=(run/'job.log').read_text()
            row['gpu_preflight']='jax_backend=gpu' in log
            row['clean_exit']='RUN_EXIT=0' in log
            row['warning_lines']=[x for x in log.splitlines() if re.search(r'captured.*constant|out of memory|RESOURCE_EXHAUSTED|no space left|Traceback|cuInit',x,re.I)]
            row['affinity_notes']=[x for x in log.splitlines() if 'hwloc_set_cpubind' in x]
            row['checksum_verified']=(run/'REMOTE-RESULTS.sha256').read_bytes()==(run/'RESULTS.sha256').read_bytes()
            if row['state']!='COMPLETED' or not row['complete'] or row['warning_lines']:
                agg['failures'].append(dict(run=run.name,state=row['state'],warnings=row['warning_lines']))
        agg['jobs'].append(row)
    agg['allocated_gpu_seconds']=sum(x['allocated_gpu_seconds'] or 0 for x in agg['jobs'])
    agg['allocated_gpu_hours']=agg['allocated_gpu_seconds']/3600
    agg['budget_gpu_seconds']=144000
    for key,filename in [('input_retention','INPUT-RETENTION.json'),('final_audit','FINAL-AUDIT.json'),('closeout','CLOSEOUT.json')]:
        path=ROOT/'runs/dhead-inputs'/filename
        if path.exists(): agg[key]=json.loads(path.read_text())
    control=reports['control']
    if control:
        agg['controls']['training_reproduction']={r:v.get('control') for r,v in control.get('ranks',{}).items()}
    agg['controls']['pulled_job_integrity_passed']=all(
        j.get('gpu_preflight') and j.get('clean_exit') and j.get('checksum_verified') and not j.get('warning_lines')
        for j in agg['jobs'] if j['state']!='NOT_YET_PULLED')
    training=reports['training']
    if training:
        agg['training']={r:dict(fit=v['fit'],checkpoint_sha256=v['checkpoint_sha256'],steps=v['steps']) for r,v in training.get('ranks',{}).items()}
        agg['training_split']=training.get('split')
        shards=[]
        for i,folder in enumerate(training['config']['coefficient_dirs']):
            shard=read(f'dh10-data-{i}')
            shards.append(bool(shard and shard.get('complete') and shard['coefficient_sha256']==training['coefficient_hashes'][folder+'/coeff_64.npz']))
        agg['controls']['regenerated_shards_match_training']=all(shards)
    for stage in ('development','heldout'):
        rep=reports[stage]
        if not rep: continue
        agg[stage]=dict(complete=rep.get('complete'),reference_control=rep.get('reference_control'),operators=rep.get('operators'),ranks={})
        for r,rr in rep.get('ranks',{}).items():
            arms={name:extract(row) for name,row in rr['errors'].items()}
            comparisons={}
            for target in ('frozen_head','dense_span'):
                for measure in ('output','dense'):
                    if 'new_head' in arms and target in arms and arms['new_head'][measure] and arms[target][measure]:
                        comparisons[f'{target}_{measure}']=comparison(arms['new_head'][measure],arms[target][measure])
            timing=rr.get('timing',{})
            timing_summary={name:{key:v[key] for key in ('median_ms','max_ms','outliers_above_2x_case_median')} for name,v in timing.items()}
            for name,v in timing_summary.items():
                suffix=name.rsplit('_',1)[1]
                base=timing.get('frozen_head_'+suffix)
                v['ratio_to_frozen_head']=v['median_ms']/base['median_ms'] if base else None
            same_call=[]
            for name,v in timing.items():
                arm,suffix=name.rsplit('_',1)
                if arm not in rr['errors']: continue
                base=rr['errors'][arm]; idx=base['indices']
                reference=np.asarray(base['values'])
                if suffix=='output' and len(idx)==21: reference=reference[:,::4]
                for c,ee in zip(v['cases'],v['errors']):
                    gap=np.max(np.abs(np.asarray(ee)-reference[c][None])/np.maximum(reference[c][None],1e-15))
                    same_call.append(float(gap))
            agg[stage]['ranks'][r]=dict(arms=arms,comparisons=comparisons,settings=rr['settings'],timing=timing_summary,
                                       frozen_error_control=rr.get('frozen_error_control'),selection=rr.get('selection'),
                                       timed_accuracy_max_relative_gap=max(same_call) if same_call else None)
        if stage=='heldout':
            agg['seed_check']=rep.get('seed_check')
    complete=all(reports[k] and reports[k].get('complete') for k in SOURCES)
    pending=any(j['state']=='NOT_YET_PULLED' for j in agg['jobs'])
    agg['status']='Final for the registered runs.' if complete and not pending else 'Provisional: required runs or accounting are still incomplete.'
    control_ok=bool(control and control.get('complete') and all(v['control']['pass_approximate'] for v in control['ranks'].values()))
    agg['controls']['training_reproduction_passed']=control_ok
    agg['complete']=bool(complete and not pending)
    if agg.get('heldout',{}).get('complete') and set(agg['heldout']['ranks'])=={'96','128'}:
        agg['registered_conclusions']={key:all(rr['comparisons'].get(key,{}).get('passed',False) for rr in agg['heldout']['ranks'].values())
                                       for key in ('frozen_head_output','frozen_head_dense','dense_span_output','dense_span_dense')}
    agg=safe(agg)
    (HERE/'DHEAD-aggregates.json').write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n')
    lines=['# DHEAD: a head trained on the dense-time harder Navier–Stokes bank','',agg['status'],
           '', 'This report compares the new head with the frozen paper head and both bank spans. All result numbers below are generated from retained run JSONs and Slurm accounting. The registered protocol is `../DHEAD-PROTOCOL.md`.',
           '', '## Runs and accounting','',
           '| Run | Job | GPU | State | Allocated GPU-seconds |','|---|---|---|---|---:|']
    if 'registered_conclusions' in agg:
        labels={'frozen_head_output':'the frozen head at output times','frozen_head_dense':'the frozen head over all sampled times',
                'dense_span_output':'the dense-bank span at output times','dense_span_dense':'the dense-bank span over all sampled times'}
        passing=[labels[k] for k,v in agg['registered_conclusions'].items() if v]
        failing=[labels[k] for k,v in agg['registered_conclusions'].items() if not v]
        narrative=('The new head meets the registered better-than criterion at both widths against '+', '.join(passing)+'.') if passing else 'No registered comparison meets the better-than criterion at both widths.'
        if failing: narrative+=' It does not establish an advantage at both widths against '+', '.join(failing)+'.'
        conclusion=['## Registered held-out conclusions','',narrative,'',
                    '| Comparator | Time measure | New head meets the better-than criterion at both widths |','|---|---|---|']
        for key,passed in agg['registered_conclusions'].items():
            comparator,measure=key.rsplit('_',1)
            conclusion.append(f"| {comparator} | {measure} | {'Yes' if passed else 'No'} |")
        lines[6:6]=conclusion+['']
    for j in agg['jobs']:
        lines.append(f"| {j['run']} | {j['job_id']} | {(j['gpu'] or 'pending').split(',')[0]} | {j['state']} | {j['allocated_gpu_seconds'] if j['allocated_gpu_seconds'] is not None else 'pending'} |")
    lines+=['',f"Pulled-job total: {agg['allocated_gpu_seconds']} GPU-seconds ({agg['allocated_gpu_hours']:.6f} GPU-hours). Budget: {agg['budget_gpu_seconds']} GPU-seconds. Pending jobs are not counted until accounting is pulled.",'','## Training and controls','']
    if 'input_retention' in agg:
        lines += [f"Every staged cluster input is retained locally with matching SHA256: {agg['input_retention']['all_input_bytes_retained']}. The input retention manifest is `../runs/dhead-inputs/INPUT-RETENTION.json`.",'']
    if 'closeout' in agg:
        lines += [f"Owned cluster namespace deleted after verified result pulls: {agg['closeout']['namespace_deleted']}. No owned jobs remained queued or running at cleanup: {agg['closeout']['no_owned_jobs_queued']}.",'']
    if 'training' in agg:
        recipe=training['recipe']; split=training['split']
        lines+=[f"Family {training['config']['family']}, mesh ${training['config']['mesh']}^3$, training-pool seed {cohort_seed(training)}. The head has {recipe['k']} latent coordinates, hidden width {recipe['width']}, and a linear skip. The fixed training seed is {recipe['actual_seed']}; {split['cases']} trajectories supply {split['train_states']} fitting snapshots and {split['val_states']} validation snapshots. The full recipe is in the protocol. Regenerated shard hashes match the inputs consumed by training: {agg['controls']['regenerated_shards_match_training']}.",
                '', 'Validation fits independently reconstruct the withheld training snapshots, before time integration.','',
                '| Width | Validation state median % | Validation state maximum % |','|---|---:|---:|']
        for r,v in agg['training'].items(): lines.append(f"| {r} | {100*v['fit']['val']['median']:.6f} | {100*v['fit']['val']['worst']:.6f} |")
    if control:
        lines+=['','| Width | Control validation median ratio | Control validation maximum ratio | Within registered tolerance |','|---|---:|---:|---|']
        for r,v in control.get('ranks',{}).items():
            c=v['control']; lines.append(f"| {r} | {c['val_ratios']['median']:.8f} | {c['val_ratios']['worst']:.8f} | {c['pass_approximate']} |")
    else: lines+=['The full training reproduction control is pending.']
    lines+=['',f"GPU preflight, clean exits, checksum transfers and fatal-warning checks passed for all pulled jobs: {agg['controls']['pulled_job_integrity_passed']}."]
    dev=agg.get('development')
    if dev:
        ref=dev['reference_control']
        lines+=['',f"Regenerated development references agree with the stored output frames: {ref['passed']}; largest relative gap {ref['max_gap']:.6e}.",
                '', '| Width | Frozen-head error reproduction passed | Largest relative gap |','|---|---|---:|']
        for r,rr in dev['ranks'].items():
            check=rr['frozen_error_control']
            if check: lines.append(f"| {r} | {check['passed']} | {check['max_relative_gap']:.6e} |")
    if 'seed_check' in agg:
        lines+=['',f"Fresh held-out seed {cohort_seed(reports['heldout'])}: {sum(agg['seed_check']['coincidences'].values())} coincident parameter rows across the registered known cohorts."]
    for stage in ('development','heldout'):
        if stage not in agg: continue
        lines+=['',f"## {'Held-out' if stage=='heldout' else 'Development'}",'']
        if stage=='development': lines+=['Development results select settings; they do not establish held-out claims. Selection uses the original rank selector’s cost order: steps times sweeps, then the test count.','']
        lines+=['| Width | Arm | Output median % | Output maximum % | Dense median % | Dense maximum % | Cases above 1%, output/dense | Nonfinite cases, output/dense |','|---|---|---:|---:|---:|---:|---:|---:|']
        for r,rr in agg[stage]['ranks'].items():
            for name,arm in rr['arms'].items():
                nums=[arm[m][v] if arm[m] else None for m,v in [('output','median'),('output','maximum'),('dense','median'),('dense','maximum')]]
                counts=['/'.join(str(arm[m][key]) if arm[m] else 'unavailable' for m in ('output','dense')) for key in ('above_one_percent','nonfinite')]
                lines.append('| '+r+' | '+name+' | '+' | '.join(f'{100*x:.6f}' if x is not None else 'unavailable' for x in nums)+' | '+' | '.join(counts)+' |')
        lines+=['','| Width | New head compared with / time measure | Paired median ratio | Largest-error ratio | Cases better | Ratios above two | Criterion passed |','|---|---|---:|---:|---:|---:|---|']
        for r,rr in agg[stage]['ranks'].items():
            for name,v in rr['comparisons'].items():
                lines.append(f"| {r} | {name} | {fmt(v['paired_median_ratio'])} | {fmt(v['largest_error_ratio'])} | {v['cases_better']} | {v['ratios_above_two']} | {v['passed']} |")
        lines+=['','| Width | Timed call | Median ms | Maximum ms | Ratio to frozen head | Timing outliers |','|---|---|---:|---:|---:|---:|']
        for r,rr in agg[stage]['ranks'].items():
            for name,v in rr['timing'].items():
                lines.append(f"| {r} | {name} | {v['median_ms']:.6f} | {v['max_ms']:.6f} | {v['ratio_to_frozen_head']:.6f} | {v['outliers_above_2x_case_median']} |")
        for r,rr in agg[stage]['ranks'].items():
            lines+=['',f"Width {r}: selected new-head setting `{rr['settings'].get('new_head')}`. Maximum relative discrepancy between timed-call and cohort errors: {rr['timed_accuracy_max_relative_gap']}.",'']
    lines+=['','## Failures, retractions and limits','']
    lines+=([f"- `{f['run']}`: {f['state']}; retained diagnostics: `{f['warnings']}`." for f in agg['failures']] or ['No failure has been recorded in the pulled runs.'])
    lines+=['', 'An early mirror-script invocation failed during an overlapping script edit. The pinned-revision, serialized backup script repaired the backup; the retained diagnostic is `../runs/dhead-inputs/MIRROR-RETRY.txt`. Nonfatal CPU-affinity diagnostics are retained in the job logs and aggregates. The evaluation smoke used a mismatched-bank placeholder head solely to exercise code paths; its errors support no scientific claim.']
    lines+=['','No result has been retracted. This is a fixed training recipe and one bank, at one evaluation mesh. Errors are maxima over sampled times, not over continuous time. Initial errors, per-case arrays, nonfinite counts, error outliers, timing samples, and the individual decisions are retained in the aggregates and source JSONs. The two head systems differ in banks; the span and head systems also differ in test counts and numerical settings. Timing compares arms only within one job and GPU. Unfinished work remains provisional.','',
            '## Glossary','',
            '| Term or column | Plain-language meaning |','|---|---|',
            '| Bank / POD | Fixed spatial functions obtained by principal-component decomposition of centred training fields. |',
            '| Width | Number of spatial functions retained from the bank. |',
            '| Head / latent code | Network mapping a small set of unknown coordinates into bank coefficients. |',
            '| new_head / frozen_head | Head trained on the finer-time bank in this task / unchanged paper head trained for the original bank. |',
            '| dense_span / old_span | Linear-span solver using the finer-time bank / original output-time bank. |',
            '| Family B / seed | The harder Navier–Stokes parameter family / the random-generator starting value that reproduces its sampled cases. |',
            '| Centring | Translating a field to place its energy-weighted spatial centre at the same reference location. |',
            '| Hidden width / linear skip | Number of network units in each hidden layer / a direct linear connection from the latent code to the output coefficients. |',
            '| Span | All linear combinations of the bank functions; the solver finds all coefficients. |',
            '| Dense / output | Every sampled time at the finer output interval / the original benchmark output times, excluding the initial time for trajectory errors. |',
            '| Median / maximum error % | Middle / largest case error, expressed as a percentage of the initial field norm. |',
            '| Paired median ratio | Middle value of the per-case new-head error divided by comparator error; below one favours the new head. |',
            '| Largest-error ratio | Largest new-head error divided by largest comparator error. |',
            '| Criterion passed | Paired median ratio below one and largest-error ratio at most one. |',
            '| Cases better / ratios above two | Count with smaller new-head error / count where new-head error exceeds twice comparator error. |',
            '| Nonfinite / cases above 1% | Failed numeric outputs / case errors exceeding one percent of the initial field norm. |',
            '| M / tests | Number of smooth spatial functions used to measure the weak residual of the equations. |',
            '| Weak residual | Mismatch in the differential equations after projecting onto smooth spatial test functions. |',
            '| Steps / sweeps | Time advances / nonlinear solver updates at each advance. |',
            '| Development / validation / held-out | Cases used to choose solver settings / training cases withheld from fitting / fresh cases used once after freezing. |',
            '| Frozen | A model or setting fixed before held-out evaluation. |',
            '| Control ratio | Retrained validation error divided by the stored original validation error. |',
            '| GPU-seconds | Allocated elapsed seconds multiplied by allocated GPU count, including failures. |',
            '| GPU / CPU affinity | Processor used for accelerated numerical computation / host-thread placement, which emitted nonfatal diagnostics in some jobs. |',
            '| Median ms / maximum ms | Median across the case-level median warm-call runtimes / largest individual repetition, in milliseconds. |',
            '| Timing outlier | A repetition exceeding twice its case median. |',
            '| Warm call | A complete solver call after compilation, repeated warm-ups, and sustained device work to stabilise GPU clocks. |',
            '| SHA256 / checksum | Content fingerprint used to detect changed or corrupted files. |',
            '| JSON / source JSONs | Structured data files / the original run records used to generate these tables. |',
            '| f64 / highest | Double-precision arithmetic and the required matrix-multiplication precision setting. |']
    (HERE/'DHEAD.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=agg['status'],gpu_seconds=agg['allocated_gpu_seconds'],jobs=len(agg['jobs']))))


if __name__=='__main__': main()
