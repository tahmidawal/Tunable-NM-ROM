"""Evidence-backed training and numerical-check sections for the report."""
import common as C
import json
from solenoidal import complement

def number(x):return '—' if x is None else f'{x:.6g}'
def percent(x):return '—' if x is None else f'{100*x:.5g}%'

def comparison():
    names=dict(trained='Trained nonlinear',pod='Same-size POD',native='Natural polynomial',bubble='Full untrained complement',released='Released weakly compressible')
    final=C.HERE/'evidence/final-comparison.json'
    lines=['## Primary comparison','']
    if final.exists():
        panels=json.loads(final.read_text())['panels']
        for panel in panels:
            lines+=[f"Same-allocation panel `{panel['job']}`, GPU `{panel['gpu']}`. Each cold or median-warm line is one actual complete invocation, including its own force errors and evolved count. All warm samples are retained below. Force errors use the literal last complete developed period; admission also requires the unchanged stationary-cycle screen.",'',
                    '| Method / phase | Threshold | Drag / lift / Strouhal / pressure error | Force gate | Mean evolved unknowns | Auxiliary pressure | Seconds/unit, whole / developed | Whole-run seconds |',
                    '|---|---:|---|---|---:|---:|---|---:|']
            for method,s in panel['methods'].items():
                for phase,key in (('cold','cold'),('median warm','median_warm_invocation')):
                    if key not in s:continue
                    row=s[key];errors=row.get('single_cycle_errors') or {}
                    text=' / '.join(percent(errors.get(k)) for k in ('CD_max','CL_max','St','dp'))
                    lines.append(f"| {names.get(method,method)} / {phase} | {row['setting'].split(':')[1]} | {text} | {bool(row.get('single_cycle_force_admitted'))} | {number(row.get('mean_unknowns'))} | {number(row.get('mean_pressure_coefficients'))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} | {number(row.get('wall_seconds'))} |")
            lines+=['','| Method | Every warm seconds/unit | Median | Range | Outlier count | All repetitions force-admitted |',
                    '|---|---|---:|---|---:|---|']
            for method,s in panel['methods'].items():
                if 'warm' not in s:continue
                v=s['warm'];values=', '.join(number(x) for x in v['values'])
                lines.append(f"| {names.get(method,method)} | {values} | {number(v['median'])} | {number(v['minimum'])}–{number(v['maximum'])} | {v['outlier_count']} | {s['all_force_admitted']} |")
            lines+=['','Outliers are descriptive: deviation above the larger of three scaled median absolute deviations or one tenth of the median. Every observation remains included. Numerical-check qualification is separate from the force gate.','']
        return lines
    candidate=C.HERE/'evidence/re100-candidates.json'
    if not candidate.exists():return lines+['Full comparison panels are still running; no final timing or learned-leaf verdict is available.','']
    r=json.loads(candidate.read_text())
    lines+=['Provisional Re100 force-screened candidates. These cold rows come from the explicitly named allocations; do not form runtime ratios across their jobs. Independent numerical checks and same-allocation repeated final timings are pending.','',
            '| Method | Job | Threshold | Drag / lift / Strouhal / pressure error | Mean evolved unknowns | Cold seconds/unit | Warm seconds/unit |',
            '|---|---|---:|---|---:|---:|---|']
    for method in ('trained','pod','native'):
        v=r['selected'][method];path=C.HERE/v['file'];d=json.loads(path.read_text());assert d['evidence_audit']['accepted']
        row=next(x for x in d['rows'] if x['key']==v['key'] and x['panel']==v['panel'])
        errors=' / '.join(percent(row['single_cycle_errors'][k]) for k in ('CD_max','CL_max','St','dp'))
        lines.append(f"| {names[method]} | {d['derived_from']['job']} | {number(v['threshold'])} | {errors} | {number(row['mean_unknowns'])} | {number(row['seconds_per_time'])} | pending |")
    return lines+['','The full untrained polynomial-complement control and every completed threshold point are below. The released tree, Basilisk, finite-element and earlier global-ROM context retain their own hardware, timing and accuracy protocols in the cited section.','']

def training():
    file=C.HERE/'models/provenance.json'
    if not file.exists():return []
    p=json.loads(file.read_text());assert p['evidence_audit']['accepted']
    assert C.sha(C.HERE/'models/selected.pkl')==p['model_sha256']
    selected=p['selection']['selected'];q,b,k=selected['q'],selected['base'],selected['k']
    d=complement(q,b)[0].shape[1];low=2*b*b
    lines=['## Independent training and the actual leaf states','',
        f"The selected shared decoder has {q} coefficients per axis in its output (degree {q-1}), {b} per axis in its low space (degree {b-1}) and {k} learned coordinates. Each active trained leaf evolves {low} independent bulk velocity coefficients plus {k} trained coordinates, totaling {low+k}. Same-size POD has the same total. The full untrained polynomial-complement control instead evolves {d} enrichment coordinates, totaling {low+d}. Pressure, reconstructed quadrature fields, fixed constraint matrices and learned weights are auxiliary storage, not hidden evolved coordinates.",'',
        'The fixed complement preserves the declared divergence and normal-trace constraints. The nonlinear encoder/decoder and POD modes are fitted from independent flows; the complement itself is not learned. The full polynomial-complement control uses an identity map through that entire space and the same acceptance test, preventing enrichment or switching rules from being credited to training. [Model provenance](models/provenance.json), [small retained weights](models/selected.pkl).','']
    donor_file=C.HERE/'evidence/cydata06-data.json'
    if donor_file.exists():
        donors=json.loads(donor_file.read_text());assert donors['accepted']
        lines+=['| Reynolds | Role | Samples by tree level | Snapshot time range | Reservoir seed | Dataset SHA256 |',
                '|---:|---|---|---|---:|---|']
        validation=p['selection']['validation_reynolds'];validation=validation if isinstance(validation,list) else [validation]
        for v in donors['donors']:
            role='validation only' if v['reynolds'] in validation else 'training'
            levels=', '.join(f"{a}: {n}" for a,n in v['samples_by_level'].items())
            lines.append(f"| {number(v['reynolds'])} | {role} | {levels} | {number(v['first_snapshot_time'])}–{number(v['last_snapshot_time'])} | {v['reservoir_seed']} | `{v['dataset_sha256'][:16]}` |")
    lines+=['',p['selection']['rule'],'',
            'All validation entries below are snapshot representation errors, not force errors. The full-field error includes an architecture floor: components outside the entire constrained polynomial complement cannot be recovered by adding network capacity. Complement MSE normalizes the projected high-order vector before fitting; it is not a relative error of the entire velocity field.','',
            '| Candidate / level | Selected | Nonlinear / POD complement MSE | Full-field median error: nonlinear / POD | Full-field p95: nonlinear / POD | Architecture floor, median | Tangent p99 condition | Additivity defect, median |',
            '|---|---|---|---|---|---:|---:|---:|']
    for candidate in p['candidates']:
        if candidate['status']!='complete':
            lines.append(f"| {candidate['name']} | No | {candidate['status']} | — | — | — | — | — |")
            continue
        tangents={v['level']:v for v in candidate['validation_tangent']}
        for v in candidate['validation_by_level']:
            tangent=tangents[v['level']]
            lines.append(f"| {candidate['name']} / {v['level']} | {candidate['name']==selected['name']} | {number(v['trained_mean_mse'])} / {number(v['pod_mean_mse'])} | {percent(v['full_field_trained_median_relative_error'])} / {percent(v['full_field_pod_median_relative_error'])} | {percent(v['full_field_trained_p95_relative_error'])} / {percent(v['full_field_pod_p95_relative_error'])} | {percent(v['constrained_space_median_relative_floor'])} | {number(tangent['p99_condition'])} | {number(tangent['additivity_defect_median'])} |")
    lines+=['','| Candidate | Initial validation MSE | Relative parameter change | Parameters | Training / validation samples |',
            '|---|---:|---:|---:|---|']
    for v in p['candidates']:
        if v['status']=='complete':lines.append(f"| {v['name']} | {number(v['initial_validation_mse'])} | {number(v['parameter_relative_change'])} | {v['parameter_count']} | {v['train_samples']} / {v['validation_samples']} |")
    replay_file=C.HERE/'evidence/validation-replay.json'
    if replay_file.exists():
        replay=json.loads(replay_file.read_text());assert replay['accepted']
        lines+=['','The saved model also passes an independent CPU replay without fitting. Its encoder/decoder reproduces the cluster validation metrics and verifies the complement coefficient convention. The following is the median per-snapshot share of remaining squared field error outside the entire admissible complement, not a ratio of separately summarized errors. [Replay evidence](evidence/validation-replay.json).','',
                '| Tree level | Architecture share, median | Architecture share, fifth percentile | Maximum validation-metric replay difference |',
                '|---:|---:|---:|---:|']
        for v in replay['rows']:
            lines.append(f"| {v['level']} | {percent(v['architecture_share_of_remaining_squared_error_median'])} | {percent(v['architecture_share_p05'])} | {number(max(v['absolute_differences_from_cluster'].values()))} |")
    backend=p['backend_selection']
    lines+=['','## Pressure backend selection on independent startup flow','',
            backend['note'],'',backend['rule'],'']
    if backend['complete']:
        lines+=['| Backend | All warm seconds per simulated unit | Median | Range | Outliers |',
                '|---|---|---:|---|---:|']
        for key,v in backend['warm_summaries'].items():
            values=', '.join(number(x) for x in v['values'])
            lines.append(f"| {key} | {values} | {number(v['median'])} | {number(v['minimum'])}–{number(v['maximum'])} | {v['outlier_count']} |")
        lines+=[f"\nSelected `{backend['selected']}`. The CG/direct median ratio is {number(backend['CG_over_direct_warm_ratio'])}, the final relative velocity gap is {number(backend['final_relative_velocity_gap'])}, and the maximum direct pressure residual is {number(backend['direct_pressure_residual_max'])}. These comparisons are within the training allocation. They establish neither a developed-flow timing nor a trained-over-POD/polynomial advantage. Host factorization, solves and transfers remain online costs. A direct solve has no iterative tolerance; full force qualification uses an independent tight-CG cross-check.",'']
    return lines

def sweeps(retained):
    lines=['## Complete Re100 threshold sweep','',
           'Every completed primary threshold point is included, including failed force or stationarity gates; optional low-format controls are identified in the committed index. Force errors below use the literal last complete developed period. Admission also requires the unchanged stationary-cycle gate shown later. Costs, counts and force errors in each row come from that same full invocation. Timing comparisons are valid only among rows of the same job; selected settings will be remeasured together. Unknowns are physical-time means of independent evolving velocity coordinates. Pressure coefficients are auxiliary and listed separately. The enriched polynomial control is the full untrained complement; natural polynomial uses the original polynomial implementation with the same equations, pressure backend and step schedule.','',
           '| Job | Method | Threshold | Drag / lift / Strouhal / pressure error | Force gate | Mean evolved unknowns | Mean auxiliary pressure | Mean enriched leaves | Cold seconds/unit, whole / developed | Whole-run seconds |',
           '|---|---|---:|---|---|---:|---:|---:|---|---:|']
    count=0
    for job,data in retained:
        if not job['name'].startswith('cycmp'):continue
        assert data.get('evidence_audit',{}).get('accepted')
        for row in data['rows']:
            count+=1;method='natural polynomial' if row.get('panel')=='native_polynomial' else row.get('kind','unknown')
            errs=row.get('single_cycle_errors') or {}
            error=' / '.join(percent(errs.get(k)) for k in ('CD_max','CL_max','St','dp'))
            tol=row['setting'].split(':')[1]
            pressure=row.get('mean_pressure_coefficients')
            if pressure is None and row.get('mean_leaves') is not None:
                degree=int(row['setting'].split(':')[0]);pressure=row['mean_leaves']*degree**2
            lines.append(f"| {job['name']} | {method} | {tol} | {error} | {bool(row.get('single_cycle_force_admitted'))} | {number(row.get('mean_unknowns'))} | {number(pressure)} | {number(row.get('mean_reduced_leaves',0))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} | {number(row.get('wall_seconds'))} |")
    if not count:lines.append('| Pending | — | — | — | — | — | — | — | — | — |')
    lines+=['','The full planned ladder is recorded in [the committed index](plans/compare100.json). A coarse row that misses lift cannot support a speed claim, even if its drag is accurate. Thresholds can differ for the final matched-accuracy comparison, according to the prospective coarsest-qualified rule.','']
    return lines

def sensitivities():
    lines=['## Retained numerical sensitivity checks','',
           'These tables compare force statistics, not wall times across jobs. Each base and check points to an audited complete invocation. The scaffold checks do not substitute for selected trained/POD checks.','',
           '| Check / base | Drag change | Lift change | Strouhal change | Pressure change | Both force tiers pass | Change gate passes |',
           '|---|---:|---:|---:|---:|---|---|']
    found=False
    for file in sorted((C.HERE/'evidence').glob('*sensitivity.json')):
        r=json.loads(file.read_text())
        for check in r.get('checks',[]):
            found=True;changes=check['relative_statistic_changes'];base=check['base']
            label=f"{check['kind']} / {base.get('panel') or base['key']}"
            lines.append('| '+label+' | '+' | '.join(percent(changes[k]) for k in ('CD_max','CL_max','St','dp'))+f" | {check['both_force_admitted']} | {check['qualified']} |")
    if not found:lines.append('| Pending | — | — | — | — | — | — |')
    return lines+['']
