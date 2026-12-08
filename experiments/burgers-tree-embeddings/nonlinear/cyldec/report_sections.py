"""Evidence-backed training and numerical-check sections for the report."""
import common as C
import json
from solenoidal import complement

def number(x):return '—' if x is None else f'{x:.6g}'
def percent(x):return '—' if x is None else f'{100*x:.5g}%'

def geometry():
    file=C.HERE/'evidence/case-geometry.json'
    if not file.exists():return []
    v=json.loads(file.read_text());assert C.sha(C.LANE/v['source'])==v['source_sha256']
    lx,ly=v['lengths'];cx,cy=v['center'];rx,ry=v['roots'];mask=v['mask']
    return [f"The channel is {number(lx)} by {number(ly)}, with cylinder diameter {number(v['diameter'])} centered at ({number(cx)}, {number(cy)}), a {rx} by {ry} root grid and maximum level {v['maximum_level']}. Parabolic inflow has maximum {number(v['maximum_inflow'])} and mean {number(v['mean_inflow'])}; walls prescribe zero velocity and the outlet uses the compatible zero-pressure convention. Brinkman damping uses $\\eta={number(mask['eta'])}$, smoothing width {number(mask['smooth'])} of the finest cell and inset {number(mask['inset'])} widths. Geometry parameters are generated from the runtime-verified case source and saved configuration. [Configuration audit](evidence/case-geometry.json), [equations and boundary treatment](METHOD.md), [prospective protocol](PROTOCOL.md).",'']

def comparison():
    names=dict(trained='Trained nonlinear',pod='Same-size POD',native='Natural polynomial',bubble='Full untrained complement',released='Released weakly compressible')
    final=C.HERE/'evidence/final-comparison.json'
    lines=['## Primary comparison','']
    if final.exists():
        panels=json.loads(final.read_text())['panels']
        for panel in panels:
            re=next(iter(panel['methods'].values()))['cold']['invocation_config']['re']
            lines+=[f"Reynolds {number(re)}, same-allocation panel `{panel['job']}`, GPU `{panel['gpu']}`. Each cold or median-warm line is one actual complete invocation, including its own force errors and evolved count. All warm samples are retained below. Force errors use the literal last complete developed period; admission also requires the unchanged stationary-cycle screen."]
            if re==95.:
                ref=json.loads((C.HERE/'evidence/reference95.json').read_text())
                lines+=[f"Re95 errors use our numerical reference, with maximum observed half-step change {percent(max(ref['single_cycle_relative_half_step_changes'].values()))} and order change {percent(max(ref['single_cycle_relative_order_changes'].values()))}. These are sensitivity observations, not rigorous physical error bounds; the reference table below gives every metric."]
            lines+=['',
                    '| Method / phase | Threshold | Drag / lift / Strouhal / pressure error | Force gate | Mean evolved unknowns | Auxiliary pressure | Seconds/unit, whole / developed | Whole-run seconds |',
                    '|---|---:|---|---|---:|---:|---|---:|']
            for method,s in panel['methods'].items():
                for phase,key in (('cold','cold'),('median warm','median_warm_invocation')):
                    if key not in s:continue
                    row=s[key];errors=row.get('single_cycle_errors') or {}
                    text=' / '.join(percent(errors.get(k)) for k in ('CD_max','CL_max','St','dp'))
                    lines.append(f"| {names.get(method,method)} / {phase} | {row['setting'].split(':')[1]} | {text} | {bool(row.get('single_cycle_force_admitted'))} | {number(row.get('mean_unknowns'))} | {number(row.get('mean_pressure_coefficients'))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} | {number(row.get('wall_seconds'))} |")
            lines+=['','| Method | Every warm seconds/unit | Median | Range | Outlier count | Full repetition set complete | All repetitions force-admitted |',
                    '|---|---|---:|---|---:|---|---|']
            for method,s in panel['methods'].items():
                if 'warm' not in s:continue
                v=s['warm'];values=', '.join(number(x) for x in v['values'])
                lines.append(f"| {names.get(method,method)} | {values} | {number(v['median'])} | {number(v['minimum'])}–{number(v['maximum'])} | {v['outlier_count']} | {s['complete']} | {s['all_force_admitted']} |")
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

def verdict():
    file=C.HERE/'evidence/verdict.json'
    if not file.exists():
        return ['The final repeated comparison and selected numerical checks are pending. No learned-leaf win is established.']
    data=json.loads(file.read_text())
    assert data['comparison_sha256']==C.sha(C.HERE/'evidence/final-comparison.json')
    lines=['The following ratios use actual cold or median-warm invocations on the same allocation. A ratio below one favors trained leaves. Both force screens, complete repetitions and exact configuration-matched time/pressure checks are required for a qualified comparison of the implemented geometry. Full finest-level and immersed-mask convergence has not been established; qualification here is not a certificate of continuum physical accuracy.','',
           '| Reynolds | Control | Phase | Trained/control evolved count | Trained/control whole-run time | Trained/control developed time | Comparison qualified |',
           '|---:|---|---|---:|---:|---:|---|']
    for p in data['panels']:
        for r in p['ratios']:
            lines.append(f"| {number(p['reynolds'])} | {r['control']} | {r['phase']} | {number(r['trained_over_control_unknowns'])} | {number(r['trained_over_control_seconds_per_unit'])} | {number(r['trained_over_control_developed_seconds_per_unit'])} | {r['comparison_qualified']} |")
    lines+=['','[Generated verdict audit](evidence/verdict.json). No wall-time ratio above mixes allocations.','']
    for p in data['panels']:
        qualified=all(v['qualified_for_comparison'] for v in p['methods'].values()) and len(p['methods'])==3
        if not qualified:
            lines.append(f"Reynolds {number(p['reynolds'])}: the primary comparison is not fully qualified; the audit identifies incomplete repetitions, failed force screens or missing/failed numerical checks. Those rows remain measurements, not a qualified speed claim.")
        elif all(p['beats_both_primary_controls'].values()):
            lines.append(f"Reynolds {number(p['reynolds'])}: trained leaves beat both primary controls in evolved count and whole-run time in both phases. A learned-leaf win still requires the full untrained-complement control.")
        else:
            lines.append(f"Reynolds {number(p['reynolds'])}: trained leaves do not beat both same-solver primary controls in evolved count and whole-run time in both phases. No learned-leaf win is established.")
    lines+=['','The cited Basilisk rows use a different CPU and do not meet all four declared force targets. The cited finite-element timing workload is separate from its accuracy row. These sources do not establish a tree-versus-Basilisk/finite-element speedup at equal force accuracy. The retained weakly compressible A100 row is contextual unless explicitly rerun in the same allocation.']
    return lines

def geometry_limitations():
    return ['## Limits of the geometry verification','',
        'The force errors measure agreement with the published benchmark at the recorded immersed geometry. Full trajectories check time steps and pressure accuracy; the retained polynomial order comparison is an additional sensitivity observation. The finest surface level and the inset/smoothing prescription have not both been independently refined in this solver. The released solver\'s mask comparisons belong to a different formulation and cannot fill that gap. Thus the current force/time/pressure admission supports comparisons of these representations within the same implemented equations and geometry, while complete spatial and immersed-boundary convergence remains open. No fully geometry-converged physical-accuracy claim is made.','']

def references():
    file=C.HERE/'evidence/reference95.json'
    if not file.exists():return []
    ref=json.loads(file.read_text());assert ref['qualified_reference']
    source=C.HERE/ref['source_evidence'] if not ref['source_evidence'].startswith('nonlinear/') else C.LANE/ref['source_evidence']
    assert C.sha(source)==ref['source_evidence_sha256']
    primary=json.loads((C.HERE/'evidence/cycmp0110-forces.json').read_text())['rows'][0]['reference']
    lines=['## Force references and held-out numerical uncertainty','',
           'Re100 uses the fixed DFG benchmark imported by each recorded invocation. Re95 uses an independently generated polynomial numerical reference, qualified by complete half-step and order trajectories with tight CG. The order comparison also changes step factor and keeps the same finest immersed geometry; its observed difference is a sensitivity envelope. It does not establish a rigorous physical error bound. Every held-out error is conditional on this numerical reference. [Reference JSON](evidence/reference95.json), [audited complete trajectories](evidence/cyref9508-forces.json).','',
           '| Quantity | Re100 benchmark | Re95 last-period reference | Re95 half-step change | Re95 order change |',
           '|---|---:|---:|---:|---:|']
    for key in ('CD_max','CL_max','St','dp'):
        lines.append(f"| {key} | {number(primary[key])} | {number(ref['single_cycle_statistics'][key])} | {percent(ref['single_cycle_relative_half_step_changes'][key])} | {percent(ref['single_cycle_relative_order_changes'][key])} |")
    lines+=['','Re95 configurations and online source/weight hashes were frozen before any reduced held-out score. The original grid and its Re100-only frontier expansion are both retained. Re95 outcomes cannot choose weights, thresholds, steps or pressure backend. The reference only scores completed outputs; the online mesh uses the evolving solution. [Original freeze](plans/re95-freeze.json), [frontier expansion](plans/re95-frontier-freeze.json), [argument/source validation](evidence/frozen-plan-validation.json).','']
    return lines

def diagnostics():
    profile=C.HERE/'evidence/target-profiles.json';counts=C.HERE/'evidence/target-counts.json'
    if not profile.exists() or not counts.exists():return []
    p=json.loads(profile.read_text());c=json.loads(counts.read_text());assert c['accepted']
    ev=C.HERE/'evidence/cycmp0110-forces.json';assert p['evidence_sha256']==c['evidence_sha256']==C.sha(ev)
    lines=['## Recorded online work and count audit','',
           'This diagnostic uses every cold invocation of the original target-force panel, rather than retiming individual kernels. Advance includes velocity/pressure solves, complete weak coupling and coordinate rates. Adaptation includes prediction, fitting, selection, transfer and new geometry/factors. Other work includes diagnostics, decoding for step selection and output retention. These categories do not isolate neural inference. [Clock decomposition](evidence/target-profiles.json).','',
           '| Invocation | Advance fraction | Adaptation fraction | Other fraction | Initialization/configuration fraction | Active enriched-leaf fraction | Trained/POD coordinate fraction of evolved state |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for v in p['rows']:
        init=(v['initial_seconds']+v['configuration_seconds'])/v['whole_seconds']
        lines.append(f"| {v['key']} | {percent(v['advance_fraction'])} | {percent(v['adapt_fraction'])} | {percent(v['other_fraction'])} | {percent(init)} | {percent(v['active_leaf_fraction'])} | {percent(v['latent_fraction'])} |")
    lines+=[f"\nIndependent integration of retained leaf/type-change events agrees with the solver's whole-run evolved-count accumulator to a maximum relative difference of {number(max(v['relative_difference_from_solver_count'] for v in c['rows']))}. This counts every active time-updated bulk and enrichment coefficient. The incompressibility constraints are not subtracted from the bulk count. Inactive latent buffers, reconstructed fields and pressure are auxiliary. [Count audit](evidence/target-counts.json).",'',
            '| Invocation | Whole-run mean evolved count | Developed-window mean evolved count | Whole / developed auxiliary pressure count |',
            '|---|---:|---:|---|']
    for v in c['rows']:
        lines.append(f"| {v['key']} | {number(v['whole_mean_unknowns'])} | {number(v['developed_mean_unknowns'])} | {number(v['whole_mean_pressure_coefficients'])} / {number(v['developed_mean_pressure_coefficients'])} |")
    proof=C.HERE/'evidence/trained-target-leaves.json'
    if proof.exists():
        v=json.loads(proof.read_text());fig=C.HERE/'figures/trained-target-leaves.png';assert C.sha(fig)==v['figure_sha256']
        lines+=['','![Actual trained wake leaves and reconstructed velocity/vorticity](figures/trained-target-leaves.png)','',
                f"This retained, force-screened trained trajectory has {v['final_trained_leaves']} active learned leaves in its final snapshot, all inside the declared wake/shear-layer region. Green outlines mark active trained leaves; walls and the immersed surface remain polynomial. Snapshot counts illustrate placement; the tables use physical-time means. The full state, nonzero coordinate norm, model hash and image provenance are in [the figure audit](evidence/trained-target-leaves.json)."]
    return lines+['']

def training():
    file=C.HERE/'models/provenance.json'
    if not file.exists():return []
    p=json.loads(file.read_text());assert p['evidence_audit']['accepted']
    assert C.sha(C.HERE/'models/selected.pkl')==p['model_sha256']
    selected=p['selection']['selected'];q,b,k=selected['q'],selected['base'],selected['k']
    d=complement(q,b)[0].shape[1];low=2*b*b
    lines=['## Independent training and the actual leaf states','',
        f"The selected shared decoder has {q} coefficients per axis in its output (degree {q-1}), {b} per axis in its low space (degree {b-1}) and {k} learned coordinates. Each active trained leaf evolves {low} bulk velocity coefficients plus {k} trained coordinates, totaling {low+k}. Same-size POD has the same total. The full untrained polynomial-complement control instead evolves {d} enrichment coordinates, totaling {low+d}. Pressure, reconstructed quadrature fields, fixed constraint matrices and learned weights are auxiliary storage, not hidden evolved coordinates.",'',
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
    lines=['## Threshold sweeps and coverage','',
           'Every completed primary threshold point is included, including failed force or stationarity gates; optional low-format controls are identified in the committed index. Force errors below use the literal last complete period in the assessment window. Rows that fail stationarity have provisional window estimates. Admission also requires the unchanged stationary-cycle gate shown later. Costs, counts and force errors in each row come from that same full invocation. Timing comparisons are valid only among rows of the same job; selected settings will be remeasured together. Unknowns are physical-time means of active time-updated velocity and enrichment coefficients. Pressure coefficients are auxiliary and listed separately. The enriched polynomial control is the full untrained complement; natural polynomial uses the original polynomial implementation with the same equations, pressure backend and step schedule.','',
           '| Job / Reynolds | Method | Status | Threshold | Drag / lift / Strouhal / pressure error | Force gate | Mean evolved unknowns | Mean auxiliary pressure | Mean enriched leaves | Cold seconds/unit, whole / developed | Whole-run seconds |',
           '|---|---|---|---:|---|---|---:|---:|---:|---|---:|']
    count=0
    coverage=C.HERE/'evidence/threshold-coverage.json'
    if coverage.exists():
        data=json.loads(coverage.read_text())
        index=next(i for i,v in enumerate(lines) if v.startswith('| Job / Reynolds'))
        progress=['| Reynolds | Primary method | Threshold | Coverage |','|---:|---|---:|---|']
        for v in data['primary_grid']+data.get('held_out_grid',[]):progress.append(f"| {number(v.get('reynolds',100.))} | {v['method']} | {number(v['threshold'])} | {v['coverage']} |")
        progress+=['','Coverage records whether a full trajectory completed; force admission is shown separately. Unrun points, numerical failures and deliberately interrupted optional controls remain identified. Full details and every additional frontier point follow. [Generated coverage audit](evidence/threshold-coverage.json).','']
        lines[index:index]=progress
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
            re=row.get('invocation_config',data['config'])['re']
            lines.append(f"| {job['name']} / {number(re)} | {method} | {row['status']} | {tol} | {error} | {bool(row.get('single_cycle_force_admitted'))} | {number(row.get('mean_unknowns'))} | {number(pressure)} | {number(row.get('mean_reduced_leaves',0))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} | {number(row.get('wall_seconds'))} |")
    if not count:lines.append('| Pending | — | — | — | — | — | — | — | — | — | — |')
    lines+=['','The full planned ladder is recorded in [the committed index](plans/compare100.json). A coarse row that misses lift cannot support a speed claim, even if its drag is accurate. Thresholds can differ for the final matched-accuracy comparison, according to the prospective coarsest-qualified rule.','']
    return lines

def sensitivities():
    lines=['## Retained numerical sensitivity checks','',
           'These tables compare force statistics, not wall times across jobs. Each base and check points to an audited complete invocation. Selected settings require both stationary and literal-period statistic changes to pass. Original scaffold certificates retain their original stationary definition and do not substitute for selected trained/POD checks.','',
           '| Check / base / estimator | Drag change | Lift change | Strouhal change | Pressure change | Both force tiers pass | Joint change gate passes |',
           '|---|---:|---:|---:|---:|---|---|']
    found=False
    for file in sorted((C.HERE/'evidence').glob('*sensitivity.json')):
        r=json.loads(file.read_text())
        for check in r.get('checks',[]):
            found=True;changes=check['relative_statistic_changes'];base=check['base']
            label=f"{check['kind']} / {base.get('panel') or base['key']}"
            for estimator,values in (('stationary',changes),('literal period',check.get('single_cycle_relative_statistic_changes'))):
                if values is None:continue
                lines.append('| '+label+' / '+estimator+' | '+' | '.join(percent(values[k]) for k in ('CD_max','CL_max','St','dp'))+f" | {check['both_force_admitted']} | {check['qualified']} |")
    if not found:lines.append('| Pending | — | — | — | — | — | — |')
    return lines+['']
