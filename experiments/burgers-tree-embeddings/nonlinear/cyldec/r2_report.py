"""Generate the replacement-leaf report directly from retained evidence."""
import common as C
import json,shutil
from pathlib import Path

def number(x):return '—' if x is None else f'{x:.6g}'
def percent(x):return '—' if x is None else f'{100*x:.5g}%'
inputs={}
def read(name):
    path=C.HERE/name
    if not path.exists():return None
    inputs[name]=C.sha(path);return json.loads(path.read_text())
def errors(row):return ' / '.join(percent((row.get('single_cycle_errors') or {}).get(k)) for k in ('CD_max','CL_max','St','dp'))

def main():
    accounting=read('evidence/accounting.json');index=read('evidence/r2-target-index.json') or dict(jobs=[],finished=False)
    overrun=read('evidence/r2-budget-overrun.json')
    if overrun:assert overrun['final_conservatively_charged_seconds']==accounting['allocated_gpu_seconds']
    comparison=read('evidence/r2-comparison.json')
    complete_panels=bool(comparison and {p['reynolds'] for p in comparison['panels']}=={95.,100.} and all(m['complete'] for p in comparison['panels'] for m in p['methods'].values()))
    provisional=('Both full repeated target panels are retained. Numerical qualification remains provisional while the final scheduled check is pending.' if complete_panels else 'Provisional research record: trained replacement leaves are implemented and validated independently; developed target comparisons and final qualification are still pending.')
    old=C.HERE/'ROUND1_REPORT.md'
    if not old.exists():
        old.write_text('Historical generated snapshot, superseded by the replacement-leaf experiment in REPORT.md. Its old open-work statements are preserved as history.\n\n'+(C.HERE/'REPORT.md').read_text())
    lines=['# Trained replacement leaves on the cylinder','',
        ('Final retained comparison. The budget overrun, missing qualification and unexecuted prospective settings are explicit below.' if overrun else 'Final retained comparison under the recorded compute ceiling. Missing qualification and unexecuted prospective settings remain explicit.') if index.get('finished') else provisional,
        '', 'The solver advances incompressible weak DG momentum with a compatible non-periodic tree pressure projection. Trained coordinates replace velocity coefficients inside wake leaves; analytically imposed pressure directions are evolved and counted separately. A shared trained map supports the recorded active coordinate sizes. Equal-size POD gets the identical size ladder and optimal fitting-donor modes in each constrained space. The full untrained field and both same-implementation and natural polynomial solvers are controls. [Formulation](R2_METHOD.md), [prospective protocol and amendments](R2_PROTOCOL.md), [running log](NOTES.md).','',
        r'On a replacement leaf, $u_\ell=F_{s_\ell}a_\ell+E P_{s_\ell}d_\theta(z_\ell,c_\ell)$. Actual coarse/fine pressure coupling satisfies $D_\ell E P_{s_\ell}=0$. Additional fixed subface directions count as evolved state. Inactive fixed and latent padding must stay exactly zero. Viscosity/body damping in the fixed/native space is implicit; learned coordinates use their weak tangent rate. Pressure factors, solves and host/device transfers are charged. Full fields are reconstructed for each weak flux evaluation; the current implementation is not hyper-reduced. The common-engine polynomial row inherits decoder-order quadrature, while the optimized natural-polynomial row uses native-order quadrature. They qualify against forces separately; their contrast does not isolate kernel cost at fixed quadrature.','',
        '## Scope and force references','',
        'Re100 is excluded from fitting and is used for numerical configuration/threshold development. Re95 is excluded from fitting and configuration selection. Donors Re90/110 fit weights and POD; Re80 is reused for model and numerical validation. The selection chronology includes measured amendments before any replacement-leaf target score, rather than presenting the first proxy as the final rule.','',
        'Re100 uses the published DFG constants. Re95 uses the retained numerical reference below. Its order comparison also changes time-step factor and retains the same finest immersed geometry; the differences are sensitivity observations, not rigorous error bounds. Every Re95 error is conditional on this reference.','',
        '| Quantity | Re100 benchmark | Re95 literal-period reference | Re95 half-step change | Re95 order change |',
        '|---|---:|---:|---:|---:|']
    ref=read('evidence/reference95.json');case=read('evidence/case-geometry.json')
    assert C.sha(C.LANE/case['source'])==case['source_sha256']
    from bench import cylinder_case as CY
    for key,val in CY.REFERENCE.items():lines.append(f"| {key} | {number(val)} | {number(ref['single_cycle_statistics'][key])} | {percent(ref['single_cycle_relative_half_step_changes'][key])} | {percent(ref['single_cycle_relative_order_changes'][key])} |")
    lines+=['',f"Channel {number(case['lengths'][0])} by {number(case['lengths'][1])}; cylinder diameter {number(case['diameter'])}, center {tuple(case['center'])}; roots {case['roots']}, maximum level {case['maximum_level']}. Inflow maximum/mean {number(case['maximum_inflow'])}/{number(case['mean_inflow'])}. Immersed mask: damping time {number(case['mask']['eta'])}, smooth width {number(case['mask']['smooth'])} finest cells, inset {number(case['mask']['inset'])} widths."]
    lines+=['', 'All four relative errors must pass the declared one-percent tier under both stationary-cycle and literal last-period estimators. Period and amplitude drift must each be below the protocol limits. Final selected rows need a full halved-step and independent tight-CG pressure trajectory, with both estimators meeting the numerical-change gate. Direct pressure has no iterative tolerance. Full finest-surface and inset/smoothing refinement has not been established; benchmark agreement does not certify continuum or immersed-geometry convergence.','',
        '## Selected same-allocation comparison','',
        'Mean evolved counts integrate active coordinates over physical time. Reported learned fractions divide integrated learned count by integrated total count in the stated region; area coverage is separate.','']
    for entry in index['jobs']:
        evidence=read(f"evidence/{entry['name']}-r2.json")
        definitions=[row['wake_region_definition'] for row in evidence.get('rows',[]) if row.get('kind')=='trained' and row.get('wake_region_definition')] if evidence else []
        if definitions:
            lines += ['Reported wake fractions use this interior region: '+definitions[0]+' Body, wall and outlet strips remain in the full-state count.','']
            break
    if comparison:
        for panel in comparison['panels']:
            conditional=(f" Re95 errors are conditional on the numerical reference; its observed maximum order sensitivity is {percent(max(ref['single_cycle_relative_order_changes'].values()))}." if panel['reynolds']==95. else '')
            lines += [f"Re{number(panel['reynolds'])}, `{panel['job']}`; verified timing isolation: {panel['timing_isolation_verified']}. Each line couples forces, counts and cost from one actual complete invocation. Warm is the actual invocation at the median whole-run warm cost, not a force/cost splice."+conditional,'',
                '| Method / phase / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed; pressure whole | Learned full / wake fraction | Whole seconds | Whole / developed seconds per unit | Fully qualified |',
                '|---|---|---|---|---:|---|---|']
            for kind,method in panel['methods'].items():
                for phase in ('cold','median_warm_invocation'):
                    row=method[phase]
                    if row is None:continue
                    phase_label='cold' if phase=='cold' else 'median warm'
                    frac=percent(row.get('learned_coordinate_fraction'))+' / '+percent(row.get('wake_reduced_coordinate_fraction') if kind=='trained' else None)
                    lines.append(f"| {kind} / {phase_label} / {row['setting']} / {number(row['invocation_config']['dt_factor'])} | {errors(row)} | {number(row.get('mean_unknowns'))} / {number(row.get('developed_counts',{}).get('mean_unknowns'))}; {number(row.get('mean_pressure_coefficients'))} | {frac} | {number(row.get('wall_seconds'))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} | {method['qualified']} |")
            lines += ['','| Trained / control, phase | Evolved count ratio | Whole-startup time ratio | Developed time ratio | Matched qualification |','|---|---:|---:|---:|---|']
            for row in panel['ratios']:lines.append(f"| {row['control']}, {row['phase']} | {number(row['trained_over_control_unknowns'])} | {number(row['trained_over_control_whole_time'])} | {number(row['trained_over_control_developed_time'])} | {row['qualified']} |")
            lines+=['','Ratios below one favor trained leaves. Only ratios marked with matched qualification support an equal-accuracy, numerically qualified comparison; the others are descriptive and establish no win. Separate timing arrays, outlier counts and every failed threshold appear below.','']
            learned_row=panel['methods']['trained']['median_warm_invocation']
            if learned_row:
                whole=learned_row['event_replayed_whole_counts'];late=learned_row['developed_counts']
                lines += [f"The trained median-warm whole-state means are native {number(whole['mean_native_unknowns'])}, fixed on trained leaves {number(whole['mean_fixed_reduced_unknowns'])}, and learned {number(whole['mean_reduced_coordinates'])}. The developed-window means are {number(late['mean_native_unknowns'])}, {number(late['mean_fixed_reduced_unknowns'])}, and {number(late['mean_reduced_coordinates'])}, respectively. All three categories count as evolved state.",'']
            lines+=['| Actual median-warm invocation | Configuration / initialization seconds | Advance seconds | Adaptation, fits and rebuild seconds | Other measured seconds |','|---|---:|---:|---:|---:|']
            for kind,method in panel['methods'].items():
                row=method['median_warm_invocation'];parts=row.get('timing_components_seconds') if row else None
                if parts:lines.append(f"| {kind} | {number(parts['configuration'])} / {number(parts['initialization'])} | {number(parts['batched_time_advances'])} | {number(parts['adaptation_fits_and_rebuilds'])} | {number(parts['other_measured_overhead'])} |")
            lines+=['','Advance clocks include pressure/velocity solves; adaptation clocks include fitting and operator rebuilds. Other measured overhead includes reconstruction outside advances, diagnostics, callbacks and retained output. These disjoint components add to the same invocation’s whole-run clock. POD and the full untrained control share the frame/Gram source path with trained leaves. No explicit constant-frame cache is implemented; the compiler may move constant work outside the step loop, and this has not been profiled. No timing gap is attributed to this source pattern; the measured comparison describes the complete implementation. The optimized natural-polynomial control is retained alongside the common engine.','']
    else:lines+=['Complete repeated target comparisons are still pending. No provisional target observation is promoted into a final row.','']
    figures=read('evidence/r2-figure-inputs.json')
    required_figures={'figures/r2-frontier.png','figures/r2-repeated-timings.png'}
    if (comparison and figures and required_figures.issubset(figures.get('outputs',{}))
        and figures['sources'].get('evidence/r2-comparison.json')==C.sha(C.HERE/'evidence/r2-comparison.json')
        and all(C.sha(C.HERE/p)==v for p,v in figures['sources'].items())
        and all(C.sha(C.HERE/p)==v for p,v in figures['outputs'].items())):
        lines+=['![Complete force/count frontier](figures/r2-frontier.png)','',
            'Open markers fail a joint force gate. Failed trajectories remain in the tables and have no invented plotting position.','',
            '![Same-allocation repeated complete-startup timings](figures/r2-repeated-timings.png)','',
            'Timing dots retain every warm observation; hollow circles are cold. Hatched bars fail the joint force screen; other bars still need the numerical qualification shown in the tables. Timing comparisons apply within each named allocation.','']
        for panel in comparison['panels']:
            picture=f"figures/r2-tree-re{panel['reynolds']:g}.png"
            if picture in figures['outputs']:lines += [f"![Terminal trained tree and reconstructed field at Re{panel['reynolds']:g}]({picture})",'']
    lines += [
        '## Independent training and selection','',
        '| Training panel | Candidate | Genuine relative parameter change | Validation objective | Model SHA256 |',
        '|---|---|---:|---:|---|']
    full=read('evidence/cyr2train22-audit.json')
    if full:
        assert full['evidence_audit']['accepted']
        for row in full['models']:lines.append(f"| cyr2train22 | {row['name']} | {number(row.get('parameter_relative_change'))} | level-wise retained | `{row.get('model_sha256','—')}` |")
    train=read('evidence/cyr2nest26-validation.json')
    if train:
        for row in train['models']:lines.append(f"| cyr2nest26 | {row['name']} | {number(row.get('parameter_relative_change'))} | {number(row.get('validation_mse'))} | `{row.get('model_sha256','—')}` |")
    lines+=['','The nested candidates are explicitly trained with inactive coordinate masks and legal interface projections. The constant-rank candidates come from the earlier full-field fit. POD is fitted only on the fitting donors, inside the exact admissible basis, and is optimal for the same normalized high-field reconstruction objective used in training. This is not a claim of globally optimal physical-field error. Network weights, fixed matrices and POD modes are auxiliary storage. State counts include every active fixed and learned coefficient without subtracting incompressibility constraints. [Full-field training audit](evidence/cyr2train22-audit.json), [nested training audit](evidence/cyr2nest26-validation.json).','']
    provenance=read('models/r2_provenance.json')
    if provenance:
        counts=[f+k for f in provenance['fixed_count_by_pattern'] for k in provenance['rank_options'] if k>f]
        lines+=[f"Frozen trained choice `{provenance['selected']}`: {provenance['q']} modal functions per axis (degree {provenance['q']-1}), width {provenance['width']}, active coordinate choices {provenance['rank_options']}. Each accepted trained leaf evolves its actual fixed count plus the selected learned count, totaling {min(counts)}–{max(counts)} coordinates over supported interface patterns. It does not retain the native {provenance['native_velocity_coefficients']}-coefficient block. Unused entries in padded buffers remain zero. Weights and base matrices are byte-identical to the original donor-training artifact; only the optimal POD control and wrapper metadata were rebuilt. [Frozen weight provenance](models/r2_provenance.json).",'']
    selection=read('evidence/cyr2nval27-validation.json')
    if selection:
        lines += [selection['rule'],'','| Candidate | Status/rejection | Geometric mean validation count | Rank choices |','|---|---|---:|---|']
        for row in selection['candidates']:lines.append(f"| {row['name']} | {row['status']} / {', '.join(row.get('rejections',[])) or 'none'} | {number(row.get('count_score'))} | {row['rank_options']} |")
        lines+=['',f"Selected donor artifact: `{selection.get('selected')}`. Its independent step choices are retained below; these startup runs do not qualify developed forces.",'',
            '| Method/option | Stable field gate | Difference from own baseline | Post-startup seconds/unit | Step factor |', '|---|---|---:|---:|---:|']
        for row in selection.get('step_options',[]):lines.append(f"| {row['kind']} / {row['panel']} | {row['eligible']} | {percent(row['gap'])} | {number(row['cost'])} | {number(row['dt_factor'])} |")
    else:lines+=['Final donor-only nested selection is pending. The constant-rank fallback and every intermediate selection remain retained. No target result is inferred from validation reconstruction.','']
    lines+=['## Algebra and equilibrium verification','',
        'Synthetic mixed-interface tests verify the actual weak operator and pressure kernel. No-body Poiseuille tests exercise adaptation and zero padding. These local correctness fixtures do not qualify cylinder forces or supply table timings. The short genuine trained smoke uses the rejected nested-width candidate and is explicitly identified; final model qualification comes from its complete target invocations.','',
        '| Fixture | Status | Relative field/operator error | Pressure residual | Maximum learned pressure action | Inactive state |','|---|---|---:|---:|---:|---:|']
    fixture=read('evidence/r2-linear-fixture.json')
    if fixture:lines.append(f"| [Coarse/fine weak operator](evidence/r2-linear-fixture.json) | {fixture['status']} | {number(fixture['weak_diffusion_relative_gap'])} | {number(fixture['pressure_residual'])} | {number(fixture['pressure']['learned_pressure_kernel_max'])} | {number(fixture['inactive_coordinate_max'])} |")
    for filename,label in [('r2-interface-smoke.json','Full untrained interface'),('r2-nested-smoke.json','Variable-rank POD / direct pressure'),('r2-nested-cg-smoke.json','Variable-rank POD / tight tree CG'),('r2-nested-trained-smoke.json','Genuine nested-width candidate')]:
        fixture=read('evidence/'+filename)
        if fixture:
            info=fixture['statistics'];inactive=fixture.get('inactive_latent_max',fixture.get('inactive_fixed_coordinate_max'))
            lines.append(f"| [{label}](evidence/{filename}) | {fixture['status']} | {number(fixture['relative_equilibrium_error'])} | {number(info['poisson_residual_max'])} | {number(info['learned_pressure_kernel_max'])} | {number(inactive)} |")
    replay=read('evidence/r2-validation-state-replay.json')
    if replay:lines+=['',f"Independent NumPy decoder/constraint replay of the frozen model’s retained Re80 validation field has relative error {number(replay['relative_field_replay_error'])}. All inactive fixed/native-latent/rank coordinates are zero; the minimum active learned-minus-fixed dimension is {replay['minimum_learned_minus_fixed']}. This is a reconstruction audit, not a target force or timing observation."]
    primary=read('evidence/r2-primary-state-replay100.json')
    if primary:
        assert primary['passed'] and primary['jax_used'] is False
        assert C.sha(C.HERE/primary['base']['file'])==primary['base']['sha256']
        assert C.sha(C.HERE/'models/selected_r2.pkl')==primary['model_sha256']
        lines+=['',f"The accepted selected primary Re{number(primary['reynolds'])} terminal state independently replays in NumPy with relative field error {number(primary['relative_field_replay_error'])}; every inactive entry is zero and the minimum learned-minus-fixed dimension is {primary['minimum_learned_minus_fixed']}. Its terminal learned coordinate fraction is {percent(primary['final_learned_full_fraction'])} of the full state and {percent(primary['final_learned_wake_fraction'])} of the interior wake state. Learned energy is {percent(primary['terminal_learned_fraction_of_total_wake_kinetic_energy'])} of total wake kinetic energy and {percent(primary['terminal_learned_fraction_of_within_leaf_nonmean_wake_energy'])} of within-leaf nonmean wake energy. These are post-regrid terminal observations, not time means or a warm timing row; the nonmean energy definition depends on the mesh. [Primary replay audit](evidence/r2-primary-state-replay100.json)."]
        if 'nonlinear_branch_relative_field_norm' in primary:
            lines += [f"After the actual interface projection, the nonlinear residual branch has {percent(primary['nonlinear_branch_relative_field_norm'])} of the complete learned field norm; the stored linear skip has {percent(primary['linear_skip_relative_field_norm'])}. These components overlap, so their squared norm ratios are not additive energy shares. This diagnostic changes no selection or learned-win criterion."]
    replay=read('evidence/r2-state-replay.json')
    if replay:
        assert comparison and replay['comparison_sha256']==C.sha(C.HERE/'evidence/r2-comparison.json'),'Regenerate state replay after changing the comparison'
        assert replay['model_sha256']==C.sha(C.HERE/'models/selected_r2.pkl')
        assert replay['passed'] and replay['numpy_replay'] and replay['jax_used'] is False
        lines+=['','| Terminal trained state / phase | NumPy field replay error | Learned full / wake coordinate fraction | Learned share of total / within-leaf nonmean wake energy | Nonlinear residual / learned field norm |','|---|---:|---|---|---|']
        for row in replay['rows']:lines.append(f"| Re{number(row['reynolds'])} / {row['phase']} | {number(row['relative_field_replay_error'])} | {percent(row['final_learned_full_fraction'])} / {percent(row['final_learned_wake_fraction'])} | {percent(row['terminal_learned_fraction_of_total_wake_kinetic_energy'])} / {percent(row['terminal_learned_fraction_of_within_leaf_nonmean_wake_energy'])} | {percent(row.get('nonlinear_branch_relative_field_norm'))} |")
        lines+=['','These are terminal post-regrid values, separate from whole/developed time means. Total wake energy includes velocity means; within-leaf nonmean energy subtracts each leaf’s own mean and depends on the mesh. Neither energy ratio substitutes for the learned-win criterion.']
    lines+=['','## Complete target observations','',
        'Each force/count/time row is one complete solver invocation. Cold means its first solve including compilation and setup; warm means a fresh full startup solve after compilation. All repetitions are retained. Timing comparisons are valid only within one explicitly named uncontended A100 allocation. Missing or failed observations stay visible. Scalar errors below the force tier can still fail the fixed cycle-stability gate; the period and amplitude spread columns expose that distinction.','']
    for entry in index['jobs']:
        name=entry['name'];result=read(f'evidence/{name}-r2.json')
        if not result:lines += [f"`{name}`: pending collection/analysis.",''];continue
        assert result['evidence_audit']['accepted']
        lines += [f"### {name}: {entry.get('purpose','comparison')}",'',f"GPU: `{result['meta']['gpu']}`; source `{result['meta']['commit']}`.",'',
            '| Method / threshold / repetition / step factor | Status | Drag / lift / frequency / pressure errors | Joint force gate | Period / cycle-amplitude spread | Mean evolved whole / developed; pressure whole | Learned fraction: full / wake | Whole seconds | Seconds/unit: whole / developed |',
            '|---|---|---|---|---|---|---|---:|---|']
        for row in result['rows']:
            method=row.get('kind','natural polynomial');phase='cold' if row['repeat']==0 else f"warm {row['repeat']}"
            frac=percent(row.get('learned_coordinate_fraction'))+' / '+percent(row.get('wake_reduced_coordinate_fraction') if method=='trained' else None)
            lines.append(f"| {method} / {row['setting']} / {phase} / {number(row['invocation_config'].get('dt_factor'))} | {row['status']} | {errors(row)} | {row.get('joint_force_admitted',False)} | {percent(row.get('statistics',{}).get('period_spread'))} / {percent(row.get('statistics',{}).get('cycle_amplitude_spread'))} | {number(row.get('mean_unknowns'))} / {number(row.get('developed_counts',{}).get('mean_unknowns'))}; {number(row.get('mean_pressure_coefficients'))} | {frac} | {number(row.get('wall_seconds'))} | {number(row.get('seconds_per_time'))} / {number(row.get('developed_seconds_per_time'))} |")
        lines+=['']
        if result.get('fallback_decision'):
            fallback=result['fallback_decision'];lines += [f"Prospective POD stability-repair rule: {fallback['rule']} Actual rerun thresholds: {fallback['thresholds_to_rerun']}. These target-informed step repairs use fixed donor-only weights; the original unstable rows stay retained.",'']
        for row in result['rows']:
            if row['status']!='ok':lines += [f"Failure `{row['key']}`: `{row.get('error','incomplete invocation')}`; last observed time {number(row.get('last_observed_time'))}."]
            if row.get('last_observed_time_note'):lines += [row['last_observed_time_note']]
        for row in result['rows']:
            if row.get('kind')=='trained' and row.get('developed_counts'):
                whole=row['event_replayed_whole_counts'];late=row['developed_counts'];activity=row.get('coordinate_energy_diagnostic')
                lines += [f"Trained `{row['setting']}` repetition {row['repeat']}: whole/developed learned coordinate fraction {percent(whole['reduced_coordinate_fraction'])}/{percent(late['reduced_coordinate_fraction'])}; wake learned coordinate fraction {percent(whole['wake_reduced_coordinate_fraction'])}/{percent(late['wake_reduced_coordinate_fraction'])}; wake area coverage {percent(whole['wake_reduced_area_fraction'])}/{percent(late['wake_reduced_area_fraction'])}. Wake denominators include native fine leaves at every level."]
                if activity:lines += [f"Its sampled median learned share of nonmean field energy on trained leaves is {percent(activity['median_reduced_field_share_of_nonmean_energy_on_reduced_leaves'])}. This excludes native wake leaves and is not a whole-wake energy fraction."]
        for row in result.get('repetition_summaries',[]):
            warm=row.get('warm')
            if warm:lines += [f"Warm `{row['kind']}` `{row['setting']}`: all samples {warm['values']}; median {number(warm['median'])}, range {number(warm['minimum'])}–{number(warm['maximum'])}, outliers {warm['outlier_count']}. No sample was discarded."]
        lines+=['']
    native=read('evidence/r2-retained-native-sweep.json')
    if native:
        lines+=['### Complete retained natural-polynomial ladder','',native['note'],'',
            '| Allocation / threshold | Drag / lift / frequency / pressure errors | Joint one-percent force gate | Mean evolved count | Own cold seconds/unit |','|---|---|---|---:|---:|']
        for row in native['rows']:lines.append(f"| {row['retained_job']} / {row['setting']} | {errors(row)} | {row['joint_force_admitted']} | {number(row['mean_unknowns'])} | {number(row['seconds_per_time'])} |")
        lines+=['']
    checks=read('evidence/r2-sensitivity.json')
    lines+=['## Qualification and verdict','']
    if checks:
        lines+=['| Reynolds / method / check | Both force screens | Largest stationary change | Largest literal-period change | Actual pressure residual / requested tolerance | Exact configuration/source match | Qualified |','|---|---|---:|---:|---|---|---|']
        for row in checks['checks']:
            stationary=list(row['stationary_changes'].values());literal=list(row['literal_changes'].values())
            lines.append(f"| {row['reynolds']} / {row['kind']} / {row['check']} | {row['both_force_admitted']} | {percent(max(stationary) if all(v is not None for v in stationary) else None)} | {percent(max(literal) if all(v is not None for v in literal) else None)} | {number(row.get('check_poisson_residual_max'))} / {number(row.get('requested_poisson_tolerance'))} | {row['configuration_matched']} | {row['qualified']} |")
    verdict=read('evidence/r2-verdict.json')
    lines += [verdict['plain_verdict'] if verdict else 'No learned-leaf win is established. Full target observations, selected checks and repeated same-allocation comparisons remain pending.','',
        'The cited Basilisk rows do not meet the complete force tier, and FE timing is a separate workload from its accuracy measurement. These sources do not establish a tree-over-classical speedup at equal force accuracy.','',
        '## Cited context: separate hardware and protocols','',
        'These are retained citations, not same-allocation reruns unless identified above. Force errors are signed source percentages. [Released results](../../release/adaptive-patch-tree/results/RESULTS.md).','']
    baseline=read('evidence/cited_baselines.json')['table_rows'];header=baseline[:2]
    for title,prefix in [('Released tree: retained A100 allocations','| Adaptive patch tree,'),('Basilisk: one CPU core','| Basilisk adaptive mesh,'),('Body-fitted FE: Re100 accuracy only','| Finite elements,')]:
        lines+=['### '+title,'']+header
        for text in baseline:
            if not text.startswith(prefix):continue
            if prefix=='| Finite elements,':
                cells=[x.strip() for x in text.strip('|').split('|')];cells[-2:]=['unpaired','unpaired'];text='| '+' | '.join(cells)+' |'
            lines.append(text)
        lines+=['']
    audit=read('evidence/baseline-audit.json');protocol=read('evidence/cited-protocol.json')
    lines += [f"The released FE normalization {number(audit['reported_fe_seconds_per_unit'])} seconds/unit is retracted: its archived workload spans {number(audit['actual_timing_workload']['window_s'])} units, giving {number(audit['normalized_rows'][0]['warm_seconds_per_unit'])} warm seconds/unit on {audit['threads']} CPU threads at {audit['actual_timing_workload']['case']}. This time is not paired with the cited Re100 accuracy.",'',
        f"[Earlier global reduced models](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md) used different training and rollout protocols, including Re100 fitting data. Their report labels Re{protocol['development_reynolds']} as development and Re{protocol['held_out_reynolds']} as held out. Pressure-probe error is not reported; lift error below is absolute, and their state count includes algebraic pressure. {protocol['ranking_qualification']}",'']
    start=next(i for i,x in enumerate(baseline) if x.startswith('| Reduced model'));lines+=baseline[start:]+['',
        'Their short-rollout timing workload is separate from those accuracy rows and excludes the startup transient and training. Do not interpret these as like-for-like cylinder speedups.','',
        '| Archived Re105 CPU method | Cold seconds/unit | Warm seconds/unit | Field reconstruction seconds/unit |','|---|---:|---:|---:|']
    for row in audit['normalized_rows']:lines.append(f"| {row['method']} | {number(row['cold_seconds_per_unit'])} | {number(row['warm_seconds_per_unit'])} | {number(row.get('reconstruction_seconds_per_unit'))} |")
    lines+=['','## Retention, failures and compute','',
        'The incomplete fixed pressure space, function-name training failure, insufficient refinement-closure cap, synthetic covariance eigenvector mixing and rejected large time step are retained in NOTES and their raw manifests. The old enrichment-only result is historical evidence, not a learned win. [Historical generated report](ROUND1_REPORT.md). All owned terminal remote directories are removed only after checksum retention. No sealed cohort was accessed. The folder restriction excludes a canonical lab-log write.','',
        f"Charged allocation plus conservative local tests: {number(accounting['allocated_gpu_seconds']/3600)} GPU-hours of {accounting['ceiling_gpu_hours']}, snapshot {accounting['utc']}. Every allocation is listed; pending reservations are not reported as spent compute.",'',
        '| Job / ID | State | Allocated seconds | Archived source |','|---|---|---:|---|']
    for row in accounting['jobs']:lines.append(f"| {row['name']} / {row['id']} | {row.get('state','unknown')} | {row.get('elapsed_seconds',0)} | `{row['commit']}` |")
    if overrun:
        lines+=['',f"**Budget-control failure:** the unchanged conservative charge exceeds the owner ceiling by {overrun['overrun_seconds']} seconds. The final POD allocation requested {overrun['requested_time_limit_minutes']} minutes but ran {overrun['actual_allocated_seconds']} seconds. The observed cluster settings allow {overrun['cluster_over_time_limit_minutes']} minutes of overtime and {overrun['cluster_kill_wait_seconds']} seconds of shutdown time. I treated the request as a hard cutoff and did not enforce an independent cumulative cutoff. No further GPU work will run. The owned submission guard now reserves {overrun['new_scheduler_grace_reserve_seconds']} seconds per live/new job, including an extra margin; it would have rejected this reservation. [Exact accounting](evidence/r2-budget-overrun.json), [Slurm overtime policy](https://slurm.schedmd.com/slurm.conf.html#OPT_OverTimeLimit).",'']
    inventory=read('evidence/r2-execution-inventory.json')
    if inventory:
        lines+=['',f"Prospective held-out inventory: {inventory['physical_settings']} distinct physical settings, {inventory['attempted_physical_settings']} attempted and {inventory['unexecuted_physical_settings']} without a retained attempt. A complete cold-plus-warm invocation also covers its identical single-run physical setting. Failed attempts remain failures.",'']
        missing=[r for r in inventory['rows'] if not r['attempted']]
        if missing:
            lines+=['Registered settings without a retained attempt have no measured force or cost and support no conclusion.','',
                '| Unexecuted Re95 method | Threshold/specification | Step factor | Variant |','|---|---|---:|---|']
            for row in missing:lines.append(f"| {row['kind']} | {row['setting']} | {number(row['dt_factor'])} | {row['phase']} |")
    lines+=['','## Glossary','',
        'Reynolds number (Re): inertia relative to viscosity. DFG: the published cylinder benchmark. Drag/lift (CD_max/CL_max): peak force along/across the channel. Strouhal (St): dimensionless shedding frequency. Pressure difference (dp): front-minus-back cylinder probe pressure at half a shedding period. Cycle/period: one complete vortex-shedding oscillation. Literal period: the last complete developed interval. Stationarity: small changes between successive cycles. Period spread: range of cycle lengths divided by their mean. Cycle-amplitude spread: largest range divided by mean magnitude among per-cycle peak drag, peak lift and midperiod pressure. Relative error: difference divided by reference magnitude. Absolute error: difference without division.','',
        'Leaf: one active rectangle of the quadtree. Rank: the number of active reduced coordinates. A setting p:t:L gives native polynomial degree, representation threshold and maximum tree level; the released setting adds Mach number. Modal count q is one greater than polynomial degree. Native/polynomial: directly evolved polynomial velocity coefficients. Decoder/encoder: learned maps from/to coordinates. Nested: the runtime supports several active coordinate counts; the selected model can use a single rank, and inactive entries are zero. POD: optimal linear modes from the same donors. Bubble: the full untrained admissible field control. Poly: polynomial leaves through the common replacement engine. Natural: the optimized native-polynomial implementation. Fixed coordinates: evolved pressure-compatible directions imposed analytically. Gate: measured representation acceptance threshold. Pattern/subface: which interfaces meet finer cells and the resulting partial faces. Tangent: derivative of the decoded field with respect to coordinates. Its condition measures unequal stretching. Nonlinearity/additivity defect: failure of decoded sums to equal sums of decoded fields. Linear skip: the decoder’s stored linear map from coordinates to its learned field. Nonlinear residual: the additional network branch. Field norm: volume-weighted magnitude; overlapping decoder components have a cross term in their energy.','',
        'Quadrature: approximating an integral by weighted point values; its order sets the integration rule. Step factor: multiplier on the computed stability step bound. Frame: field-change directions associated with the current coordinates. Gram matrix: inner products between those directions. Geometric mean: averaging positive values on a logarithmic scale. DG/LDG: weak face-coupled transport/diffusion discretizations. Weak form: integrated equations tested against basis functions. Projection/Poisson: pressure correction enforcing discrete divergence. Solenoidal/kernel: divergence-free fields or fields annihilated by a specified operator. Brinkman damping: friction representing the immersed solid. Mask/inset: the smoothed solid indicator and its inward shift. BDF/Adams–Bashforth: implicit/explicit multistep time formulas. CG/LU: iterative/direct sparse linear solves. Hyper-reduction: evaluating equations with fewer field samples.','',
        'Residual: remaining imbalance in the discrete equations. Tolerance: the requested relative linear-solve residual; direct LU has no iterative tolerance. Galerkin: projecting equations onto chosen basis functions. Normalization: dividing out field amplitude during fitting. Shedding: repeated release of vortices from the cylinder. Body-fitted: a mesh following the cylinder boundary. FE: finite elements, fields represented by mesh basis functions. Mach: maximum inflow speed divided by the artificial sound speed in the released compressible solver. PCIe: the accelerator-to-host interconnect type. Double precision: the arithmetic used in every accepted GPU run.','',
        'Evolved unknowns: all active time-updated coefficients, with physical-time mean. Pressure, weights, modes, reconstructed fields, padding and history arrays are auxiliary storage. Learned full/wake fraction: trained coordinates divided by all evolved coordinates in the full domain/interior wake; area coverage is a different measure. Cold/warm: first compiled solve/fresh complete repetition after compilation. Whole/developed: costs with startup/within the final developed window. A100: the cluster GPU. CPU: the host processor. Outlier: a timing flagged by the retained robust MAD rule; none are removed. MAD: median absolute deviation. Donor/validation/held out: fitting flow/configuration-selection flow/frozen generalization flow. MSE: mean squared reconstruction error. p99: the ninety-ninth percentile. Qualification: the declared force, stationarity and numerical checks. SHA256/commit: content hash/archived source revision.']
    (C.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    summary=['# Cylinder replacement leaves','',
        'Final retained results.' if index.get('finished') else provisional,'',
        verdict['plain_verdict'] if verdict else 'No learned-leaf win is established.','']
    if overrun:summary += [f"**Budget exceeded by {overrun['overrun_seconds']} seconds:** {number(accounting['allocated_gpu_seconds']/3600)} conservative GPU-hours against {accounting['ceiling_gpu_hours']}. I missed Slurm's configured overtime grace in the reservation guard. All jobs are terminal; no further GPU work will run.",'']
    if comparison:
        summary+=['The rows below are actual median-warm invocations, each starting from the full initial condition. Forces, counts and costs on each line come from that one invocation. REPORT retains cold rows, every repetition, full sweeps and failed attempts.','']
        for panel in comparison['panels']:
            summary += [f"Re{number(panel['reynolds'])}, same allocation `{panel['job']}`."+(' Errors are conditional on the numerical reference and its separately reported order sensitivity.' if panel['reynolds']==95. else ''),'',
                '| Method / threshold / step factor | Drag / lift / frequency / pressure errors | Mean evolved whole / developed | Whole / developed seconds per unit | Fully qualified |','|---|---|---|---|---|']
            trained_note='Trained warm repetitions are incomplete; no warm learned-state fraction is inferred.'
            for kind,method in panel['methods'].items():
                row=method['median_warm_invocation']
                if row is None:summary.append(f"| {kind} | incomplete warm repetitions | — | — | False |");continue
                summary.append(f"| {kind} / {row['setting']} / {number(row['invocation_config']['dt_factor'])} | {errors(row)} | {number(row['mean_unknowns'])} / {number(row.get('developed_counts',{}).get('mean_unknowns'))} | {number(row['seconds_per_time'])} / {number(row['developed_seconds_per_time'])} | {method['qualified']} |")
                if kind=='trained':
                    counts=row['event_replayed_whole_counts'];trained_note=f"Trained coordinate fraction: full state {percent(counts['reduced_coordinate_fraction'])}, wake {percent(counts['wake_reduced_coordinate_fraction'])}; wake area {percent(counts['wake_reduced_area_fraction'])}."
            summary += ['',trained_note,'']
    summary += [f"Charged compute: {number(accounting['allocated_gpu_seconds']/3600)} GPU-hours of {accounting['ceiling_gpu_hours']}, including conservative local fixtures.",'',
        'The cited Basilisk and FE rows use other hardware/protocols and do not establish an equal-accuracy speedup. Full immersed-geometry convergence remains unestablished.','',
        'See [REPORT.md](REPORT.md), [R2_METHOD.md](R2_METHOD.md), [R2_PROTOCOL.md](R2_PROTOCOL.md), and [NOTES.md](NOTES.md).','',
        '## Glossary','',
        'Re: Reynolds number, the inertia-to-viscosity ratio. Leaf: an active quadtree rectangle. Trained decoder: a fitted map from coordinates to the leaf velocity field. POD: fitted linear modes. Bubble: full untrained field control. Poly/natural: polynomial leaves in the replacement engine/optimized polynomial solver. A setting p:t:L gives native degree, threshold and maximum tree level. Threshold: representation acceptance tolerance. Step factor: multiplier on the stability bound.','',
        'Errors: relative percentages in the listed drag/lift/frequency/pressure order. Mean evolved: time-averaged active velocity coordinates; pressure and frozen weights are auxiliary. Whole/developed: complete startup run/final analysis window. Cold/warm: first compiled solve/fresh full repetition after compilation. Median: middle sorted timing. Allocation: one reserved cluster GPU job. GPU-hour: one accelerator allocated for one hour. Qualified: force, cycle stability, numerical and complete-repeat gates; trained also needs wake majority. Learned fraction: trained coordinates divided by all active coordinates in the specified region.','',
        'Donor/held out: fitting flow/frozen generalization flow. FE: finite elements. Basilisk: the cited adaptive finite-volume solver. Geometry convergence: checking that finer solid-boundary resolution no longer changes the result. Ratios below one favor trained leaves.','']
    (C.HERE/'SUMMARY.md').write_text('\n'.join(summary))
    C.save(C.HERE/'evidence/r2-report-inputs.json',dict(inputs=inputs,finished=bool(index.get('finished'))))
if __name__=='__main__':main()
