"""Generate the current report from retained JSON; no hand-entered results."""
import common as C
import json
from pathlib import Path

def fmt(v):return '—' if v is None else f'{v:.6g}'
def main():
    accounting=json.loads((C.HERE/'evidence/accounting.json').read_text())
    retained=[]
    for job in accounting['jobs']:
        file=C.HERE/'out/cluster'/job['name']/'output/result.json'
        if file.exists():
            derived=C.HERE/'evidence'/f"{job['name']}-forces.json"
            data=json.loads(derived.read_text()) if derived.exists() else json.loads(file.read_text())
            if derived.exists():assert data['derived_from']['result_sha256']==C.sha(file)
            retained.append((job,data))
    lines=['# Incompressible cylinder leaves: experiment in progress','',
           'Provisional developed polynomial force results and retained startup failures. Numerical sensitivity checks and trained-leaf comparisons are still pending.',
           '', 'The polynomial solver uses weak DG momentum equations and a compatible tree pressure projection. The implicit variant treats viscosity and immersed-body damping through the same verified sparse weak operator. A polynomial setting meets the preliminary four-force tier; independent step and pressure checks are pending. The independent shared decoder and equal-size POD are trained and retained; full developed comparisons are now being submitted.','',
           '## Required comparison','',
           '| Method | Force qualification | Evolved unknowns | Cold / warm seconds per simulated time unit |',
           '|---|---|---:|---|',
           '| Trained incompressible leaves | Trained independently; developed-force comparisons pending | — | — |',
           '| Polynomial incompressible leaves | Preliminary force tier passed; numerical sensitivity pending | See complete invocation table | Provisional cold timing only |',
           '| Same-size POD leaves | Same donor data and coordinate count; developed comparisons pending | — | — |',
           '| Released weakly compressible tree | Cited below; retained A100 results | Cited below | Includes compilation; different allocation |',
           '| Basilisk and finite elements | Cited below; CPU hardware | Cited below | Different hardware and protocols |',
           '| Earlier global reduced models | Cited below; different training/scoring protocol | Cited below | Rollout after training |','',
           '## Every retained solver invocation','',
           'All times below remain provisional for the final comparison. Startup rows cannot qualify forces; force-admitted rows still require numerical sensitivity checks and warm repetitions. Do not form wall-time ratios across allocations.','',
           '| Job / GPU | Scheme / setting / repetition | Status | Simulated time | Mean unknowns | Whole-run seconds | Seconds per time unit | Cycles |',
           '|---|---|---|---:|---:|---:|---:|---:|']
    for job,result in retained:
        for row in result['rows']:
            mode=row.get('kind',row.get('scheme',result['config'].get('scheme','explicit')))
            lines.append(f"| {job['id']} / {result['meta']['gpu'].split(',')[0]} | {mode} / {row['setting']} / {row['repeat']} | {row['status']} | {fmt(row.get('invocation_config',result['config']).get('end'))} | {fmt(row.get('mean_unknowns'))} | {fmt(row.get('wall_seconds'))} | {fmt(row.get('seconds_per_time'))} | {row.get('statistics',{}).get('cycles','—')} |")
    lines.extend(['','## Force and stationarity evidence','',
        'Each row comes from the same invocation as its cost above. Force admission is preliminary until the independent step, pressure, space and mask checks are complete. Errors are absolute relative percentages. Native-sample quadratic extrema are used when an assessed history is present, with the released estimator retained beside them. [Analytic estimator fixture](evidence/cycle-sampling-v2.json).','',
        '| Job / invocation | Drag error | Lift error | Strouhal error | Pressure error | Period spread | Amplitude spread | Force tier admitted |',
        '|---|---:|---:|---:|---:|---:|---:|---|'])
    def percent(x):return '—' if x is None else f'{100*x:.4g}%'
    for job,result in retained:
        for row in result['rows']:
            errors=row.get('errors') or {};stats=row.get('statistics',{})
            values=[percent(errors.get(k)) for k in ('CD_max','CL_max','St','dp')]
            values.extend([percent(stats.get('period_spread')),percent(stats.get('cycle_amplitude_spread'))])
            lines.append(f"| {job['name']} / {row.get('panel','')} {row['key']} | "+' | '.join(values)+f" | {bool(row.get('force_admitted'))} |")
    if (C.HERE/'figures/polynomial-forces.png').exists():
        lines.extend(['','![Phase-aligned polynomial force cycles, provisional](figures/polynomial-forces.png)','',
                      'The curves align each last complete cycle at its positive lift maximum. Dashed levels show benchmark maxima; the pressure marker applies only at half a period. This is a force-history inspection, not a timing comparison.'])
    lines+=['','## Verification evidence','',
            'Local fixtures check the divergence/gradient adjoint identity, uniform and mixed-tree projection, a linear pressure gradient, channel Poiseuille equilibrium, and equality of explicit and assembled implicit weak diffusion. The candidate polynomial complement checks pointwise divergence, normal traces and mixed-tree weak divergence; those constraints are not a trained model. All local timing is excluded from solver comparisons.','',
            '| Fixture | Evidence |','|---|---|']
    for name in ('check_projection','poiseuille','viscous','complement','implicit_smoke'):
        lines.append(f'| {name} | [Raw JSON](evidence/{name}.json) |')
    lines+=['','## Cited context, separate hardware and protocol','',
            'The following tables are parsed verbatim from the [released cylinder results](../../release/adaptive-patch-tree/results/RESULTS.md). They are not reruns in this experiment. The tree uses a retained A100 allocation; Basilisk uses one CPU core; finite elements use the earlier CPU reference setup. Force entries are signed percentage differences from the benchmark. The global ROMs were trained on Reynolds 90, 100 and 110 and scored at Reynolds 95, unlike this experiment, which excludes both scored Reynolds numbers from training. Their rollout window and error reference differ. See also the [earlier ROM report](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md).','']
    audit=json.loads((C.HERE/'evidence/baseline-audit.json').read_text())
    lines.extend([f"**Timing correction:** the released FE entry of {fmt(audit['reported_fe_seconds_per_unit'])} seconds per unit uses a {fmt(audit['release_stated_fe_window'])}-unit denominator, but the archived timing JSON records a {fmt(audit['actual_timing_workload']['window_s'])}-unit workload. Its warm normalized value is {fmt(audit['normalized_rows'][0]['warm_seconds_per_unit'])} seconds per unit on {audit['threads']} CPU threads at {audit['actual_timing_workload']['case']}. The force errors in the released row are from a different Reynolds number. Neither normalization establishes an equal-accuracy, same-invocation comparison with the new solver. The verbatim source table below retains the incorrect entry for audit; do not use it for a speedup. [Derived audit](evidence/baseline-audit.json), [archived raw timings](evidence/cited-r5-timing.json).",''])
    baseline=json.loads((C.HERE/'evidence/cited_baselines.json').read_text())['table_rows']
    for row in baseline:
        if row.startswith('| Reduced model'):lines.append('')
        lines.append(row)
    lines+=['','## Allocation and source record','',
            f"Charged compute so far: {accounting['allocated_gpu_seconds']/3600:.6g} GPU-hours, including a conservative local-fixture charge, against the {accounting['ceiling_gpu_hours']} GPU-hour ceiling. This is an accounting snapshot at {accounting['utc']}; pending/running jobs are listed below and their future allocation time is not yet spent.",'',
            '| Job | State | Allocated seconds so far | Source |','|---|---|---:|---|']
    for r in accounting['jobs']:lines.append(f"| {r['name']} / {r['id']} | {r.get('state','unknown')} | {r.get('elapsed_seconds',0)} | `{r['commit']}` |")
    lines+=['','## Open work and verdict','',
            'The polynomial half-step/pressure checks and independent training are complete. Full trained/POD/polynomial threshold ladders, selected sensitivities, Reynolds generalization and repeated same-allocation final timings remain open. The learned-leaf and tree-versus-classical questions are unanswered. Startup stability and architectural constraints cannot establish either win.','',
            '## Glossary','',
            'DG: discontinuous Galerkin coupling through weak volume and face integrals. Projection: pressure correction enforcing discrete divergence constraints. Leaf: one active rectangle in the quadtree. POD: linear modes learned from snapshot covariance. Decoder: nonlinear map trained from independent flow data. Evolved unknowns: independent time-integrated coordinates; pressure and solver work arrays are auxiliary. Cold: first invocation including compilation. Warm: a fresh complete solve after compilation. Whole-run: initialization and startup included. Cycle: one developed vortex-shedding period. Drag/lift: force along/across the channel. Strouhal: dimensionless shedding frequency. Pressure difference: front-minus-back cylinder probe pressure half a period after a lift maximum. Tolerance: refinement or iterative-solver threshold, as labeled. Inset: displacement of the smoothed immersed mask into the solid. Mach: velocity relative to artificial sound speed in the released solver. Relative error: difference divided by the reference magnitude. Absolute lift error: difference without that division. Rollout: time evolution after a global reduced model has been trained. A100: the cluster GPU used for new timings. Admission: the numerical checks required before a result supports a comparison.']
    text='\n'.join(lines)+'\n';(C.HERE/'REPORT.md').write_text(text);(C.HERE/'SUMMARY.md').write_text(text)
    print('generated REPORT.md and SUMMARY.md; provisional')
if __name__=='__main__':main()
