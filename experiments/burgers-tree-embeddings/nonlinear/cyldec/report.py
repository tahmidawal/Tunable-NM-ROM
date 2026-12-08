"""Generate the current report from retained JSON; no hand-entered results."""
import common as C
import json
from pathlib import Path
import report_sections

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
           'Provisional developed trained/POD/polynomial force comparisons, independent training evidence and retained startup failures. Finer sweeps, selected numerical checks and repeated final timings remain pending.',
           '', 'The polynomial solver uses weak DG momentum equations and a compatible tree pressure projection. The implicit variant treats viscosity and immersed-body damping through the same verified sparse weak operator. A polynomial setting passes the four-force, half-step and pressure-tolerance checks, with order/mask uncertainty still disclosed. The independent shared decoder and equal-size POD are trained and retained; full developed comparisons are running.','',
           '## Every retained solver invocation','',
           'All times below remain provisional for the final comparison. Startup rows cannot qualify forces; force-admitted rows still require numerical sensitivity checks and warm repetitions. Do not form wall-time ratios across allocations.','',
           '| Job / GPU | Scheme / setting / repetition | Status | Simulated time | Mean unknowns | Whole-run seconds | Seconds per time unit | Cycles |',
           '|---|---|---|---:|---:|---:|---:|---:|']
    i=lines.index('## Every retained solver invocation');lines[i:i]=report_sections.geometry()+report_sections.comparison()+report_sections.references()+report_sections.geometry_limitations()+report_sections.training()+report_sections.sweeps(retained)+report_sections.diagnostics()
    for job,result in retained:
        for row in result['rows']:
            mode=row.get('kind',row.get('scheme',result['config'].get('scheme','explicit')))
            config=row.get('invocation_config',result['config'])
            if mode!='weakly_compressible':mode+=' / '+config.get('pressure_backend','cg')
            factor=row.get('dt_factor',config.get('dt_factor'))
            simulated=row.get('observed_final_time',config.get('end') if row['status']=='ok' else row.get('last_observed_time'))
            lines.append(f"| {job['id']} / {result['meta']['gpu'].split(',')[0]} | {mode} / Re {fmt(config.get('re'))} / {row['setting']} / dt {fmt(factor)} / repetition {row['repeat']} | {row['status']} | {fmt(simulated)} | {fmt(row.get('mean_unknowns'))} | {fmt(row.get('wall_seconds'))} | {fmt(row.get('seconds_per_time'))} | {row.get('statistics',{}).get('cycles','—')} |")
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
            gate='not scored' if row.get('errors') is None else str(bool(row.get('force_admitted')))
            lines.append(f"| {job['name']} / {row.get('panel','')} {row['key']} | "+' | '.join(values)+f" | {gate} |")
    lines+=['']+report_sections.sensitivities()
    if (C.HERE/'figures/polynomial-forces.png').exists():
        lines.extend(['','![Phase-aligned polynomial force cycles, provisional](figures/polynomial-forces.png)','',
                      'The curves align each last complete cycle at its positive lift maximum. Dashed levels show benchmark maxima; the pressure marker applies only at half a period. This is a force-history inspection, not a timing comparison.'])
    lines+=['','## Verification evidence','',
            'Local fixtures check the divergence/gradient adjoint identity, uniform and mixed-tree projection, a linear pressure gradient, channel Poiseuille equilibrium, and equality of explicit and assembled implicit weak diffusion. The candidate polynomial complement checks pointwise divergence, normal traces and mixed-tree weak divergence; those constraints are not a trained model. All local timing is excluded from solver comparisons.','',
            '| Fixture | Evidence |','|---|---|']
    for name in ('check_projection','poiseuille','viscous','complement','implicit_smoke'):
        lines.append(f'| {name} | [Raw JSON](evidence/{name}.json) |')
    lines+=['','## Cited context, separate hardware and protocol','',
            'The following context tables are parsed from the [released cylinder results](../../release/adaptive-patch-tree/results/RESULTS.md). They are not reruns in this experiment. The tree uses a retained A100 allocation; Basilisk uses one CPU core; finite elements use the earlier CPU reference setup. Force entries are signed percentage differences from the benchmark. The global ROMs were trained on Reynolds 90, 100 and 110 and scored at Reynolds 95, unlike this experiment, which excludes both scored Reynolds numbers from training. Their rollout window and error reference differ. See also the [earlier ROM report](../../../../../../reports/2026-11-06-cylinder-unsteady/2026-11-06-cylinder-unsteady.md).','']
    audit=json.loads((C.HERE/'evidence/baseline-audit.json').read_text())
    lines.extend([f"**Timing correction:** the released FE entry of {fmt(audit['reported_fe_seconds_per_unit'])} seconds per unit uses a {fmt(audit['release_stated_fe_window'])}-unit denominator, but the archived timing JSON records a {fmt(audit['actual_timing_workload']['window_s'])}-unit workload. Its warm normalized value is {fmt(audit['normalized_rows'][0]['warm_seconds_per_unit'])} seconds per unit on {audit['threads']} CPU threads at {audit['actual_timing_workload']['case']}. The force errors in the released row are from a different Reynolds number. Neither normalization establishes an equal-accuracy, same-invocation comparison with the new solver. The raw source-table JSON retains the incorrect entry for audit; the rendered FE accuracy row withholds that mixed-protocol time. Do not use the original normalization for a speedup. [Derived audit](evidence/baseline-audit.json), [archived raw timings](evidence/cited-r5-timing.json).",''])
    protocol=json.loads((C.HERE/'evidence/cited-protocol.json').read_text())
    lines.extend([f"The earlier report labels Reynolds {protocol['development_reynolds']} as development and Reynolds {protocol['held_out_reynolds']} as held out. Its retained timing workload is {audit['actual_timing_workload']['case']}; the condensed development-accuracy and held-out-timing columns are separate contextual facts. {protocol['ranking_qualification']} [Protocol audit](evidence/cited-protocol.json).",''])
    baseline=json.loads((C.HERE/'evidence/cited_baselines.json').read_text())['table_rows']
    header=baseline[:2]
    for title,prefix in (('Retained A100 tree citations; different allocations','| Adaptive patch tree,'),
                         ('Basilisk citations; one CPU core','| Basilisk adaptive mesh,'),
                         ('Finite-element accuracy citation; Re100 CPU run','| Finite elements,')):
        lines+=['','### '+title,'']+header
        for row in baseline:
            if not row.startswith(prefix):continue
            if prefix=='| Finite elements,':
                cells=[v.strip() for v in row.strip('|').split('|')]
                cells[-2:]=['not paired','not paired'];row='| '+' | '.join(cells)+' |'
            lines.append(row)
    i=next(i for i,row in enumerate(baseline) if row.startswith('| Reduced model'))
    lines+=['','### Earlier global reduced models; development Re95 accuracy and separate rollout protocol','']+baseline[i:]
    lines+=['','The older global-model lift column is an absolute coefficient error, and its pressure-probe error is not reported. Its unknown counts include algebraic pressure coordinates. These entries cannot qualify the complete force tier or be treated as the same evolved-state count as the local velocity solver.','',
            '### Archived CPU timing workload; Re105, separate from those accuracy rows','',
            f"These normalized times come from the retained {fmt(audit['actual_timing_workload']['window_s'])}-unit timing workload on {audit['threads']} CPU threads. Reconstruction is a separately timed field-query cost. They exclude global-model training and do not constitute whole-startup cylinder comparisons with the new solver.",'',
            '| Archived method | Cold seconds/unit | Warm seconds/unit | Reconstruction seconds/unit |',
            '|---|---:|---:|---:|']
    for row in audit['normalized_rows']:
        lines.append(f"| {row['method']} | {fmt(row['cold_seconds_per_unit'])} | {fmt(row['warm_seconds_per_unit'])} | {fmt(row.get('reconstruction_seconds_per_unit'))} |")
    lines+=['','## Allocation and source record','',
            f"Charged compute so far: {accounting['allocated_gpu_seconds']/3600:.6g} GPU-hours, including a conservative local-fixture charge, against the {accounting['ceiling_gpu_hours']} GPU-hour ceiling. This is an accounting snapshot at {accounting['utc']}; pending/running jobs are listed below and their future allocation time is not yet spent.",'',
            '| Job | State | Allocated seconds so far | Source |','|---|---|---:|---|']
    for r in accounting['jobs']:lines.append(f"| {r['name']} / {r['id']} | {r.get('state','unknown')} | {r.get('elapsed_seconds',0)} | `{r['commit']}` |")
    lines+=['','## Open work and verdict','',
            'The polynomial half-step/pressure checks and independent training are complete. Full trained/POD/polynomial threshold ladders, selected sensitivities, Reynolds generalization and repeated same-allocation final timings remain open. The learned-leaf and tree-versus-classical questions are unanswered. Startup stability and architectural constraints cannot establish either win.','',
            '## Glossary','',
            'DG: discontinuous Galerkin coupling through weak volume and face integrals. Projection: pressure correction enforcing discrete divergence constraints. Leaf: one active rectangle in the quadtree. POD: linear modes learned from snapshot covariance. Decoder: nonlinear map trained from independent flow data. Evolved unknowns: active time-updated bulk and enrichment coefficients. All bulk coefficients are counted without discounting incompressibility constraints; pressure, padding, reconstructed fields and solver/history work arrays are auxiliary. Cold: first invocation including compilation. Warm: a fresh complete solve after compilation. Whole-run: initialization and startup included. Cycle: one developed vortex-shedding period. Drag/lift: force along/across the channel. Strouhal: dimensionless shedding frequency. Pressure difference: front-minus-back cylinder probe pressure half a period after a lift maximum. Tolerance: refinement or iterative-solver threshold, as labeled. Inset: displacement of the smoothed immersed mask into the solid. Mach: velocity relative to artificial sound speed in the released solver. Relative error: difference divided by the reference magnitude. Absolute lift error: difference without that division. Rollout: time evolution after a global reduced model has been trained. A100: the cluster GPU used for new timings. Admission: the numerical checks required before a result supports a comparison.']
    lines+=['','Additional terms: bulk coordinates are low polynomial velocity weights. Enrichment adds local structure. Full polynomial complement evolves every admissible high-order polynomial coefficient without training. Representation floor is error outside that entire space. Complement MSE is squared error after normalizing the high-order vector. Additivity defect tests whether the decoder is nonlinear. LU is a direct sparse linear-system factorization; its host storage, setup, solves and transfers are charged. Tangent condition measures sensitivity of the coordinate-rate solve.']
    lines+=['','MSE: mean squared reconstruction error. p95 and p99: the value below which the indicated fraction of samples lies. Tangent: the local change in decoded velocity produced by a small coordinate change; its condition number describes unequal stretching of different coordinate directions. Encoder: fitted map from a leaf field to coordinates. Level: number of successive cell halvings from a root cell. Root grid: the initial rectangles before any refinement. Hysteresis: different rules for entering and leaving a leaf type to reduce repeated switching. Quadrature: weighted evaluations used to compute integrals. Weak form: equations tested by integration against smooth basis functions. LDG: a weak diffusion discretization with local auxiliary gradients. CG: conjugate gradients, an iterative linear-system solver. BDF2: a history-based implicit second-order time step. A pressure residual measures how closely a computed solution satisfies its linear system.','',
            'Reynolds number: the ratio of inertia to viscous effects. DFG: the published channel-cylinder benchmark used here. Brinkman damping: friction inside a smooth solid mask. Sponge: relaxation near the outlet that reduces reflected disturbances. f64: double-precision floating-point state and arithmetic. CPU/GPU: the host processor and graphics accelerator; this solver charges both in elapsed time. Seed: the fixed random-number key used for sampling and fitting. MAD: median absolute deviation, used only to describe timing outliers. Generalization: a frozen method evaluated at a Reynolds number excluded from fitting and configuration selection. Global reduced model: a small coordinate system for the entire flow field, unlike one coordinate system on each selected tree leaf. Reconstruction: evaluating a field from coordinates. Numerical reference: a separately resolved computation used for comparison, with its own disclosed uncertainty.']
    i=lines.index('## Glossary');lines[i:i]=report_sections.verdict()+['']
    figures=C.HERE/'evidence/final-force-figures.json'
    if figures.exists():
        proof=json.loads(figures.read_text());assert proof['comparison_sha256']==C.sha(C.HERE/'evidence/final-comparison.json')
        i=lines.index('## Verification evidence')
        additions=['## Final force histories','']
        for figure in proof['figures']:
            assert C.sha(C.HERE/figure['figure'])==figure['figure_sha256']
            additions += [f"![Re{fmt(figure['reynolds'])} final cold force histories]({figure['figure']})",'']
        additions+=['Phase alignment is for display only. The table metrics use the recorded native-sample quadratic estimator. [Figure provenance](evidence/final-force-figures.json).','']
        lines[i:i]=additions
    text='\n'.join(lines)+'\n'
    if accounting['ceiling_gpu_hours']==70:
        text='# Cylinder trained leaves: round two in progress\n\nThe owner superseded the enrichment-only completion plan. Round two replaces polynomial coefficients, targets one-percent force agreement, and follows [R2_PROTOCOL.md](R2_PROTOCOL.md). Its runtime is under verification and independent training; no round-two target flow has been scored. The round-one tables below are retained historical evidence, not the requested replacement-leaf deliverable.\n\n'+text
    (C.HERE/'REPORT.md').write_text(text)
    summary=['# Cylinder trained leaves: work in progress','',
        'The independent nonlinear decoder and equal-size POD are trained and retained. Full developed-flow comparisons and final repeated timings remain pending; no learned-leaf win is established.','',
        'Velocity evolves with weak DG fluxes, implicit viscosity/body damping and a compatible nonperiodic tree pressure projection. A polynomial scaffold passes the four-force tier and independent time/pressure checks; order and immersed-mask uncertainty remain disclosed in [REPORT.md](REPORT.md).','',
        'The shared model is selected only from independent donor validation. The full polynomial-complement control shares its enrichment format and acceptance test, while the low and natural polynomial implementations remain controls. Host sparse pressure was selected from a bounded paired donor-flow startup test, with full repeated timing arrays and field/residual checks retained.','',
        f"Charged allocation snapshot: {accounting['allocated_gpu_seconds']/3600:.6g} GPU-hours of the {accounting['ceiling_gpu_hours']} ceiling. See the full report for live jobs, raw-evidence links, failure history and source commits.",'',
        'Full threshold sweeps, selected complete half-step/tight-CG checks, held-out Reynolds comparison and matched repeated timing panels are required before the final verdict.','',
        '## Glossary','',
        'Leaf: one tree cell. DG: weak volume/face coupling. Decoder: fitted nonlinear map into a local velocity field. POD: fitted linear modes with the same evolving dimension. Complement: admissible higher polynomial corrections. Pressure projection: correction enforcing discrete incompressibility. Cold/warm: first call with compilation/fresh solve after compilation. Force tier: required errors in drag, lift, shedding frequency and pressure.']
    if accounting['ceiling_gpu_hours']==70:
        summary=['# Cylinder replacement leaves: round two in progress','','The owner superseded the enrichment-only design. The replacement solver uses eight fixed pressure coordinates and ten/twelve/sixteen learned coordinates; independent donor training and runtime verification are in progress. No round-two target-flow score or learned-leaf win is available.','','See [R2_PROTOCOL.md](R2_PROTOCOL.md), [NOTES.md](NOTES.md) and [REPORT.md](REPORT.md). Earlier enrichment results remain historical evidence.','','## Glossary','','Replacement leaf: learned coordinates replace most polynomial coefficients. Fixed pressure coordinates: the small linear state retained for the compatible incompressibility constraint.']
    (C.HERE/'SUMMARY.md').write_text('\n'.join(summary)+'\n')
    print('generated REPORT.md and SUMMARY.md; provisional')
if __name__=='__main__':main()
