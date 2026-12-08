"""Evidence-backed training and numerical-check sections for the report."""
import common as C
import json
from solenoidal import complement

def number(x):return '—' if x is None else f'{x:.6g}'
def percent(x):return '—' if x is None else f'{100*x:.5g}%'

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
