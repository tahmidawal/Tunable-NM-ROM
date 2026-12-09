"""Generate the short closing report from the retained comparison, CPU only."""
import common as C
import argparse,json,re

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preview',action='store_true');a=ap.parse_args()
    sources={}
    def read(name):
        sources[name]=C.sha(C.HERE/name)
        return json.loads((C.HERE/name).read_text())
    comp=read('evidence/r2-comparison.json');account=read('evidence/accounting.json')
    index=read('evidence/r2-target-index.json');model=read('models/r2_provenance.json')
    baselines=read('evidence/cited_baselines.json');audit=read('evidence/baseline-audit.json')
    protocol=read('evidence/cited-protocol.json')
    verdict=read('evidence/r2-verdict.json');inventory=read('evidence/r2-execution-inventory.json')
    reference=read('evidence/reference95.json')
    overrun=read('evidence/r2-budget-overrun.json')
    sensitivity=read('evidence/r2-sensitivity.json')
    trained_half=[c for c in sensitivity['checks'] if c['reynolds']==95. and c['kind']=='trained' and c['check']=='half']
    half_note=('Re95 trained half-step passes.' if trained_half and all(c['qualified'] for c in trained_half) else 'Re95 trained half-step incomplete.')
    assert {p['reynolds'] for p in comp['panels']}=={95.,100.}
    assert all(m['complete'] for p in comp['panels'] for m in p['methods'].values())
    if not a.preview:
        assert index['finished']
        terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
        assert all(j['state'].split()[0] in terminal for j in account['jobs'])
        if account['allocated_gpu_seconds']>account['ceiling_gpu_hours']*3600:
            assert overrun['overrun_seconds']==account['allocated_gpu_seconds']-account['ceiling_gpu_hours']*3600
    def n(value):return f'{value:.3g}'
    def errs(row):return '/'.join(n(100*row['single_cycle_errors'][k]) for k in ('CD_max','CL_max','St','dp'))
    panels={p['reynolds']:p for p in comp['panels']};trained=panels[100.]['methods']['trained']['median_warm_invocation']
    native=panels[100.]['methods']['natural']['median_warm_invocation']
    fixed=[f for f in model['fixed_count_by_pattern'] if f<min(model['rank_options'])]
    donors='/'.join(f'{v:g}' for v in model['training_reynolds']);validation='/'.join(f'{v:g}' for v in model['validation_reynolds'])
    shares='/'.join(n(100*panels[r]['methods']['trained']['median_warm_invocation']['wake_reduced_coordinate_fraction']) for r in (100.,95.))
    full='/'.join(n(100*panels[r]['methods']['trained']['median_warm_invocation']['learned_coordinate_fraction']) for r in (100.,95.))
    lines=['# Cylinder trained leaves','',
        ('Provisional preview.' if a.preview else 'Final retained results; missing checks are explicit.'),'',
        ('Learned-leaf win established.' if verdict['learned_win'] else 'No learned-leaf win.'),
        f"At Re100, trained/native evolved count is {trained['mean_unknowns']/native['mean_unknowns']:.5g} and warm time is {trained['seconds_per_time']/native['seconds_per_time']:.5g} times native.",'',
        f"Incompressible tree DG velocity–pressure projection, Brinkman cylinder, tree sparse pressure solves. Donors Re{donors}, validation Re{validation}; {model['rank_options'][0]} learned plus {min(fixed)}–{max(fixed)} constraint coordinates replace polynomial coefficients. Learned wake shares: {shares}% at Re100/95; full-state shares {full}%.",'',
        f"Each A100 panel retains one cold and three fresh warm full-startup solves. Errors are drag/lift/frequency/pressure percentages. Re95 uses a numerical reference with observed order/step sensitivity {100*max(reference['single_cycle_relative_order_changes'].values()):.3g}%. Q means complete qualification; † fails force/cycle screens.",'',
        '| Re | Method | Mean evolved | Errors % | Cold/median-warm s/unit | Q |',
        '|---|---|---:|---|---|---|']
    names=dict(trained='Trained',pod='POD',bubble='Bubble',poly='Polynomial-common',natural='Polynomial-native')
    for reynolds in (100.,95.):
        for kind in ('trained','pod','bubble','poly','natural'):
            m=panels[reynolds]['methods'][kind];row=m['median_warm_invocation'];cold=m['cold']
            lines.append(f"| {reynolds:g} | {names[kind]}{'' if m['all_force_admitted'] else '†'} | {row['mean_unknowns']:,.0f} | {errs(row)} | {cold['seconds_per_time']:.2f}/{row['seconds_per_time']:.2f} | {'yes' if m['qualified'] else 'no'} |")
    raw=[]
    for text in baselines['table_rows']:
        cells=[s.strip() for s in text.strip('|').split('|')]
        if len(cells)!=10 or not cells[0].startswith(('Adaptive patch tree,','Basilisk adaptive mesh,','Finite elements,')):continue
        values=[abs(float(v.removesuffix('%')))/100 for v in cells[3:7]]
        raw.append((cells,values))
    release=min((v for v in raw if v[0][0].startswith('Adaptive patch tree,') and max(v[1])<=.01),key=lambda v:float(v[0][9]))
    basilisk=min((v for v in raw if v[0][0].startswith('Basilisk adaptive mesh,')),key=lambda v:max(v[1]))
    fe=next(v for v in raw if v[0][0].startswith('Finite elements,'))
    times={r['method']:r for r in audit['normalized_rows']}
    lines+=['','Citations below use different hardware/protocols; counts retain their source definitions. No equal-accuracy tree-over-classical win is established.','',
        '| Cited method | Reported count | Errors (% unless marked absolute) | s/unit |','|---|---|---|---:|']
    for label,item in [('Weakly-compressible tree, A100',release),('Basilisk, one CPU core',basilisk),('Body-fitted FE',fe)]:
        cells,values=item
        cost=cells[9] if item is not fe else 'unpaired'
        lines.append(f"| {label} | {cells[7] or '—'} | {'/'.join(n(100*v) for v in values)} | {cost} |")
    for prefix,key,label in [('POD-Galerkin, rank 16','pod_r16','Earlier global POD'),('Neural bank retrained on shedding data (16 modes)','bank_r16','Earlier neural bank')]:
        text=next(s for s in baselines['table_rows'] if s.startswith('| '+prefix+' |'))
        cells=[s.strip() for s in text.strip('|').split('|')]
        lines.append(f"| {label} | {cells[1]}, includes pressure | D {cells[3]}, L {cells[4]} absolute, St {cells[2]}, pressure unreported | {times[key]['warm_seconds_per_unit']:.3g} |")
    lines+=['',
        f"The cited FE {audit['reported_fe_seconds_per_unit']:g} normalization is invalid; audited warm timing is {times['FE production reference']['warm_seconds_per_unit']:.0f} s/unit at {audit['actual_timing_workload']['case']}, {audit['threads']} CPU threads, separately from accuracy. Global ROM timings omit startup/reconstruction; their fitting includes Re100.",'',
        f"ROM accuracy is Re{protocol['development_reynolds']:g} development; timing is {audit['actual_timing_workload']['case']}; their formal ranking remains unresolved.",'',
        'Verification: independent state replay, constraint/padding audits, and Re100 trained/POD/native half-step and tight-CG checks pass. '+half_note+' POD half-step, Re95 CG/control checks, much of the frozen ladder, and immersed-geometry convergence remain incomplete.','',
        f"Conservative charge: {account['allocated_gpu_seconds']/3600:.4f}/{account['ceiling_gpu_hours']:g} GPU-hours; {overrun['overrun_seconds']} s over budget (my unchecked Slurm grace assumption). Unattempted Re95 settings: {inventory['unexecuted_physical_settings']}/{inventory['physical_settings']}. Target commits: "+', '.join('`'+panels[r]['meta']['commit'][:9]+'`' for r in (100.,95.))+'.','',
        'Full evidence: [REPORT.md](REPORT.md), [SUMMARY.md](SUMMARY.md).','',
        'Glossary: Re—Reynolds number; DG—integrated face-coupled equations; projection—pressure correction enforcing divergence constraints; Brinkman—solid friction; POD—fitted linear modes; bubble—untrained field control; native—direct polynomial coefficients; CG—iterative pressure solve; St—normalized shedding frequency; FE—finite elements; ROM—reduced model; evolved—active velocity coordinates; cold/warm—first/fresh repeated solve; unpaired—cost and accuracy from different workloads.']
    body='\n'.join(lines)+'\n';words=len(body.split());assert words<500,words
    destination=C.HERE/('out/BRIEF-preview.md' if a.preview else 'BRIEF.md');destination.write_text(body)
    sources['r2_brief.py']=C.sha(__file__)
    C.save(C.HERE/('out/r2-brief-preview-inputs.json' if a.preview else 'evidence/r2-brief-inputs.json'),dict(sources=sources,words=words,preview=a.preview,output_sha256=C.sha(destination)))
    print(destination,words,'words')
if __name__=='__main__':main()
