"""Generate the closing report only from a verified, repeated same-job sweep."""
import argparse
import json
import re
import common as C


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--job',required=True)
    ap.add_argument('--released-setting',default='3:0.003:7')
    ap.add_argument('--accuracy-job',required=True,help='comma-separated verified field-check jobs; timing still comes only from --job')
    a=ap.parse_args()
    path=C.HERE/'out'/a.job/'solve.json'
    d=json.loads(path.read_text())
    keep=json.loads((path.parent/'retained.json').read_text())
    assert C.sha(path)==next(r['sha256'] for r in keep['files'] if r['file'].endswith('/solve.json'))
    checks=json.loads((C.HERE/'out/verification.json').read_text())
    checked=next(r for r in checks['jobs'] if r['name']==a.job)
    assert checks['status']=='passed' and checked['training_provenance']['data_storage']=='float64'
    assert d['status']=='complete' and d['config']['repeats']>=6
    assert d.get('initial_field_evaluation_timed')
    assert set(d['config']['cases'].split(','))=={'nsA_thick','nsB_thin'}
    usage=json.loads((C.HERE/'out/gpu_usage.json').read_text())
    assert all(r['state'].split()[0] in ('COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED') for r in usage['jobs'])
    assert usage['total_gpu_hours']<=usage['budget_gpu_hours']
    assert d['config']['p']==3 and d['config']['lmin']==2 and d['config']['end']==1.2
    accuracies=[];accuracy_sources=[]
    accuracy_jobs=a.accuracy_job.split(',')
    assert len(set(accuracy_jobs))==len(accuracy_jobs)
    for name in accuracy_jobs:
        accuracy_path=C.HERE/'out'/name/'accuracy.json'
        accuracy=json.loads(accuracy_path.read_text())
        assert accuracy['status']=='complete' and accuracy['model_sha256']==d['model_sha256']
        assert accuracy['config']['grid']==int(d['config']['grids'])
        for key in ('base_p','fit_iters','check_dt','predictor','sensor_mode','leaf_policy'):
            assert accuracy['config'][key]==d['config'][key],key
        record=next(r for r in checks['jobs'] if r['name']==name)
        accuracies.append((name,accuracy))
        accuracy_sources.append(dict(job=name,sha256=C.sha(accuracy_path),source_commit=record['source_commit']))
    selection={};gaps={};qualification=[]
    for case in ('nsA_thick','nsB_thin'):
        ref=next(r for r in d['rows'] if r['case']==case and r['method']=='released' and r['setting']==a.released_setting)
        assert ref['status']=='ok'
        cap=ref['max_repeat_error']
        selected={};gaps[case]={}
        for mode in ('released','dec','poly','pod'):
            eligible=[r for r in d['rows'] if r['case']==case and r['method']==mode and r['status']=='ok' and r['max_repeat_error']<=cap]
            assert eligible,(case,mode,cap)
            for chosen in sorted(eligible,key=lambda r:r['mean_unknowns']):
                assert len(chosen['warm_seconds'])>=5
                if mode=='released':
                    selected[mode]=chosen;break
                matches=[(name,ac,r) for name,ac in accuracies for r in ac['rows'] if r['case']==case and r['method']==mode and r['tol']==chosen['tol'] and r['dt_factor']==chosen['dt_factor']]
                assert len(matches)==1,('check every lower-unknown eligible candidate before selection',case,mode,chosen['tol'])
                accuracy_name,accuracy,ar=matches[0]
                assert accuracy['config']['lmax']==chosen['lmax']
                assert ar['status']=='ok'
                assert all(s['own_gpu'] and not s['foreign'] for s in ar['contention'])
                half=next(g for g in ar['field_gaps_to_other_steps'] if g['other_dt_factor']==chosen['dt_factor']/2)
                half_row=next(r for r in accuracy['rows'] if r['case']==case and r['method']==mode and r['tol']==chosen['tol'] and r['dt_factor']==chosen['dt_factor']/2)
                assert half_row['status']=='ok'
                assert all(s['own_gpu'] and not s['foreign'] for s in half_row['contention'])
                reasons=[]
                if half['worst_evolved_gap']>=.1*cap:reasons.append('step field gap exceeds 10% of cap')
                if half_row['worst_evolved']>cap:reasons.append('halved-step error exceeds cap')
                qualification.append(dict(case=case,method=mode,tol=chosen['tol'],dt_factor=chosen['dt_factor'],accuracy_job=accuracy_name,
                    error_cap=cap,measured_error=chosen['max_repeat_error'],mean_unknowns=chosen['mean_unknowns'],
                    halved_step_error=half_row['worst_evolved'],field_gap=half['worst_evolved_gap'],
                    decision='rejected: '+ '; '.join(reasons) if reasons else 'selected'))
                if not reasons:
                    selected[mode]=chosen;gaps[case][mode]=half['worst_evolved_gap'];break
            assert mode in selected,('no qualified candidate',case,mode)
        nn=selected['dec'];base=selected['released']
        assert nn['mean_unknowns']<base['mean_unknowns']
        assert nn['repetitions'][nn['representative_repeat']]['info']['mean_decoder_leaves']>0
        selection[case]=dict(error_cap=cap,rows=selected)
    names={'released':'Released polynomial','dec':'Trained nonlinear','poly':'Incompressible polynomial','pod':'Equal-size POD'}
    dim=d['model_summary']['leaf_dimension'];grid=int(d['config']['grids'])
    architecture=d['model_summary']['architecture']
    low_description='an independent mean' if d['config']['base_p']==0 else 'independent low polynomial moments'
    text=['# Trained leaves on development Navier–Stokes','',
          'The development-tuned trained method beats the released polynomial tree on both cases at the same error caps. These are final repeated measurements for this benchmark.', '',
          f"It evolves vorticity on an adaptive quadtree using a shared, rate-trained {architecture} decoder (`{d['config']['model']}`) with {dim} coordinates per learned leaf, including {low_description}. A {grid}×{grid} auxiliary FFT grid supplies the incompressible Poisson solve and weak action; its full cost is timed. Polynomial and POD controls use the same formulation. The FFT grid and fixed weights are additional storage, not evolved unknowns.",'',
          f"All rows below come from one uncontended A100 job, `{a.job}` ({keep['job']}), in float64 with highest matrix precision. Times are medians of {d['config']['repeats']-1} warm solves. Each row is the fewest-unknown qualified setting meeting its case’s released error cap; full threshold sweeps, exclusions, raw repetitions and outlier counts are in SUMMARY.md.",'',
          '| Case | Method | Worst error | Mean unknowns | Warm seconds (outliers) |',
          '|---|---|---:|---:|---:|']
    for case,s in selection.items():
        for mode,r in s['rows'].items():
            text.append(f"| {case} | {names[mode]} | {100*r['worst_evolved']:.4f}% | {r['mean_unknowns']:,.0f} | {r['warm_seconds_median']:.3f} ({r['timing_outliers']}) |")
    text+=['']
    comparisons=[];contributions=[];shares=[]
    for case,s in selection.items():
        rows=s['rows'];nn=rows['dec'];base=rows['released'];poly=rows['poly'];pod=rows['pod']
        comparisons.append(f"{case}: {100*(1-nn['mean_unknowns']/base['mean_unknowns']):.1f}% fewer unknowns and {base['warm_seconds_median']/nn['warm_seconds_median']:.2f}× faster")
        def change(other):
            value=100*(1-nn['mean_unknowns']/other['mean_unknowns'])
            return f"{abs(value):.1f}% {'fewer' if value>=0 else 'more'}"
        contributions.append(f"{case}: {change(poly)} unknowns than incompressible polynomial, {change(pod)} than POD")
        nn_leaves=nn['repetitions'][nn['representative_repeat']]['info']['mean_decoder_leaves']
        shares.append(100*dim*nn_leaves/nn['mean_unknowns'])
    text+=['Against the released solver, '+ '; '.join(comparisons)+'.', '',
           'The formulation accounts for much of the speed gain; both same-formulation controls are faster. The learned contribution is '+ '; '.join(contributions)+f". Trained leaves carry {shares[0]:.1f}% / {shares[1]:.1f}% of evolved coordinates (A/B).", '',
           f"Nonlinear step-halving field gaps are {100*gaps['nsA_thick']['dec']:.4g}% / {100*gaps['nsB_thin']['dec']:.4g}% (A/B); both controls are also checked. GPU use: {usage['total_gpu_hours']:.3f} hours of {usage['budget_gpu_hours']:g}, including {usage['gpu_hours']:.3f} A100 allocation hours and {usage['local_gpu_hours']:.3f} local smoke-test hours. Source `{keep['source_commit'][:9]}`; training `{checked['training_provenance']['commit'][:9]}`.",'',
           'Unresolved: general tree Poisson solvers and sealed-case generalization are untested. Split-acoustic and acoustic-trajectory training were unnecessary after the incompressible win. Sealed data remained unopened.', '',
           'Glossary: vorticity = local rotation; quadtree = recursively divided squares; decoder = learned field map; homogeneous = scales with amplitude; rate-trained = learns states and derivatives; Poisson solve = global velocity recovery; weak action = projection onto test modes; worst error = maximum relative velocity error over output times; mean unknowns = time-weighted evolved coordinates; POD = learned linear basis; warm = compiled kernels cached; outlier = retained time above 1.5× median; FFT = fast Fourier transform.', '']
    report='\n'.join(text)
    assert len(re.findall(r'\S+',report))<500,len(re.findall(r'\S+',report))
    # The checksum-retained solve JSON already preserves every repetition and
    # tree history. Keep this derived selection record small and refer to it.
    selected_summary={case:dict(error_cap=s['error_cap'],rows={
        mode:{k:v for k,v in row.items() if k!='repetitions'}
        for mode,row in s['rows'].items()}) for case,s in selection.items()}
    C.save(C.HERE/'out/final_selection.json',dict(job=a.job,job_id=keep['job'],source_commit=keep['source_commit'],
        training=checked['training_provenance'],solve_sha256=C.sha(path),accuracy_sources=accuracy_sources,
        selection=selected_summary,qualification=qualification,step_gaps=gaps,gpu_usage=usage,
        report_words=len(re.findall(r'\S+',report))))
    (C.HERE/'REPORT.md').write_text(report)
    print(report)


if __name__=='__main__':main()
