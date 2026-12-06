"""Generate the closing selection and short report; no hand-entered run values."""
import argparse,json,re
from pathlib import Path
import common as C
from r2_report import read_comparisons,caps,qualification,pod_identity


def short(item):
    if item is None:return None
    r=item['row'];info=r['repetitions'][r['representative_repeat']]['info']
    return dict(case=r['case'],backend=r['backend'],method=r['method'],setting=r['setting'],
        model=item['config']['model'],base_p=item['config'].get('base_p',0),leaf_policy=item['config'].get('leaf_policy','economical'),file=item['file'],qualified=qualification(item,True),
        pod_control_identity=pod_identity(item) if r['method'] in ('dec','pod') else None,
        error=r['worst_evolved'],largest_warm_error=r['max_repeat_error'],unknowns=r['mean_unknowns'],seconds=r['warm_seconds_median'],
        times=r['warm_seconds'],outliers=r['timing_outliers'],
        trained_share=info.get('reduced_leaf_dimension',0)*info['mean_decoder_leaves']/r['mean_unknowns'],
        elliptic_unknowns=info.get('streamfunction_order',4)**2*info['mean_leaves'] if r['backend'].startswith('tree') else None,
        grid=info.get('fft_grid',item['config']['grid']),source_commit=item['source_commit'],
        profile={k:info.get(k) for k in ('steps','cg_iterations','fits','exact_fit_reuses','projection_seconds','setup_seconds','tree_changes')})


def choose(items,method=None,model=None):
    pool=[i for i in items if 'warm_seconds' in i['row'] and i['row']['status']=='ok' and
          (method is None or i['row']['method'] in method) and (model is None or i['config']['model']==model)]
    ok=[i for i in pool if qualification(i,True)=='qualified']
    if ok:return min(ok,key=lambda i:i['row']['warm_seconds_median'])
    # Missing qualifying points are displayed as missing, with the best-error
    # attempted row saved separately. Never silently select an unqualified row.
    return None


def dominates_controls(nn,group):
    if qualification(nn,True)!='qualified':return False
    info=nn['row']['repetitions'][nn['row']['representative_repeat']]['info']
    if info['mean_decoder_leaves']<=0:return False
    for modes in ({'poly','poly7','polyhp'},{'pod'}):
        controls=[i for i in group if i['row']['method'] in modes and qualification(i,True)=='qualified'
                  and (modes!={'pod'} or pod_identity(i)==pod_identity(nn))]
        if not controls:return False
        if nn['row']['mean_unknowns']>=min(i['row']['mean_unknowns'] for i in controls):return False
        if nn['row']['warm_seconds_median']>=min(i['row']['warm_seconds_median'] for i in controls):return False
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');a=ap.parse_args();assert a.job.startswith('ns2r2')
    allrows,_=read_comparisons();rows=[i for i in allrows if i['job']==a.job];assert rows
    verified=json.loads((C.HERE/'out/verification.json').read_text());assert verified['status']=='passed'
    v=next(v for v in verified['jobs'] if v['name']==a.job)
    assert all(i['config']['repeats']>=6 and i['config']['end']==1.2 for i in rows)
    assert all(i['measurement_status']=='complete' for i in rows),'final sweep is incomplete'
    usage=json.loads((C.HERE/'out/gpu_usage.json').read_text());b=usage['round2_budget']
    assert usage['round2_gpu_hours']<=b['additional_gpu_hours'] and usage['total_gpu_hours']<=b['effective_ceiling_gpu_hours']
    terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
    assert all(j['state'].split()[0] in terminal for j in usage['jobs'])
    assert {j['name'] for j in usage['jobs']}=={j['name'] for j in verified['jobs']},'an owned job has not been retained and verified'
    assert next(j for j in usage['jobs'] if j['name']==a.job)['state']=='COMPLETED'
    commits={i['source_commit'] for i in rows};assert len(commits)==1
    uuids=set()
    for i in rows:
        d=json.loads((C.HERE/i['file']).read_text())
        assert d['initial_field_evaluation_timed']
        from scorecache import POLICY
        assert d['score_cache_policy']==POLICY
        if 'warm_seconds' in i['row']:
            row=i['row'];rep=row['repetitions'][row['representative_repeat']]
            assert row['field_check_repeat']==row['representative_repeat']
            assert row['warm_seconds_median']==rep['seconds'] and row['worst_evolved']==rep['worst_evolved']
        for rep in i['row']['repetitions']:
            if i['row']['backend'].startswith('tree'):
                assert rep['info']['poisson_diagnostics_scope']=='all RK, setup, predictor solves'
            for s in rep['contention']:
                assert s['own_gpu'] and not s['foreign'];uuids.update(s['own_gpu'])
    assert len(uuids)==1,uuids
    selected=[];comparison=[];classical_frontier={};shared_winning_models={}
    for form in ('fft','tree'):
        by_case=[]
        for case in caps():
            group=[i for i in rows if i['row']['case']==case and (i['row']['backend']=='fft' if form=='fft' else i['row']['backend'].startswith('tree'))]
            by_case.append({i['config']['model'] for i in group if i['row']['method']=='dec' and dominates_controls(i,group)})
        shared_winning_models[form]=sorted(set.intersection(*by_case))
    for case,cap in caps().items():
        caseitems=[i for i in rows if i['row']['case']==case]
        release=[i for i in caseitems if i['row']['backend']=='released' and float(i['row']['setting'].split(':')[1])==.003]
        assert len(release)==1 and release[0]['row']['status']=='ok'
        selected.append(dict(case=case,form='released',label='P3',value=short(release[0])))
        for form in ('fft','tree'):
            group=[i for i in caseitems if (i['row']['backend']=='fft' if form=='fft' else i['row']['backend'].startswith('tree'))]
            winners=[i for i in group if i['row']['method']=='dec' and dominates_controls(i,group)]
            if shared_winning_models[form]:winners=[i for i in winners if i['config']['model']==shared_winning_models[form][0]]
            nn=min(winners,key=lambda i:i['row']['warm_seconds_median']) if winners else choose(group,{'dec'})
            poly=choose(group,{'poly','poly7','polyhp'})
            pod=choose([i for i in group if i['row']['method']=='pod' and (nn is None or pod_identity(i)==pod_identity(nn))],{'pod'})
            for label,item in [('trained',nn),('polynomial',poly),('POD',pod)]:
                attempts=[i for i in group if i['row']['method'] in ({'poly','poly7','polyhp'} if label=='polynomial' else {'dec'} if label=='trained' else {'pod'}) and 'max_repeat_error' in i['row']]
                best=min(attempts,key=lambda i:i['row']['max_repeat_error']) if attempts else None
                selected.append(dict(case=case,form=form,label=label,value=short(item),best_error_attempt=short(best)))
            proof=dict(case=case,form=form,cap=cap,trained=short(nn),controls=[])
            for mode in ({'poly','poly7','polyhp'},{'pod'}):
                controls=[i for i in group if i['row']['method'] in mode and qualification(i,True)=='qualified' and (mode!={'pod'} or nn is None or pod_identity(i)==pod_identity(nn))]
                if not controls:proof['controls'].append(dict(methods=sorted(mode),available=False));continue
                fastest=min(controls,key=lambda i:i['row']['warm_seconds_median']);fewest=min(controls,key=lambda i:i['row']['mean_unknowns'])
                control=dict(methods=sorted(mode),available=True,fastest=short(fastest),fewest=short(fewest))
                if nn is not None:
                    control.update(time_ratio=nn['row']['warm_seconds_median']/fastest['row']['warm_seconds_median'],
                                   count_ratio=nn['row']['mean_unknowns']/fewest['row']['mean_unknowns'])
                proof['controls'].append(control)
            proof['learned_win']=nn is not None and dominates_controls(nn,group)
            comparison.append(proof)
        classical_group=[i for i in caseitems if i['row']['backend'].startswith('uniform')]
        classical=choose(classical_group,{'spectral'})
        classical_ok=[i for i in classical_group if qualification(i,True)=='qualified']
        classical_frontier[case]=dict(fastest=short(classical),fewest=short(min(classical_ok,key=lambda i:i['row']['mean_unknowns'])) if classical_ok else None)
        selected.append(dict(case=case,form='spectral',label='uniform spectral',value=short(classical)))
    def training_history(record):
        revisions={record['commit']}
        for key in ('teacher','resume_training'):
            if key in record:revisions.update(training_history(record[key]))
        return revisions
    training_commits=sorted(set().union(*(training_history(p) for p in v['comparison_training'].values())))
    frontier_path=C.HERE/'out/r2_frontiers.json';frontiers=json.loads(frontier_path.read_text())
    assert frontiers['job']==a.job and frontiers['shared_winning_models']['fine']==shared_winning_models
    result=dict(job=a.job,slurm=v['job'],source_commit=next(iter(commits)),training_commits=training_commits,gpu_uuid=next(iter(uuids)),gpu=rows[0]['meta']['gpu'],caps=caps(),
        final_all_configurations=len(rows),selection=selected,comparisons=comparison,classical_frontier=classical_frontier,
        total_gpu_hours=usage['total_gpu_hours'],round2_gpu_hours=usage['round2_gpu_hours'],
        primary_learned_win=any(shared_winning_models.values()),shared_winning_models=shared_winning_models,
        coarse_shared_winning_models=frontiers['shared_winning_models']['coarse'],frontiers_sha256=C.sha(frontier_path),
        learned_win_by_form={form:bool(models) for form,models in shared_winning_models.items()},
        selection_rule='fastest fully qualified row at each frozen error ceiling; matched POD has identical trained basis and coordinates, pooling encoder-only aliases; control counts also use the fewest-coordinate qualified row')
    C.save(C.HERE/'out/r2_final_selection.json',result)
    lines=['# Trained vorticity leaves: final Round 2 verdict','',
        'Final development-only results; all displayed times come from one uncontended A100 allocation, with one cold and five warm invocations. Each error, count and time belongs to the same invocation.','',
        'Both versions evolve scalar vorticity. FFT coupling reconstructs a periodic auxiliary grid each stage. The native version uses neighboring DG fluxes and a warm-started, two-level-preconditioned SIP Poisson solve; it has no online FFT coupling. Shared decoders and equal-size POD bases are trained on independent flows.','',
        '| Case | Formulation / leaf | Worst error % | Mean evolved unknowns | Warm median s |',
        '|---|---|---:|---:|---:|']
    for s in selected:
        q=s['value'];leaf=s['label']
        if q is not None and leaf=='polynomial':leaf='P7' if q['method']=='poly7' else 'P3 matched' if q['method']=='polyhp' else 'P3 natural'
        name=f"{s['form']} / {leaf}"
        if q is None:lines.append(f"| {s['case']} | {name} | no qualified row | — | — |")
        else:lines.append(f"| {s['case']} | {name} | {100*q['error']:.5g} | {q['unknowns']:.7g} | {q['seconds']:.6g} |")
    lines+=['', 'The error ceilings are '+', '.join(f"{c}: {100*e:.6g}%" for c,e in caps().items())+'. New-method rows also pass independent half-step field checks; native rows pass a tight Poisson field check. Polynomial controls include natural cubic, its matched higher-quadrature version, and degree seven. Counts exclude weights, elliptic work vectors and FFT scratch; every threshold/repetition/failure is in SUMMARY.md.','']
    winning_forms=[form for form,yes in result['learned_win_by_form'].items() if yes]
    lines.append('**Learned-leaf verdict:** '+('the strict goal is met at both ceilings for '+', '.join(winning_forms)+'.' if winning_forms else 'the strict goal is not met.'))
    for p in comparison:
        if p['trained'] is None:
            s=next(s for s in selected if s['case']==p['case'] and s['form']==p['form'] and s['label']=='trained');q=s['best_error_attempt']
            text='no finite measured row' if q is None else f"best error {100*q['error']:.5g}%, {q['unknowns']:.6g} coordinates / {q['seconds']:.5g}s; rejected: {q['qualified']}"
            lines.append(f"{p['case']} {p['form']}: {text}.")
        else:
            parts=[]
            for c in p['controls']:
                name='polynomial' if 'poly' in c['methods'] else 'POD'
                parts.append(f"{c['count_ratio']:.3g}× coordinates / {c['time_ratio']:.3g}× seconds versus {name}" if c['available'] else f"no qualified {name} control")
            lines.append(f"{p['case']} {p['form']}: "+'; '.join(parts)+'.')
    coarse_wins=[form for form,models in result['coarse_shared_winning_models'].items() if models]
    coarse_limits=', '.join(f'{100*v:.5g}%' for v in caps(True).values())
    lines.append(f"Coarser released ceilings ({coarse_limits}): shared-decoder wins in {', '.join(coarse_wins) if coarse_wins else 'neither coupling'}.")
    lines+=['','**Tree versus spectral:**']
    for case in caps():
        native=[s['value'] for s in selected if s['case']==case and s['form']=='tree' and s['value'] is not None]
        spectral=next(s['value'] for s in selected if s['case']==case and s['form']=='spectral')
        if native and spectral:
            fast=min(native,key=lambda x:x['seconds']);few=min(native,key=lambda x:x['unknowns'])
            uniform_few=classical_frontier[case]['fewest']
            lines.append(f"{case}: fastest native row costs {fast['seconds']/spectral['seconds']:.3g}× fastest spectral time; smallest native state uses {few['unknowns']/uniform_few['unknowns']:.3g}× smallest spectral state.")
        else:lines.append(f'{case}: incomplete equal-error qualification; no tree superiority claim.')
    revisions=', '.join(f'`{c[:9]}`' for c in training_commits)
    lines+=['',f"GPU use: {result['round2_gpu_hours']:.6g} additional, {result['total_gpu_hours']:.6g} total hours, including failures/training/local checks. Source `{result['source_commit'][:9]}`; training {revisions}; allocation {result['slurm']}. Sealed cases and nonperiodic generalization remain untested.",'',
        'Glossary: vorticity measures rotation; streamfunction derivatives give velocity. A decoder is a trained nonlinear map; POD is its linear control. DG uses neighboring face fluxes; SIP discretizes the Poisson equation recovering streamfunction. FFT transforms Fourier modes; spectral advances those modes directly. Worst error is maximum relative velocity error at output times. Unknowns are time-weighted evolving coordinates; fixed weights and auxiliary work arrays are additional. Warm median is the middle repeated-solve runtime, including online work; half-step checks halve the time increment.']
    report='\n'.join(lines)+'\n'
    words=sum(bool(re.search(r'\w',word)) for word in report.split())
    assert words<500,('report word limit excluding Markdown punctuation',words)
    (C.HERE/'REPORT.md').write_text(report)
    print('generated',words,'word report;',len(rows),'final configurations')

if __name__=='__main__':main()
