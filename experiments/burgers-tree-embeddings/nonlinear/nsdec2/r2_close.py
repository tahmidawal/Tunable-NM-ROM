"""Generate the closing selection and short report; no hand-entered run values."""
import argparse,json,re,subprocess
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
        trained_share=info.get('reduced_leaf_dimension',0)*info['mean_decoder_leaves']/r['mean_unknowns'],mean_leaves=info['mean_leaves'],
        elliptic_unknowns=info.get('streamfunction_order',4)**2*info['mean_leaves'] if r['backend'].startswith('tree') else None,
        grid=info.get('fft_grid'),poisson_tolerance=item['config'].get('poisson_tol') if r['backend'].startswith('tree') else None,
        fit_iterations=item['config'].get('fit_iters'),source_commit=item['source_commit'],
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
    recipe_path=C.HERE/'out'/a.job/'recipe.json'
    recipe=json.loads(recipe_path.read_text())
    committed=json.loads(subprocess.check_output(['git','show',next(iter(commits))+':experiments/burgers-tree-embeddings/nonlinear/nsdec2/r2_final_recipe.json'],cwd=C.LANE,text=True))
    assert recipe==committed,'final recipe differs from committed source'
    assert {Path(i['file']).name for i in rows}=={f"comparison_{s['label']}.json" for s in recipe},'missing or extra final stage'
    for stage in recipe:
        items=[i for i in rows if Path(i['file']).name==f"comparison_{stage['label']}.json"]
        assert all(all(i['config'][key]==value for key,value in stage.items() if key!='label') for i in items)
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
        final_all_configurations=len(rows),recipe_sha256=C.sha(recipe_path),selection=selected,comparisons=comparison,classical_frontier=classical_frontier,
        total_gpu_hours=usage['total_gpu_hours'],round2_gpu_hours=usage['round2_gpu_hours'],
        primary_learned_win=any(shared_winning_models.values()),shared_winning_models=shared_winning_models,
        coarse_shared_winning_models=frontiers['shared_winning_models']['coarse'],frontiers_sha256=C.sha(frontier_path),
        learned_win_by_form={form:bool(models) for form,models in shared_winning_models.items()},
        selection_rule='fastest fully qualified row at each frozen error ceiling; matched POD has identical trained basis and coordinates, pooling encoder-only aliases; control counts also use the fewest-coordinate qualified row')
    C.save(C.HERE/'out/r2_final_selection.json',result)
    lines=['# Trained vorticity leaves: final Round 2 verdict','',
        'Final development results: one uncontended A100 allocation, one preparatory and five warm invocations per setting. Error, count and time are paired from the median-time invocation.','',
        'Both formulations evolve vorticity. FFT coupling uses an auxiliary periodic grid; native coupling uses local DG fluxes and warm-started tree Poisson solves with a two-level preconditioner. Shared nonlinear decoders and equal-size POD controls are trained on independent flows.','',
        '| Formulation / leaf | nsA: error % / unknowns / seconds | nsB: error % / unknowns / seconds |',
        '|---|---:|---:|']
    for form,label in [('released','P3'),('fft','trained'),('fft','polynomial'),('fft','POD'),('tree','trained'),('tree','polynomial'),('tree','POD'),('spectral','uniform spectral')]:
        cells=[];degrees=[]
        for case in caps():
            q=next(s['value'] for s in selected if s['case']==case and s['form']==form and s['label']==label)
            cells.append('unqualified' if q is None else f"{100*q['error']:.5g} / {q['unknowns']:.7g} / {q['seconds']:.5g}")
            if label=='polynomial' and q is not None:degrees.append('P7' if q['method']=='poly7' else 'P3')
        name=f"{form} / {label}"+(f" ({'/'.join(degrees)})" if degrees else '')
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines+=['', 'Frozen error ceilings: '+', '.join(f"{100*e:.6g}%" for e in caps().values())+' (A/B). Rows select fastest qualified configurations; ratios use smallest control states and fastest control times. New-method rows pass half-step field checks; native rows pass tight Poisson checks; trained polynomial corrections pass resolved small-step references. Full sweeps, failures, repetitions, auxiliary storage and selected models appear in SUMMARY.md.','']
    winning_forms=[form for form,yes in result['learned_win_by_form'].items() if yes]
    lines.append('**Learned-leaf verdict:** '+('both-case strict goal met for '+', '.join(winning_forms)+'.' if winning_forms else 'the strict goal is not met.'))
    for p in comparison:
        if p['trained'] is None:
            s=next(s for s in selected if s['case']==p['case'] and s['form']==p['form'] and s['label']=='trained');q=s['best_error_attempt']
            value='no finite row' if q is None else f"best attempted error {100*q['error']:.5g}%; rejected: {q['qualified']}"
            lines.append(f"{p['case']} {p['form']}: {value}.")
        else:
            parts=[]
            for c in p['controls']:
                name='polynomial' if 'poly' in c['methods'] else 'POD'
                parts.append(f"{c['count_ratio']:.3g}× unknowns / {c['time_ratio']:.3g}× time versus {name}" if c['available'] else f"no qualified {name}")
            lines.append(f"{p['case']} {p['form']}: "+'; '.join(parts)+'.')
    coarse_wins=[form for form,models in result['coarse_shared_winning_models'].items() if models]
    lines.append('Coarser released ceilings: '+('shared-decoder wins for '+', '.join(coarse_wins) if coarse_wins else 'no shared-decoder win')+'.')
    lines+=['','**Tree versus spectral:**']
    for case in caps():
        frontier=next(e.get('tree_vs_spectral') for e in frontiers['entries'] if e['tier']=='fine' and e['case']==case and e['form']=='tree')
        if frontier:
            lines.append(f"{case}: fastest native costs {frontier['time_ratio']:.3g}× spectral time; smallest native uses {frontier['count_ratio']:.3g}× spectral unknowns.")
        else:lines.append(f'{case}: no qualified equal-error comparison.')
    revisions=', '.join(f'`{c[:9]}`' for c in training_commits)
    lines+=['',f"GPU use: {result['round2_gpu_hours']:.6g} additional / {result['total_gpu_hours']:.6g} total hours, including training/failures/local checks. Source `{result['source_commit'][:9]}`; training {revisions}; job {result['slurm']}. Sealed cases and nonperiodic generalization remain untested.",'',
        'Glossary: vorticity measures rotation; streamfunction derivatives give velocity. Decoder means trained nonlinear map; POD means linear fitted basis. DG joins cells through face fluxes; Poisson recovers streamfunction; preconditioning accelerates its iterative solve. FFT transforms Fourier modes; spectral advances those modes directly. P3/P7 are cubic/seventh-degree polynomials. Error is maximum relative velocity error over output times. Unknowns are time-weighted evolving coordinates, excluding fixed weights and auxiliary work arrays. Warm time includes all online work; half-step checks halve the time increment.']
    report='\n'.join(lines)+'\n'
    words=sum(bool(re.search(r'\w',word)) for word in report.split())
    assert words<500,('report word limit excluding Markdown punctuation',words)
    (C.HERE/'REPORT.md').write_text(report)
    notes=C.HERE/'NOTES.md';current=notes.read_text();marker='\n<!-- generated-final-round2 -->\n'
    current=current.split(marker)[0]
    notes.write_text(current+marker+'\n## Final repeated comparison\n\n'+report)
    print('generated',words,'word report;',len(rows),'final configurations')

if __name__=='__main__':main()
