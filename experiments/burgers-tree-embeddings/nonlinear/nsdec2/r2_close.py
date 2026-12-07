"""Generate the closing selection and short report; no hand-entered run values."""
import argparse,ast,json,re,subprocess
from pathlib import Path
import common as C
from r2_report import read_comparisons,caps,qualification,pod_identity


def short(item):
    if item is None:return None
    r=item['row'];info=r['repetitions'][r['representative_repeat']]['info']
    return dict(case=r['case'],backend=r['backend'],method=r['method'],setting=r['setting'],job=item['job'],slurm=item['id'],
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


def control_closure(name,allrows,verified,usage,main_commit):
    """A separate paired panel; never pool its wall times with another job."""
    rows=[i for i in allrows if i['job']==name];assert rows
    v=next(v for v in verified['jobs'] if v['name']==name)
    assert next(j for j in usage['jobs'] if j['name']==name)['state']=='COMPLETED'
    assert all(i['measurement_status']=='complete' and i['config']['repeats']>=6 and i['config']['end']==1.2 and i['row']['case']=='nsB_thin' for i in rows)
    commits={i['source_commit'] for i in rows};assert len(commits)==1;commit=next(iter(commits))
    recipe_path=C.HERE/'out'/name/'recipe.json';recipe=json.loads(recipe_path.read_text())
    path='experiments/burgers-tree-embeddings/nonlinear/nsdec2/'
    committed=json.loads(subprocess.check_output(['git','show',commit+':'+path+'r2_pod_closure_recipe.json'],cwd=C.LANE,text=True))
    assert recipe==committed
    assert {Path(i['file']).name for i in rows}=={f"comparison_{s['label']}.json" for s in recipe}
    for stage in recipe:
        items=[i for i in rows if Path(i['file']).name==f"comparison_{stage['label']}.json"]
        assert all(all(i['config'][key]==value for key,value in stage.items() if key!='label') for i in items)
    # Report/comment changes are allowed; every executed numerical module must
    # have the same syntax tree as in the full sweep.
    modules=['common.py','model.py','solver.py','treesolver.py','treesolver_high.py','treeops.py','spectral.py','job_round2.py','job_r2final.py','job_solve.py','scorecache.py']
    paths=[path+module for module in modules]
    dependencies=[p for p in (C.LANE/'release/adaptive-patch-tree/atree').glob('*.py') if p.name!='__init__.py']+[C.LANE/'release/adaptive-patch-tree/bench/ns_cases.py',C.LANE/'release/adaptive-patch-tree/bench/ns_spectral.py',C.LANE/'nonlinear/nsdec/nscommon.py']
    paths+=['experiments/burgers-tree-embeddings/'+str(p.relative_to(C.LANE)) for p in dependencies]
    for source_path in paths:
        bodies=[subprocess.check_output(['git','show',rev+':'+source_path],cwd=C.LANE,text=True) for rev in (main_commit,commit)]
        assert ast.dump(ast.parse(bodies[0]))==ast.dump(ast.parse(bodies[1])),('numerical closure source differs',source_path)
    # A separate repository change added an import-time x64 guard. Both jobs
    # already enable x64 in their batch environment and assert it in metadata.
    init_path='experiments/burgers-tree-embeddings/release/adaptive-patch-tree/atree/__init__.py'
    init=[ast.parse(subprocess.check_output(['git','show',rev+':'+init_path],cwd=C.LANE,text=True)) for rev in (main_commit,commit)]
    for module in init:
        if module.body and isinstance(module.body[0],ast.Expr) and isinstance(module.body[0].value,ast.Constant) and isinstance(module.body[0].value.value,str):module.body=module.body[1:]
    expected=ast.parse("import os as _os\nimport jax as _jax\nif _os.environ.get('ATREE_ALLOW_FLOAT32') != '1':\n    _jax.config.update('jax_enable_x64', True)\n")
    assert not init[0].body and ast.dump(init[1])==ast.dump(expected),'unexpected package-import change'
    assert all(i['meta']['f64'] and i['meta']['matmul_precision']=='highest' for i in rows)
    uuids=set()
    from scorecache import POLICY
    for i in rows:
        d=json.loads((C.HERE/i['file']).read_text());assert d['initial_field_evaluation_timed'] and d['score_cache_policy']==POLICY
        r=i['row']
        if 'warm_seconds' in r:
            rep=r['repetitions'][r['representative_repeat']]
            assert r['field_check_repeat']==r['representative_repeat'] and r['warm_seconds_median']==rep['seconds'] and r['worst_evolved']==rep['worst_evolved']
        for rep in r['repetitions']:
            if r['backend'].startswith('tree'):assert rep['info']['poisson_diagnostics_scope']=='all RK, setup, predictor solves'
            for record in rep['contention']:
                assert record['own_gpu'] and not record['foreign'];uuids.update(record['own_gpu'])
    assert len(uuids)==1
    native=[i for i in rows if i['row']['backend'].startswith('tree')]
    nn=choose(native,{'dec'});poly=choose(native,{'poly','poly7','polyhp'})
    pod=choose([i for i in native if i['row']['method']=='pod' and (nn is None or pod_identity(i)==pod_identity(nn))],{'pod'})
    spec=choose([i for i in rows if i['row']['backend'].startswith('uniform')],{'spectral'})
    release=next(i for i in rows if i['row']['backend']=='released');assert release['row']['status']=='ok'
    selected=[dict(case='nsB_thin',form='spectral' if label=='uniform spectral' else 'released' if label=='released P3' else 'tree',label=label,value=short(item)) for label,item in [('trained',nn),('polynomial',poly),('POD',pod),('uniform spectral',spec),('released P3',release)]]
    proof=dict(case='nsB_thin',form='tree',cap=caps()['nsB_thin'],trained=short(nn),controls=[],job=name)
    for modes in ({'poly','poly7','polyhp'},{'pod'}):
        pool=[i for i in native if i['row']['method'] in modes and qualification(i,True)=='qualified' and (modes!={'pod'} or nn is None or pod_identity(i)==pod_identity(nn))]
        if not pool:proof['controls'].append(dict(methods=sorted(modes),available=False));continue
        fastest=min(pool,key=lambda i:i['row']['warm_seconds_median']);fewest=min(pool,key=lambda i:i['row']['mean_unknowns'])
        control=dict(methods=sorted(modes),available=True,fastest=short(fastest),fewest=short(fewest))
        if nn is not None:control.update(time_ratio=nn['row']['warm_seconds_median']/fastest['row']['warm_seconds_median'],count_ratio=nn['row']['mean_unknowns']/fewest['row']['mean_unknowns'])
        proof['controls'].append(control)
    proof['learned_win']=nn is not None and dominates_controls(nn,native)
    return dict(job=name,slurm=v['job'],source_commit=commit,gpu_uuid=next(iter(uuids)),gpu=rows[0]['meta']['gpu'],recipe_sha256=C.sha(recipe_path),configurations=len(rows),selection=selected,comparison=proof,operator_source_ast_identical=True,precision_import_change='idempotent x64 import guard; both allocations already enabled and asserted float64',
        scope='separate thin native control panel; all comparisons within this allocation; full original threshold sweeps are retained')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--closure');a=ap.parse_args();assert a.job.startswith('ns2r2')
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
    closure=control_closure(a.closure,allrows,verified,usage,result['source_commit']) if a.closure else None
    if closure:
        result['control_closure']=closure
        result['selection_rule']+='; thin native control closure repeats a preselected trained point and fresh paired controls; never pool wall times across allocations'
        group=[i for i in rows if i['row']['case']=='nsA_thick' and i['row']['backend'].startswith('tree')]
        awin={i['config']['model'] for i in group if i['row']['method']=='dec' and dominates_controls(i,group)}
        bwin={closure['comparison']['trained']['model']} if closure['comparison']['learned_win'] else set()
        result['shared_winning_models']['tree']=sorted(awin & bwin)
        result['learned_win_by_form']['tree']=bool(awin & bwin)
        result['primary_learned_win']=any(result['learned_win_by_form'].values())
    panels=[]
    for case in caps():
        for form in ('fft','tree'):
            values={s['label']:s['value'] for s in selected if s['case']==case and s['form']==form}
            values['uniform spectral']=next(s['value'] for s in selected if s['case']==case and s['form']=='spectral')
            values['released P3']=next(s['value'] for s in selected if s['case']==case and s['form']=='released')
            proof=next(p for p in comparison if p['case']==case and p['form']==form);panel_job=result['slurm']
            assert all(q is None or q['slurm']==panel_job for q in values.values()),'cross-allocation panel value'
            assert all(not c['available'] or (c['fastest']['slurm']==panel_job and c['fewest']['slurm']==panel_job) for c in proof['controls']),'cross-allocation control'
            native_pool=[i for i in rows if i['row']['case']==case and i['row']['backend'].startswith('tree') and qualification(i,True)=='qualified']
            native_fewest=short(min(native_pool,key=lambda i:i['row']['mean_unknowns'])) if native_pool and form=='tree' else None
            panels.append(dict(case=case,form=form,scope='full sweep',slurm=panel_job,values=values,comparison=proof,spectral_fewest=classical_frontier[case]['fewest'],native_fewest=native_fewest))
    if closure:
        values={s['label']:s['value'] for s in closure['selection']};panel_job=closure['slurm'];proof=closure['comparison']
        assert all(q is None or q['slurm']==panel_job for q in values.values()),'cross-allocation closure value'
        assert all(not c['available'] or (c['fastest']['slurm']==panel_job and c['fewest']['slurm']==panel_job) for c in proof['controls']),'cross-allocation closure control'
        native_values=[values.get(k) for k in ('trained','polynomial','POD')];native_values=[v for v in native_values if v is not None]
        panels.append(dict(case='nsB_thin',form='tree',scope='precision closure',slurm=panel_job,values=values,comparison=proof,spectral_fewest=values['uniform spectral'],native_fewest=min(native_values,key=lambda q:q['unknowns']) if native_values else None))
    result['comparative_panels']=panels
    C.save(C.HERE/'out/r2_final_selection.json',result)
    winning_forms=[form for form,yes in result['learned_win_by_form'].items() if yes]
    verdict='Strict learned-leaf goal met for '+', '.join(winning_forms)+'.' if winning_forms else 'The strict learned-leaf goal is not met.'
    lines=['# Trained vorticity leaves: final Round 2 verdict','',verdict,'',
        'Periodic double-shear Navier–Stokes results. Every row shares one uncontended A100 allocation; each setting has one preparatory and five warm solves. Each error/count/time triple belongs to the median-time invocation.','',
        'FFT and native versions evolve vorticity. Native uses local DG fluxes and warm-started, two-level-preconditioned tree Poisson solves. Released polynomial retains weak compressibility. Decoders and equal-size POD bases use independent training flows.','',
        '| Case/coupling/job | Trained | Polynomial | POD | Uniform spectral | Released |',
        '|---|---:|---:|---:|---:|---:|']
    for panel in panels:
        cells=[]
        for label in ('trained','polynomial','POD','uniform spectral','released P3'):
            q=panel['values'].get(label)
            prefix=('P7: ' if q['method']=='poly7' else 'P3: ') if q is not None and label=='polynomial' else ''
            cells.append('unqualified' if q is None else prefix+f"{100*q['error']:.5g}/{q['unknowns']:.7g}/{q['seconds']:.5g}")
        lines.append('| '+f"{panel['case']} {panel['form']}{' check' if panel['scope']=='precision closure' else ''} ({panel['slurm']})"+' | '+' | '.join(cells)+' |')
    lines+=['','Cells contain error (%), unknowns, seconds. Frozen ceilings: '+', '.join(f"{100*e:.6g}%" for e in caps().values())+' (A/B). New-method rows pass half-step field checks; native rows pass tight Poisson checks; polynomial corrections pass resolved small-step references. Full sweeps, failures, repeats, auxiliary storage and models appear in SUMMARY.md.','']
    spectral_counts=', '.join(f"{classical_frontier[case]['fewest']['unknowns']:.7g}" for case in caps())
    lines.append(f'Fastest qualified sweep points are shown; smallest spectral states are {spectral_counts} (A/B).')
    if closure:lines.append('The separate thin native check repeats preselected comparators and tightens POD Poisson precision; no wall-time comparisons cross allocations.')
    lines.append('Ratios below use smallest qualified control states and fastest qualified control times within each panel:')
    for panel in panels:
        p=panel['comparison']
        if p['trained'] is None:
            lines.append(f"{p['case']} {p['form']}: no qualified trained point.")
        else:
            parts=[]
            for c in p['controls']:
                name='polynomial' if 'poly' in c['methods'] else 'POD'
                parts.append(f"{c['count_ratio']:.3g}× unknowns / {c['time_ratio']:.3g}× time versus {name}" if c['available'] else f"no qualified {name}")
            lines.append(f"{p['case']} {p['form']}{' check' if panel['scope']=='precision closure' else ''}: "+'; '.join(parts)+'.')
    coarse_wins=[form for form,models in result['coarse_shared_winning_models'].items() if models]
    lines.append('Original coarse-ceiling sweeps: '+('shared-decoder wins for '+', '.join(coarse_wins) if coarse_wins else 'no shared-decoder win')+'.')
    lines+=['','Tree versus spectral, within native panels:']
    for panel in panels:
        if panel['form']!='tree':continue
        native=[panel['values'].get(k) for k in ('trained','polynomial','POD')];native=[v for v in native if v is not None]
        spec=panel['values']['uniform spectral']
        if native and spec:
            fast=min(native,key=lambda q:q['seconds']);few=panel['native_fewest'];spec_few=panel['spectral_fewest']
            assert few['slurm']==panel['slurm'] and spec_few['slurm']==panel['slurm']
            lines.append(f"{panel['case']}{' check' if panel['scope']=='precision closure' else ''}: fastest native costs {fast['seconds']/spec['seconds']:.3g}× spectral time; smallest native uses {few['unknowns']/spec_few['unknowns']:.3g}× smallest spectral state.")
        else:lines.append(f"{panel['case']}: incomplete equal-error qualification.")
    revisions=', '.join(f'`{c[:9]}`' for c in training_commits)
    sources=' / '.join('`'+c[:9]+'`' for c in [result['source_commit']]+([closure['source_commit']] if closure else []))
    lines+=['',f"GPU use: {result['round2_gpu_hours']:.6g} additional / {result['total_gpu_hours']:.6g} total hours, including training/failures/local checks. Sources {sources}; training {revisions}. Sealed cases and nonperiodic generalization remain untested.",'',
        'Glossary: a leaf is an active square cell; vorticity measures rotation; streamfunction derivatives give velocity. Decoder is a trained nonlinear map; POD is a linear fitted basis. DG joins cells through face fluxes; Poisson recovers streamfunction; preconditioning accelerates its iterative solve. FFT transforms Fourier modes; spectral evolves them directly. P3/P7 mean cubic/seventh-degree polynomials. Weak compressibility allows density changes. Error is maximum relative output velocity error. Unknowns are time-weighted evolving coordinates, excluding weights and auxiliary work arrays. Warm time includes all online work.']
    report='\n'.join(lines)+'\n'
    words=len(report.split())
    assert words<500,('report word limit including Markdown punctuation',words)
    (C.HERE/'REPORT.md').write_text(report)
    notes=C.HERE/'NOTES.md';current=notes.read_text();marker='\n<!-- generated-final-round2 -->\n'
    current=current.split(marker)[0]
    notes.write_text(current+marker+'\n## Final repeated comparison\n\n'+report)
    print('generated',words,'word report;',len(rows),'final configurations')

if __name__=='__main__':main()
