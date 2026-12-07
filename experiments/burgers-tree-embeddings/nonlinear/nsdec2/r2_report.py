"""Generate Round 2 tables and eligibility from retained measurement JSONs."""
import argparse,json,pickle,hashlib
import numpy as np
from functools import lru_cache
from pathlib import Path
import common as C


def read_comparisons():
    rows=[];sources=[]
    for folder in sorted((C.HERE/'out').glob('ns2r2*')):
        if not (folder/'retained.json').exists():continue
        keep=json.loads((folder/'retained.json').read_text())
        for path in sorted(folder.glob('comparison*.json')):
            d=json.loads(path.read_text());assert d['status'] in ('complete','running')
            record=next(r for r in keep['files'] if r['file']==str(path.relative_to(C.HERE)))
            assert C.sha(path)==record['sha256']
            sources.append(dict(file=str(path.relative_to(C.HERE)),sha256=C.sha(path),job=keep['job'],commit=keep['source_commit'],status=d['status']))
            measured=list(d['rows']);present={(r['case'],r['setting'],r['method']) for r in measured}
            if d['status']!='complete':
                # Preserve the original incomplete JSON and show every missing
                # configuration explicitly; never manufacture a success row.
                for case in d['config']['cases'].split(','):
                    for spec in d['config']['specs'].split(';'):
                        backend=spec.split(':')[0]
                        modes=['spectral'] if backend.startswith('uniform') else ['released'] if backend=='released' else d['config']['modes'].split(',')
                        for mode in modes:
                            if (case,spec,mode) not in present:measured.append(dict(case=case,backend=backend,method=mode,setting=spec,status='no completed measurement',repetitions=[],exception='incomplete allocation; no complete row retained'))
            for r in measured:rows.append(dict(row=r,config=d['config'],meta=d['meta'],job=keep['name'],id=keep['job'],source_commit=keep['source_commit'],measurement_status=d['status'],file=str(path.relative_to(C.HERE))))
    return rows,sources


@lru_cache(maxsize=2)
def caps(coarse=False):
    d=json.loads((C.HERE/'out/ns2final/solve.json').read_text())
    setting='3:0.01:7' if coarse else '3:0.003:7'
    return {case:next(r['max_repeat_error'] for r in d['rows'] if r['case']==case and r['method']=='released' and r['setting']==setting) for case in ('nsA_thick','nsB_thin')}


@lru_cache(maxsize=None)
def _pod_identity(tag,base_p):
    path=next((C.HERE/'out').glob(f'ns2*/model_{tag}.pkl'))
    model=pickle.loads(path.read_bytes());q=int(model['q'])
    nt=int(model['k'])+(base_p+1)**2+(model.get('architecture')!='homogeneous')
    base=[i*q+j for i in range(base_p+1) for j in range(base_p+1)] if model.get('trained_base_p',0) else [0]
    count=nt-len(base)
    arrays=[(int(level),np.ascontiguousarray(basis[:,:count])) for level,basis in sorted(model['pod'].items())]
    arrays.append(('pooled',np.ascontiguousarray(model['pod_pooled'][:,:count])))
    return hashlib.sha256(pickle.dumps((q,nt,base,arrays),protocol=5)).hexdigest()


def pod_identity(item):
    return _pod_identity(item['config']['model'],item['config'].get('base_p',0))


def qualification(item,require_repeats=False,error_cap=None):
    r=item['row'];cfg=item['config'];cap=caps()[r['case']] if error_cap is None else error_cap;reasons=[]
    if r['status']!='ok':return r['status']
    if r['method']=='dec' and r['repetitions'][r['representative_repeat']]['info']['mean_decoder_leaves']<=0:reasons.append('no active trained leaves')
    if cfg['end']!=1.2:reasons.append('short trajectory')
    if require_repeats and cfg['repeats']<6:reasons.append('fewer than five warm repeats')
    if r['max_repeat_error']>cap:reasons.append('error above cap')
    if 'step_check' not in r:reasons.append('no half-step check')
    else:
        ch=r['step_check']
        if max(ch['errors'][1:])>cap:reasons.append('half-step error above cap')
        if max(ch['gaps'][1:])>=.1*cap:reasons.append('half-step field gap above gate')
    if cfg.get('base_p',0) or (r['backend']=='fft' and float(r['setting'].split(':')[2])>=8) or 'quarter_check' in r:
        ch=r.get('quarter_check')
        if not ch:reasons.append('no resolved small-step check')
        else:
            if max(ch['errors'][1:])>cap:reasons.append('small-step reference error above cap')
            if max(ch['gaps'][1:])>=.1*cap:reasons.append('small-step field gap above gate')
    if r['backend'].startswith('tree'):
        ch=r.get('elliptic_check')
        if not ch:
            if require_repeats:reasons.append('no tighter-Poisson field check')
        else:
            if ch['tolerance']>min(cfg['poisson_tol']/10,1e-7)*(1+1e-12):reasons.append('Poisson reference not tight enough')
            if max(ch['errors'][1:])>cap:reasons.append('tighter-Poisson error above cap')
            if max(ch['gaps'][1:])>=.1*cap:reasons.append('tighter-Poisson field gap above gate')
    return '; '.join(reasons) if reasons else 'qualified'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final-job');a=ap.parse_args();rows,sources=read_comparisons()
    lines=['# Round 2: trained leaves against matched incompressible controls','',
           'Generated by r2_report.py from retained run JSON. '+('Final repeated comparison is identified below; pilots remain provisional.' if a.final_job else 'Research in progress. No learned-leaf win has been established.'),'',
           'Round 1 established an incompressible formulation gain over the released acoustic tree. The stricter goal here is fewer evolved unknowns AND less warm wall time than BOTH the polynomial and equal-size POD controls in the same formulation, on BOTH development cases. It also requires a local tree action and a uniform spectral comparison. [Round 1 report](R1-REPORT.md) and [complete earlier evidence](R1-SUMMARY.md) are preserved.','',
           'All rows pair their own error, time and count. One preparatory pass precedes the displayed warm repetitions; compiled code can persist across thresholds, while each rerun reconstructs its initial state and retains all online work, including any new-shape compilation. Reference scoring is outside the timer; initial field evaluation, fitting, adaptation, elliptic recovery and saved outputs are timed. No timing comparisons are made between different jobs. `tree` uses face-local DG and a warm-started GPU SIP-Poisson solve; `fft` reconstructs the auxiliary uniform quadrature every RK stage; `uniform` directly advances pseudo-spectral vorticity with exact viscous integration. The compact `uniformgal` baseline advances only active Fourier coefficients, initializes by timed oversampled projection, and pads scratch arrays for alias-free products; its evolved count is the active real Fourier dimension, not the FFT grid size. Tree elliptic coefficients and FFT scratch are additional storage, separately identified below. No sealed data have been opened.','',
           '| Case | Fixed fine error ceiling | Field step-gap gate |','|---|---:|---:|']
    for case,cap in caps().items():lines.append(f'| {case} | {100*cap:.7g}% | {100*.1*cap:.7g}% |')
    lines+=['','These ceilings are the actual released fine-row errors from Round 1, frozen before Round 2. Every warm invocation and the independently halved-step trajectory must meet the ceiling; their worst output-field gap must be below the gate. Displayed error/count/time triples use the median-time invocation; qualification conservatively uses the largest warm error. Final rows additionally require five warm repetitions.','']
    lines+=['Final-source runs may cache untimed velocity-field rendering only when the complete output state is byte-identical within the same fixed configuration. Every solver invocation, output state, trajectory count, and relative error is recomputed; full-state digests and reuse flags are retained per output. Runtime also verifies complete serialized-byte equality before reuse. Half-step and tighter-Poisson trajectories receive fresh field rendering. The CPU-only identity/mutation fixture is in out/r2_score_cache_check.json. This changes validation overhead, not reported solve time.','']
    if a.final_job:
        final=json.loads((C.HERE/'out/r2_final_selection.json').read_text());assert final['job']==a.final_job
        lines+=['## Final verdict and equal-error selections','',
                f"Same allocation {final['slurm']}, `{final['gpu_uuid']}`, source `{final['source_commit']}`. "+('A trained-leaf win is established for '+', '.join(k for k,v in final['learned_win_by_form'].items() if v)+'.' if final['primary_learned_win'] else 'The strict trained-leaf goal is not met.'),'',
                'Selections minimize qualified warm time at each ceiling. The POD selection has the same trained linear basis and coordinate count; encoder-only checkpoint aliases are pooled because they leave POD unchanged. A learned-win claim additionally requires fewer coordinates than the smallest qualified polynomial and matched POD controls, and less time than their fastest qualified rows. No interpolation or favorable pairing of separate invocations is used.','',
                '| Case / formulation | Leaf / model / setting | Worst error | Mean evolved unknowns | Warm median | Additional elliptic coefficients | Qualification |','|---|---|---:|---:|---:|---:|---|']
        for s in final['selection']:
            q=s['value']
            if q is None:
                q=s.get('best_error_attempt');detail='no measured row' if q is None else f"best-error attempt {100*q['error']:.7g}%; {q['qualified']}"
                lines.append(f"| {s['case']} / {s['form']} | {s['label']} | — | — | — | — | no qualified row: {detail} |")
            else:
                aux='—' if q['elliptic_unknowns'] is None else f"{q['elliptic_unknowns']:.7g}"
                tolerance='' if q['poisson_tolerance'] is None else f" / Poisson target {q['poisson_tolerance']:g}"
                lines.append(f"| {s['case']} / {s['form']} | {s['label']} / {q['model']} / {q['setting']}{tolerance} | {100*q['error']:.7g}% | {q['unknowns']:.7g} | {q['seconds']:.7g} s | {aux} | {q['qualified']} |")
        if final.get('control_closure'):
            closure=final['control_closure']
            lines+=['','### Thin native POD precision closure','',
                f"Separate paired allocation {closure['slurm']}, `{closure['gpu_uuid']}`, source `{closure['source_commit']}`. The complete main sweep above remains unchanged. Its POD threshold could meet the raw error ceiling while failing the field-sensitivity gate, so the predeclared closure tightens the main Poisson target at that threshold and repeats the trained, polynomial, spectral and released comparators. All numerical operator modules have identical syntax trees. The package import gained an x64 guard between revisions; both allocations already enable and assert float64, so this is idempotent. No timing is combined or compared across allocations. This panel repeats preselected points; it is not a new full threshold sweep.",'',
                '| Leaf | Setting / Poisson target | Error | Mean unknowns | Warm median [all times] | Mean leaves / elliptic coefficients | Qualification |','|---|---|---:|---:|---|---:|---|']
            for s in closure['selection']:
                q=s['value']
                if q is None:lines.append(f"| {s['label']} | — | — | — | — | — | no qualified row | ");continue
                tol='n/a' if q['poisson_tolerance'] is None else f"{q['poisson_tolerance']:g}"
                times=', '.join(f'{t:.7g}' for t in q['times']);aux='—' if q['elliptic_unknowns'] is None else f"{q['elliptic_unknowns']:.7g}"
                lines.append(f"| {s['label']} | {q['setting']} / {tol} | {100*q['error']:.7g}% | {q['unknowns']:.7g} | {q['seconds']:.7g} [{times}] | {q['mean_leaves']:.7g} / {aux} | {q['qualified']} |")
            lines+=['','| Against closure control | Count ratio to smallest | Time ratio to fastest |','|---|---:|---:|']
            for c in closure['comparison']['controls']:
                if c['available'] and 'time_ratio' in c:lines.append(f"| {'polynomial' if 'poly' in c['methods'] else 'matched POD'} | {c['count_ratio']:.7g} | {c['time_ratio']:.7g} |")
            lines+=['',f"The short REPORT.md additionally displays this separately identified native thin-case control panel, alongside all original complete-sweep panels. All {closure['configurations']} closure settings, including any failures, remain in the raw tables below.",'']
        lines+=['','| Case / coupling | Against control | Coordinate ratio to smallest | Time ratio to fastest |','|---|---|---:|---:|']
        for p in final['comparisons']:
            for c in p['controls']:
                if 'time_ratio' in c:lines.append(f"| {p['case']} / {p['form']} | {'polynomial' if 'poly' in c['methods'] else 'matched POD'} | {c['count_ratio']:.7g} | {c['time_ratio']:.7g} |")
        lines+=['','### Selected invocation cost counters','','All components and counters below belong to the same median-time invocation as the selection. Projection includes fitting/regridding and its predictor; setup includes tree geometry and Poisson setup. Section timers measure host wall sections and may defer asynchronous GPU work to later synchronization; only the complete solve time is a synchronized cost. Their remainder includes stepping and output retention, not an isolated neural evaluation timer.','',
                '| Case / formulation / leaf | Mean leaves / trained coordinate share | Steps | CG iterations (all solves) | Leaf fits / exact reuses | Projection seconds | Setup seconds |','|---|---:|---:|---:|---:|---:|---:|']
        for s in final['selection']:
            q=s['value']
            if q is None or s['form'] not in ('fft','tree'):continue
            p=q['profile'];fmt=lambda x:'—' if x is None else f'{x:.7g}'
            lines.append(f"| {s['case']} / {s['form']} / {s['label']} | {q['mean_leaves']:.7g} / {100*q['trained_share']:.5g}% | {fmt(p['steps'])} | {fmt(p['cg_iterations'])} | {fmt(p['fits'])} / {fmt(p['exact_fit_reuses'])} | {fmt(p['projection_seconds'])} | {fmt(p['setup_seconds'])} |")
        frontier_path=C.HERE/'out/r2_frontiers.json'
        if frontier_path.exists():
            frontiers=json.loads(frontier_path.read_text());assert frontiers['job']==a.final_job
            lines+=['','### Both released error tiers','','The fine ceilings above remain the primary Round 2 test. This supplementary analysis also uses the original coarse released ceilings, with the same relative field gates and five warm repetitions. A shared-decoder win requires one common model across both cases.','',
                    '| Tier / case / coupling | Ceiling | Trained candidate error / unknowns / seconds | Coordinate and time ratios versus polynomial | Coordinate and time ratios versus matched POD |','|---|---:|---|---|---|']
            for entry in frontiers['entries']:
                s=entry['selected']
                if s is None:lines.append(f"| {entry['tier']} / {entry['case']} / {entry['form']} | {100*entry['cap']:.7g}% | no qualified trained row | — | — | ");continue
                q=s['trained'];parts=[]
                for c in s['controls']:parts.append(f"{c['count_ratio']:.6g} / {c['time_ratio']:.6g}" if c['available'] else 'no qualified control')
                lines.append(f"| {entry['tier']} / {entry['case']} / {entry['form']} | {100*entry['cap']:.7g}% | {100*q['error']:.7g}% / {q['unknowns']:.7g} / {q['seconds']:.7g} | "+' | '.join(parts)+' |')
            for tier,forms in frontiers['shared_winning_models'].items():lines.append(f"\n{tier} shared winning models: "+('; '.join(f"{form}: {', '.join(models) if models else 'none'}" for form,models in forms.items()))+'.')
        lines+=['','![Measured error–cost tradeoffs](out/r2_tradeoffs.png)','','The displayed error range and counts outside it are explicit on the figure; whiskers span all five warm times. Every finite value and failed setting remains in the full tables below. The original released rows are formulation references; their artificial-acoustic error is not evidence of a learned-leaf benefit.','']
    lines+=['## Measured trained-leaf attempts','',
            'This overview groups each recorded model/configuration and case. Qualification here applies the frozen fine error and half-step gates; exploratory pilots still lack final repetition/elliptic certification. Ratios compare the fastest qualifying trained point with the fastest or smallest qualifying controls from the same allocation and coupling, using POD from the same model. A ratio below one in one column is not a joint learned-leaf win. Full failures and missing measurements remain below.','',
            '| Allocation / model / case / coupling | Recorded / planned trained settings | Fine / coarse half-step qualified | Lowest finite error | Fastest fine-qualified trained unknowns / seconds | Count / time ratio versus polynomial | Count / time ratio versus matched POD |',
            '|---|---:|---:|---:|---|---|---|']
    for source in sources:
        subset=[i for i in rows if i['file']==source['file'] and i['row']['method']=='dec']
        for case,backend in sorted({(i['row']['case'],i['row']['backend']) for i in subset}):
            group=[i for i in subset if i['row']['case']==case and i['row']['backend']==backend]
            recorded=[i for i in group if i['row']['status']!='no completed measurement']
            fine=[i for i in recorded if qualification(i)=='qualified']
            coarse=[i for i in recorded if qualification(i,error_cap=caps(True)[case])=='qualified']
            finite=[i['row']['max_repeat_error'] for i in recorded if 'max_repeat_error' in i['row']]
            err='—' if not finite else f'{100*min(finite):.6g}%'
            candidate=min(fine,key=lambda i:i['row']['warm_seconds_median']) if fine else None
            ratios=[]
            for modes in ({'poly','polyhp','poly7'},{'pod'}):
                # source.job is the Slurm numeric id; item.job is its name.
                controls=[i for i in rows if i['id']==source['job'] and i['row']['case']==case and i['row']['backend']==backend and i['row']['method'] in modes and qualification(i)=='qualified'
                          and (modes!={'pod'} or pod_identity(i)==pod_identity(group[0]))]
                if candidate is None or not controls:ratios.append('—');continue
                cr=candidate['row'];few=min(i['row']['mean_unknowns'] for i in controls);fast=min(i['row']['warm_seconds_median'] for i in controls)
                ratios.append(f"{cr['mean_unknowns']/few:.6g} / {cr['warm_seconds_median']/fast:.6g}")
            c=group[0];value='—' if candidate is None else f"{candidate['row']['mean_unknowns']:.7g} / {candidate['row']['warm_seconds_median']:.7g}"
            lines.append(f"| {c['job']} / {c['config']['model']} / {case} / {backend} | {len(recorded)} / {len(group)} | {len(fine)} / {len(coarse)} | {err} | {value} | "+' | '.join(ratios)+' |')
    lines+=['','Leaf fits count candidate leaf targets, including rate/sensor targets where used; they are not GPU batch-call counts. Exact reuses avoid a fit for an unchanged retained coordinate set.','']
    consistency=sorted((C.HERE/'out').glob('r2_consistency_q*.json'))
    if consistency:
        lines+=['## Native spatial consistency fixtures','','These local fixtures compare the initial thin-case weak rate with independently integrated analytic derivatives. They are numerical debugging, not evolved accuracy or cluster timing results. An earlier coarse-range monotonicity assertion failed; its stdout is retained in out/r2_consistency_initial_failure.txt. The wider refinement range exposes the unresolved derivative errors.','',
                '| Output order / uniform level | Velocity error | Weak-rate error | Advection error | Diffusion error | Actual Poisson residual |','|---|---:|---:|---:|---:|---:|']
        for path in consistency:
            d=json.loads(path.read_text())
            for r in d['rows']:lines.append(f"| {d['q']} / L{r['level']} | {100*r['velocity_error']:.6g}% | {100*r['relative_weak_rate_error']:.6g}% | {100*r['advection_error']:.6g}% | {100*r['diffusion_error']:.6g}% | {r['poisson_residual']:.6g} |")
        lines+=['','The weak rate is the time derivative integrated against local polynomial test modes. These initial-time tests do not certify the adaptive full trajectory; the benchmark field checks below remain mandatory.','']
    hpcheck=C.HERE/'out/r2_hp_identities.json'
    if hpcheck.exists():
        lines+=['## Degree-aware action fixtures','','Local algebra/conservation checks, not benchmark timings. Matched-quadrature polynomial limits agree; changing quadrature for a random discontinuous streamfunction changes the nonlinear LF speed integral and is separately recorded.','',
                '| Mixed mesh | Cubic limit (same quadrature) | Degree-seven limit | Natural cubic G8 (constant velocity) | Random-velocity G8/G16 difference | Circulation rate | Viscous enstrophy rate |','|---|---:|---:|---:|---:|---:|---:|']
        for r in json.loads(hpcheck.read_text())['rows']:lines.append(f"| {r['mixed_tree']} | {r['cubic_limit_relative_difference']:.6g} | {r['degree_seven_limit_relative_difference']:.6g} | {r['natural_cubic_G8_constant_velocity_difference']:.6g} | {r['random_velocity_G8_G16_quadrature_difference']:.6g} | {r['mixed_degree_circulation']:.6g} | {r['viscous_enstrophy_rate']:.6g} |")
        lines+=['','Negative viscous enstrophy rate is dissipation. G8/G16 means eight/sixteen Gauss nodes per axis.','']
    superseded=sorted((C.HERE/'out').glob('superseded_ns2*.json'))
    if superseded:
        lines+=['## Superseded allocations and uncompleted plans','','Cancellation is distinguished from numerical failure. All retained completed rows remain in the full measurement tables. Planned stages below with no completed measurement are not evidence for either success or failure.','']
        for path in superseded:
            plan=json.loads(path.read_text());lines += [f"{plan['name']} ({plan['job']}), source `{plan['source_commit']}`: {plan['reason']}",'',
                '| Stage / model | Retained rows / planned rows | Status | Planned settings |','|---|---:|---|---|']
            for stage in plan['planned_recipe']:
                expected=len(stage.get('cases','nsA_thick,nsB_thin').split(','))*sum(1 if spec.split(':')[0].startswith('uniform') or spec.split(':')[0]=='released' else len(stage.get('modes','poly,dec,pod').split(',')) for spec in stage['specs'].split(';'))
                saved=C.HERE/'out'/plan['name']/f"comparison_{stage['label']}.json"
                d=json.loads(saved.read_text()) if saved.exists() else None
                # A cancelled parent's current child has not yet renamed its file.
                current=C.HERE/'out'/plan['name']/'comparison.json'
                if d is None and current.exists():
                    candidate=json.loads(current.read_text())
                    if candidate['config']['model']==stage['model'] and candidate['config']['specs']==stage['specs']:d=candidate
                n=0 if d is None else len(d['rows']);status='no stage measurement' if d is None else d['status']
                lines.append(f"| {stage['label']} / {stage['model']} | {n} / {expected} | {status} | {stage['specs']} |")
            lines+=['']
    new_data=sorted((C.HERE/'out').glob('ns2r2*/data.json'))
    if new_data:
        lines+=['## Training data lineage','','| Job / tag | Source | Generation grid | Training / validation flows |','|---|---|---:|---:|']
        for path in new_data:
            d=json.loads(path.read_text());cfg=d['config'];lines.append(f"| {path.parent.name} / {cfg['tag']} | {d.get('source','independent physical flows')} | {cfg['N']} | {cfg['ntrain']} / {cfg['nval']} |")
        lines+=['','Solver-trajectory data are discrete-solver targets, not new truth/reference solutions. Derived fine leaves inherit the recorded parent state resolution and are exact restrictions of its stored polynomial; no additional rate-resolution claim is made.','']
    plan=json.loads((C.HERE/'r2_final_recipe.json').read_text());grid=plan[0]['grid'];lmax=plan[0]['lmax']
    lines+=['## Where reduced leaves can be selected','',
        f'The FFT fitting guard requires at least twice the output order in grid samples across each leaf. At grid width {grid}, the table below gives the actual eligible levels through maximum level {lmax}. Both nonlinear and POD leaves also require a stored level-specific training basis. Native quadrature removes the FFT sampling guard, while the stored-basis guard still applies. These are policy eligibility limits, not accuracy guarantees. They explain why additional fine-grid training alone cannot raise the original FFT decoder share: the finest polynomial cells are structurally ineligible there. The higher-order fine-trained native pilots do test those levels.','',
        '| Model | Output order | Stored trained/POD levels | Eligible FFT levels | Eligible native levels |','|---|---:|---|---|---|']
    for tag in sorted({i['config']['model'] for i in rows}):
        path=next((C.HERE/'out').glob(f'ns2*/model_{tag}.pkl'));model=pickle.loads(path.read_bytes());q=int(model['q']);levels=sorted(int(l) for l in model['pod'])
        native=[l for l in levels if 2<=l<=lmax];fft=[l for l in native if grid//2**l>=2*q]
        fmt=lambda levels:', '.join(map(str,levels)) or 'none'
        lines.append(f'| {tag} | {q} | {fmt(levels)} | {fmt(fft)} | {fmt(native)} |')
    lines+=['','The compact native cubic family constructs its mesh from the cubic indicator, then compresses passing cells; it does not gain refinement avoidance from a richer output space. Its latent-coordinate savings therefore need not reduce the number of elliptic cells. The higher-output-order native enrichment pilots can avoid cubic refinement, and are measured separately with matched POD and full degree-seven polynomial controls. Selected mean leaf counts, elliptic work vectors and CG counts quantify this cost distinction above.','']
    lines+=['## Independent training and distillation','','| Run / candidate | Latent / total learned coordinates | Output order / decoder width | Updates | Final validation state RMS by level |','|---|---:|---|---:|---|']
    for path in sorted((C.HERE/'out').glob('ns2r2*/train_*.json')):
        d=json.loads(path.read_text());cfg=d['config'];last=d['log'][-1]
        values=', '.join(f"L{l}: {100*v**.5:.5g}%" for l,v in last['val_mse'].items())
        lines.append(f"| {path.parent.name} / {cfg['tag']} | {cfg['k']} / {cfg['k']+1} | {d['q']} / {cfg['width']} | {last['step']} | {values} |")
    for path in sorted((C.HERE/'out').glob('ns2r2*/distill.json')):
        d=json.loads(path.read_text());lines.append(f"| {path.parent.name} / {d['config']['tag']} | inherited from teacher | inherited order / {d['config']['width']} | {d['log'][-1]['step']} | value+tangent training loss {d['log'][-1]['loss']:.6g}; not a benchmark error |")
    lines+=['','All new models use independently generated float64 training flows. These normalized coefficient errors are representation diagnostics, not evolved velocity errors. Distillation targets the trained teacher and its latent derivative on training leaves; neither development solution enters its loss.','']
    lines+=['## Fitted validation versus equal-size POD','','| Candidate / level | Trained state median / p90 | POD state median / p90 | Trained rate median / p90 | POD rate median / p90 |','|---|---:|---:|---:|---:|']
    for path in sorted((C.HERE/'out').glob('ns2r2*/train_*.json')):
        d=json.loads(path.read_text())
        for level,value in d.get('postfit_validation',{}).items():
            cells=[]
            for key in ('state_squared_errors','pod_state_squared_errors','rate_squared_errors','pod_rate_squared_errors'):
                if key not in value:cells.append('—');continue
                median,p90=np.quantile(np.sqrt(value[key]),[.5,.9])*100
                cells.append(f'{median:.6g}% / {p90:.6g}%')
            lines.append(f"| {d['config']['tag']} / L{level} | "+' | '.join(cells)+' |')
    lines+=['','These diagnostics use the stored independent validation sample lists. Later trainers spread their deterministic validation subsample across the pool; earlier trainers took its leading block, so changes between those sampling schemes are not a paired training improvement.','']
    encoders=sorted((C.HERE/'out').glob('ns2r2*/encoder*.json'))
    if encoders:
        lines+=['## Amortized fitting','','| Candidate | Old / trained encoder / fitted RMS | Old / trained encoder / fitted median |','|---|---|---|']
        for path in encoders:
            d=json.loads(path.read_text());last=d['log'][-1]
            rms=' / '.join(f"{100*np.sqrt(last[key]):.6g}%" for key in ('val_old_state_mse','val_new_state_mse','val_fitted_state_mse'))
            med=' / '.join(f"{100*np.sqrt(np.median(d['validation'][key])):.6g}%" for key in ('old_squared_errors','new_squared_errors','fitted_squared_errors'))
            lines.append(f"| {d['config']['tag']} | {rms} | {med} |")
        lines+=['','Only the encoder changes in this arm; the decoder, POD, coordinate dimension and data remain fixed. The fitted column is the optimized teacher fit, not an achieved zero-iteration online error.','']
    for source in sources:
        group=[r for r in rows if r['file']==source['file']];cfg=group[0]['config'];meta=group[0]['meta']
        backends={i['row']['backend'] for i in group}
        if all(b.startswith('tree') for b in backends):grid_note=f"native DG quadrature; Poisson relative-residual target {cfg['poisson_tol']:g}; grid argument unused, with no online FFT grid"
        elif all(b.startswith('uniform') for b in backends):grid_note='uniform spectral product grids are specified per setting; grid argument unused'
        elif backends=={'released'}:grid_note='released DG quadrature; grid argument unused'
        else:grid_note=f"FFT rows use width {cfg['grid']} ({cfg['grid']**2} scratch values per scalar array); native/released rows do not use that grid, and uniform widths are specified per setting"
        if any(b.startswith('tree') for b in backends) and not all(b.startswith('tree') for b in backends):grid_note+=f"; native Poisson relative-residual target {cfg['poisson_tol']:g}"
        lines += [f"## {group[0]['job']} / {cfg['model']}",'',f"Source `{source['commit']}`; Slurm {source['job']}; {meta['gpu']}. T={cfg['end']:g}, {cfg['repeats']-1} warm repetitions, predictor {cfg.get('predictor',.025):g}, fitting iterations {cfg['fit_iters']}, polynomial correction degree {cfg.get('base_p',0)}, leaf policy {cfg.get('leaf_policy','economical')}, max tree level {cfg['lmax']}; {grid_note}. "+('Repeated measurement.' if cfg['repeats']>=6 else 'Exploratory pilot; timing statistics provisional.'),'',
                  '| Case | Coupling / method | Setting | Worst error | Mean unknowns | Warm median [all times]; outliers | Trained-coordinate share | Tree elliptic unknowns | Qualification |',
                  '|---|---|---|---:|---:|---|---:|---:|---|']
        if source['status']!='complete':lines.insert(len(lines)-3,'Incomplete allocation. Completed rows below are preserved; missing completed measurements are explicitly marked. No complete-sweep claim applies.')
        for item in group:
            r=item['row'];tag=f"{r['backend']} / {r['method']}"
            if 'warm_seconds' not in r:
                lines.append(f"| {r['case']} | {tag} | {r['setting']} | — | — | — | — | — | {r['status']}: {r.get('exception','')} |")
                continue
            rep=r['repetitions'][r['representative_repeat']];info=rep['info'];nt=info.get('reduced_leaf_dimension')
            if nt is None:
                model_file=next((C.HERE/'out').glob(f"ns2*/model_{cfg['model']}.pkl"))
                model=pickle.loads(model_file.read_bytes());nt=model['k']+1
            share=100*nt*info['mean_decoder_leaves']/r['mean_unknowns']
            aux=info.get('streamfunction_order',4)**2*info['mean_leaves'] if r['backend'].startswith('tree') else None
            times=', '.join(f'{v:.6g}' for v in r['warm_seconds'])
            lines.append(f"| {r['case']} | {tag} | {r['setting']} | {100*r['worst_evolved']:.7g}% | {r['mean_unknowns']:.7g} | {r['warm_seconds_median']:.7g} [{times}]; {r['timing_outliers']} | {share:.5g}% | {aux:.7g} | {qualification(item, bool(a.final_job))} |" if aux is not None else f"| {r['case']} | {tag} | {r['setting']} | {100*r['worst_evolved']:.7g}% | {r['mean_unknowns']:.7g} | {r['warm_seconds_median']:.7g} [{times}]; {r['timing_outliers']} | {share:.5g}% | — | {qualification(item, bool(a.final_job))} |")
        diagnostics=[]
        for item in group:
            r=item['row']
            if r.get('exception'):diagnostics.append(f"{r['case']} / {r['method']} / {r['setting']}: {r['exception']}")
            if not r['repetitions']:continue
            cold=r['repetitions'][0]['info'].get('new_kernel_shapes',0)
            growth=[(i,p['info']['new_kernel_shapes'],p['seconds']) for i,p in enumerate(r['repetitions'][1:],1) if p['info'].get('new_kernel_shapes',0)>cold]
            if growth:diagnostics.append(f"{r['case']} / {r['method']} / {r['setting']}: preparatory cache {cold}; warm (invocation, variants, seconds) {growth}; every time retained including online compilation")
        if diagnostics:lines+=['','Diagnostics:']+['\n- '+d for d in diagnostics]
        lines+=['','| Case / method / setting | Half-step error | Worst output-field gap | Maximum tree Poisson residual |','|---|---:|---:|---:|']
        for item in group:
            r=item['row']
            if 'warm_seconds' not in r:continue
            ch=r.get('step_check');err='—' if not ch else f"{100*max(ch['errors'][1:]):.7g}%";gap='—' if not ch else f"{100*max(ch['gaps'][1:]):.7g}%"
            residuals=[p['info']['max_poisson_residual'] for p in r['repetitions'] if 'max_poisson_residual' in p['info']]
            residual='—' if not residuals else f'{max(residuals):.6g}'
            lines.append(f"| {r['case']} / {r['method']} / {r['setting']} | {err} | {gap} | {residual} |")
            if 'elliptic_check' in r:
                e=r['elliptic_check'];lines.append(f"| {r['case']} / {r['method']} / {r['setting']} (tolerance {e['tolerance']:g}) | {100*max(e['errors'][1:]):.7g}% | {100*max(e['gaps'][1:]):.7g}% | {e['info']['max_poisson_residual']:.6g} |")
            if 'quarter_check' in r:
                e=r['quarter_check'];lines.append(f"| {r['case']} / {r['method']} / {r['setting']} (small-step factor {e['factor']:g}) | {100*max(e['errors'][1:]):.7g}% | {100*max(e['gaps'][1:]):.7g}% | — |")
        lines+=['']
    usage=C.HERE/'out/gpu_usage.json'
    if usage.exists():
        u=json.loads(usage.read_text());lines+=['## GPU accounting','',f"Observed {u['observed_utc']}: {u['total_gpu_hours']:.7g} total GPU-hours; {u.get('round2_gpu_hours',0):.7g} Round 2 hours of its additional allowance. Running allocations continue accruing. All failed work, compilation, training and owned local smoke scopes are included.",'']
        lines+=['| Owned Round 2 job | Slurm id | State | Allocated GPU-hours |','|---|---:|---|---:|']
        for r in u['jobs']:
            if r['name'].startswith('ns2r2'):lines.append(f"| {r['name']} | {r['job']} | {r['state']} | {r['elapsed_seconds']/3600:.7g} |")
        lines+=['']
    lines+=['## Source fingerprints','','| File | Job | Commit | SHA256 |','|---|---:|---|---|']
    for s in sources:lines.append(f"| `{s['file']}` | {s['job']} | `{s['commit']}` | `{s['sha256']}` |")
    lines+=['','## Glossary','',
            'Vorticity: local velocity rotation. Decoder: shared trained nonlinear map from leaf coordinates to a field. POD: a linear basis trained on the same data, with the same total per-leaf coordinates. Quadtree: recursively divided squares; its leaves are the active cells. DG: discontinuous Galerkin integration with neighboring face fluxes. SIP: symmetric interior penalty elliptic discretization. CG: conjugate gradients, here preconditioned by local blocks and a fixed geometric coarse space. FFT: fast Fourier transform. Uniform spectral: a classical method advancing Fourier coefficients on a periodic uniform box. Predictor: the time increment used in the local refinement indicator. Setting: coupling, adaptation threshold (or uniform grid width), step-size multiplier, and adaptation interval, separated by colons. Warm/preparatory: fresh reruns with a persistent kernel cache / first solve at that setting; compiled operators can persist across thresholds, and any online compilation remains timed. Worst error: largest relative velocity error over the output times, excluding the stored initial error. Mean unknowns: independently evolved coordinates weighted by physical time. Trained share: those coordinates on nonlinear leaves; fixed weights and elliptic scratch are additional storage. Tree elliptic unknowns: mean streamfunction coefficients solved per stage; they are scratch, not time-integrated. Gate/qualification: the predeclared error and field-sensitivity requirements. Poisson residual: relative norm of the actual elliptic residual. Outlier: a retained warm time above 1.5 times its setting median. Source/SHA256: immutable revision/content fingerprint. Pilot/provisional: incomplete final performance evidence.','']
    (C.HERE/'SUMMARY.md').write_text('\n'.join(lines))
    if not a.final_job:
        (C.HERE/'REPORT.md').write_text('# Round 2 in progress\n\nThe stricter learned-leaf target remains open: trained leaves must beat both matched incompressible polynomial and POD controls in unknowns and warm time on both development cases. Round 1 established a formulation improvement over the released acoustic tree, not that learned-leaf result.\n\nTree-native Poisson and local DG transport are implemented and undergoing complete-trajectory measurement. Compact and distilled trained leaves, batched tangents, step/adaptation sweeps, and uniform spectral controls are being measured. See generated SUMMARY.md for all retained pilot values and numerical qualifications; R1-REPORT.md preserves the earlier result. No final Round 2 superiority claim is made.\n')
    print('Generated summary from',len(rows),'retained comparison rows')

if __name__=='__main__':main()
