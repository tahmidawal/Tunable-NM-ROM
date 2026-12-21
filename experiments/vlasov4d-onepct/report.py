"""Generate all numerical prose and tables from audited JSON."""
from pathlib import Path
import json
import sys
import numpy as np

check='--check' in sys.argv
names=dict(L='Landau',T='Two-stream',N='Cold beams')
def read(f):
    return json.loads(Path(f).read_text())
def emit(path,lines):
    body='\n'.join(lines).rstrip()+'\n'
    if check: assert body==Path(path).read_text(),path
    else: Path(path).write_text(body)
def pct(x):
    return f'{100*x:.5g}%'
def table(lines,headers,rows):
    lines.extend(['','| '+' | '.join(headers)+' |','|'+'---|'*len(headers)])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')

def generate():
    runs={p.parent.parent.name:read(p) for p in sorted(Path('runs').glob('*/output/result.json'))}
    proofs={key:read(f'checks/{key}.json') for key in runs if Path(f'checks/{key}.json').exists()}
    summary={k:v['summary'] for k,v in proofs.items()}
    a={k:summary['a'+k] for k in names}
    assert all(z['qualified'] for z in a.values())
    sides=runs['aL']['mesh']
    m=len(runs['aL']['rows'])
    n=sides[-1]
    target=read('report_config.json')['target']
    before=runs['dL']
    count=m*len(a)
    worst={k:max(row['worst'][0] for row in z['grids'].values()) for k,z in a.items()}
    number_words="zero one two three four five six seven eight nine ten".split()
    lead=(f"{count} held-out cases, each on {number_words[len(sides)]} output grids, passed the {target:.0%} perturbation target. "
          f"The largest errors over the full ladder were "+', '.join(f"{pct(worst[k])} for {names[k]}" for k in a)+'.')
    lines=['# Accuracy and cost of the trained Vlasov–Poisson bank','',lead,
           f"These are final accuracy results for {m} fresh cases per family on {len(sides)} grids from {sides[0]} to {n} points per axis. "
           "These original parameter boxes are narrow. The grids reuse the same coefficients for each case. The cold beams cover only a short transient.",'']
    log=['# Vlasov–Poisson lane','',lead,'']
    if Path("checks/revised.json").exists():
        from report_revision import leader
        revised=read('checks/revised.json')
        selected=dict(revised['panels'])
        if revised['focus']: selected['N']=revised['focus']
        leader(lines,selected,n)
        if str(n) in revised['focus']:
            best=revised['focus'][str(n)]
            from report_revision import headline
            statement=headline(best,revised,n)
            lines.append(statement)
            log.append(statement)
    from report_coupling import lead as dimensions_lead
    dimensions_lead(lines,log,proofs)
    if Path('checks/warm.json').exists():
        from report_warm import answer
        nonlinear=answer(read('checks/warm.json'))
        lines.extend(["", "**[Earlier narrow nonlinear study](#coupled-nonlinear-counterstreams)**", "", nonlinear, "The narrow family cannot establish a dimension advantage. A lookup table beats the bank and dispatch dominates the lower-dimensional measurements.", ""])
        log.extend(['',nonlinear,''])
    core=['## What caused the meeting errors?','']
    old=[summary['d'+k]['original']['median'][0] for k in 'LT']
    base=before['menu'][0]
    deploy=next(z for z in before['menu'] if z[0]=='deploy')
    diag=summary['dL']
    def full(name): return pct(diag[name]['median'][1])
    rule=[q[3] for q in before['menu'] if q[0] in ('rule64','rule128')]
    text=(f"The {base[1]}-step march alone explains the meeting scores of {pct(old[0])} and {pct(old[1])}. "
          f"The sampled metric used {len(before['sample'])-1} selected times and {before['sample'][0]} nodes per axis, all on the training lattice. Interpolation leaves those scores unchanged. "
          f"At {deploy[1]} steps the off-lattice reconstruction matters on the full grid. Interpolation reduces Landau’s median from {full('direct512')} to {full('deploy')}. "
          f"With interpolation, quadrature sides {rule[0]}, {deploy[3]} and {rule[1]} give {full('rule64')}, {full('deploy')} and {full('rule128')} respectively. "
          "The old timings at different errors cannot establish a speedup at a common target.")
    core.extend([text,''])
    log.append(text)
    core.append(f"Open diagnostic cases only. Sample uses times {before['sample'][1:]} and full uses {before['frames']} at {before['mesh']} points per axis. Each error below is a median of case peaks.")
    rows=[]
    for name,steps,width,b,v,interp in before['menu']:
        values=[pct(q) for k in 'LT' for q in summary['d'+k][name]['median']]
        rows.append([name,steps,width,b,v,'interpolate' if interp else 'direct',*values])
    table(core,['Run','Steps','Width','Rule','Train side','Decode','Landau sample','Landau full','Stream sample','Stream full'],rows)
    lo=min(v['seen'] for v in before['operators'].values())
    core.append(f"The resolution control kept the old test set. Minimum column coverage fell to {pct(lo)} on Landau. This limits what that retraining comparison can isolate. Neither retrained bank was used for qualification.")
    lines.append("")
    lines.append("Peak errors across the main ladder use the departure from equilibrium as the denominator. The longer-horizon challenge below uses a separate target relative to the full distribution.")
    table(lines,["Family","Largest case median","Worst single case","Misses"],[[names[k],pct(max(q["median"][0] for q in z["grids"].values())),pct(worst[k]),sum(q["misses"] for q in z["grids"].values())] for k,z in a.items()])
    lines+=core
    lines+=['','![Worst error on each output grid](figures/accuracy.png)']
    lines+=['','## Fresh cases and complete queries','',
            r"Each case uses the largest $\|f-f_{\rm ref}\|_2/\|f_{\rm ref}-F\|_2$ at the requested times. Full uses $\|f_{\rm ref}\|_2$ instead. Field measures the largest absolute difference in electric energy divided by the largest sampled reference energy including initialization.",
            "Full and field columns show case maxima. The reference is a refined numerical solution. Sampled agreement on coarse grids does not imply that a grid resolves the cold beams. Timings are medians across repetitions and then cases in milliseconds. Stage medians need not add to the median total. Compare clocks only within each family and job."]
    top=[]
    for k,z in a.items():
        r=runs['a'+k]
        lines+=['',f"### {names[k]}",'',
                f"Width {r['width']}, {r['steps']} coefficient steps, {r['tests']['m']:,} offline quadrature nodes, {r['tests']['M']:,} tests. Each query returns {r['frames']} complete distributions through $T={r['T']}$. Job {r['job_id']}."]
        rows=[]
        for size in sides:
            item=z['grids'][str(size)]
            total,enc,solve,decode=item['ms']
            rows.append([size,pct(item['median'][0]),*map(pct,item['worst']),item['misses'],item['outliers'],
                         *[f'{x:.5g}' for x in (enc,solve,decode,total)]])
        table(lines,['Side','Median','Worst','Full','Field','Misses','Slow','Encode ms','Solve ms','Decode ms','Total ms'],rows)
        top.append([names[k],*rows[-1]])
    table(log,['Family','Side','Median','Worst','Full','Field','Misses','Slow','Encode ms','Solve ms','Decode ms','Total ms'],top)
    lines.append("Costs exclude training, assembling weak integrals and compiling the code. Encode uses the input amplitude. Decode includes interpolation and full field reconstruction. Each invocation supplies both its error and timing.")
    lines+=['## Physics checks','',
            "Rates are medians per unit simulation time. Landau uses a damped cosine. Two-stream uses a late-window exponential. Both are finite-time fits, so agreement with the nonlinear reference and agreement with the asymptotic linear dispersion root are separate tests. Cold beams use a short-window density slope and a linear initial-value prediction. There is no saturation claim."]
    table(lines,['Family','Bank rate','Reference rate','Linear prediction','Fine gap','Time estimate'],
          [[names[k],*[f'{x:.6g}' for x in z['rate_median']],*map(pct,z['ref_worst'])] for k,z in a.items()])
    lines.append("The two-stream fit is window-dependent and has not reached a clean asymptotic exponential regime. Its growth rate tracks the nonlinear reference more closely than the linear prediction. The cold-beam density rate alone does not establish distribution accuracy. A linearized slope can agree while the distribution differs.")
    from report_revision import rate_windows
    rate_windows(lines,log)
    lines.append("Fine gap compares a finer grid against the reference interpolant. Time estimate is the step-halving difference divided by three under second-order convergence. The checks do not bound continuum error.")
    if 'fOrder' in proofs:
        from report_revision import orders
        orders(lines,log)
    if Path("checks/revised.json").exists():
        from report_revision import common
        common(lines,log)
    if Path('checks/matched.json').exists():
        from report_match import section
        from report_revision import historical
        hist=['# Historical timing and dimension menus','',
              'These measurements are retained to document the earlier comparisons. See the [updated report](REPORT.md) for the common menus, the real-space solver and the new dimension test.']
        section(hist,[],read('checks/matched.json'))
        if 'cL' in proofs:
            from report_dim import dimensions
            dimensions(hist,[])
        hist+=['','## Glossary','','The [original solver menu](MENU.md) defines the method names, intervals and sources. The [original dimension menu](DIMENSION-MENU.md) defines the symmetry sweep.']
        emit('HISTORY.md',hist)
        lines+=['','The [historical tables](HISTORY.md) preserve the earlier unequal menus and the original additive-wave study. They are superseded by the new comparisons.']
        historical(lines,log)
    if 'obfit' in proofs:
        from report_coupling import section as coupling
        coupling(lines,log,proofs)
    if 'sCap' in proofs:
        from report_warm import section as nonlinear_results
        nonlinear_results(lines,log,proofs,runs)
    if "wMore3" in proofs:
        from report_wide import build
        build(lines,log,proofs,runs)
    if Path('checks/three_freeze.json').exists():
        from report_three import build as compare_models
        compare_models(lines,log,proofs,runs)
    if Path('checks/sites_stats.json').exists():
        from report_sites import output
        output(lines,log,proofs,runs)
    if 'zT3' in proofs and Path('checks/empirical_stats.json').exists():
        from report_empirical import build as empirical_results
        empirical_results(lines,log,proofs,runs)
    if "longN" in proofs:
        from report_long import section as longer
        longer(lines,log)
    lines+=['','## Evidence and provenance','',
            "The [design](DESIGN.md) fixes the parameter boxes, training seeds, grids and timing rules. Each linked archive records the complete configuration, cases, GPU, precision, source hash, outputs and logs. The original replay recomputes neural outputs and Fourier moments but reuses job-computed projections of the reference and block sums. It does not regenerate the reference. The last columns count rejected real-data corruptions. Every attempted corruption must be detected."]
    evidence=[]
    for key,z in proofs.items():
        job=z['job']
        gate=z['gate']
        assert all(gate[t]['failed']==gate[t]['count'] for t in ('swap','shift'))
        evidence.append([f"[{key}](runs/{key}/output/result.json)",job['job'],job['gpu'],job['seconds'],job['commit'][:12],
                         f"{gate['real']['max_gap']:.2g}",gate['swap']['failed'],gate['shift']['failed']])
    table(lines,['Run','Job','GPU','Seconds','Commit','Replay gap','Swaps','Shifts'],evidence)
    swaps=sum(row[-2] for row in evidence)
    shifts=sum(row[-1] for row in evidence)
    msg=f"All {swaps:,} swapped-case checks and {shifts:,} shifted-time checks rejected the corrupted data. Largest accepted scaled replay gap was {max(z['gate']['real']['max_gap'] for z in proofs.values()):.3g}."
    lines.extend([msg,""])
    log.extend(["",msg])
    hours=sum(int(p.read_text().split('|')[3]) for p in Path('runs').glob('*/accounting.txt'))/3600
    usage=f"Tufts gpu partition, vlasov4d-onepct namespace. {len(list(Path('runs').glob('*/accounting.txt')))} jobs used {hours:.4f} GPU-hours. All accepted jobs enabled double precision and highest matmul precision. The wide-family comparator menus explicitly include single precision."
    records={p.parent.name:int(p.read_text().split('|')[3]) for p in Path('runs').glob('*/accounting.txt')}
    extra={k:v for k,v in records.items() if k.startswith(('uN','rN','rL','rT','more','ob')) or k in ('sym','fOrder')}
    warm={k:v for k,v in records.items() if k[0]=='s' and k[1].isupper()}
    three={k:v for k,v in records.items() if k.startswith('x')}
    sites={k:v for k,v in records.items() if k.startswith('y')}
    empirical={k:v for k,v in records.items() if k.startswith('z')}
    if empirical:
        usage+=f" The empirical quadrature round used {len(empirical)} jobs and {sum(empirical.values())/3600:.4f} GPU-hours."
    if sites:
        usage+=f" The sampling sweep used {len(sites)} jobs and {sum(sites.values())/3600:.4f} GPU-hours including exclusions."
        for k,v in sites.items():
            if k not in proofs:
                job=Path(f'runs/{k}/accounting.txt').read_text().split('|')[0]
                note=f"Excluded job {job} after {v} seconds because the full training covariance exhausted GPU memory. Training was repeated in two passes."
                lines.append(note)
                log.append(note)
    if three:
        usage+=f" The three-model follow-up used {len(three)} jobs and {sum(three.values())/3600:.4f} GPU-hours, including exclusions."
        for k in sorted(three):
            if k not in proofs:
                rec=Path(f'runs/{k}/accounting.txt').read_text().split('|')
                msg=f"Excluded job {rec[0]} ({k}) after {three[k]} seconds. The allocator reported out-of-memory errors during the original joint fit. The recovery job operates in smaller blocks."
                lines.extend(['',msg])
                log.extend(['',msg])
    wide={k:v for k,v in records.items() if k[0]=="w" and k[1].isupper()}
    usage+=f" The wider one-period study used {len(wide)} jobs and {sum(wide.values())/3600:.4f} GPU-hours, including all exploratory runs."
    for k,v in wide.items():
        if k not in proofs:
            fields=Path(f"runs/{k}/accounting.txt").read_text().split("|")
            failure=f"Excluded {k}, job {fields[0]}, {fields[2]} after {v} seconds. Its output and clocks are excluded."
            lines.append(failure)
            log.append(failure)
    usage+=f" The coupled nonlinear study used {len(warm)} jobs and {sum(warm.values())/3600:.4f} GPU-hours."
    for k,v in warm.items():
        if k not in proofs:
            job=Path(f'runs/{k}/accounting.txt').read_text().split('|')[0]
            failed=f"Excluded {k}, job {job} ({v} seconds). XLA ran out of memory tuning an oversized native allocation. No measurements from this job enter a comparison."
            log+=['',failed]
            lines+=['',failed]
    usage+=f" The verification follow-up used {len(extra)} jobs and {sum(extra.values())/3600:.4f} GPU-hours, including failed allocations. The initial study used {len(records)-len(extra)-len(warm)-len(wide)-len(three)-len(sites)-len(empirical)} jobs and {(sum(records.values())-sum(extra.values())-sum(warm.values())-sum(wide.values())-sum(three.values())-sum(sites.values())-sum(empirical.values()))/3600:.4f} GPU-hours."
    lines.append(usage)
    lines.extend(["","The first Landau comparator replay required exact equality of floating-point condition estimates from different allocations. Their difference was at roundoff. The verification amendment retains exact parameter and count checks and uses a numerical tolerance for the estimates."])
    if Path('runs/bN/accounting.txt').exists():
        bad=Path('runs/bN/accounting.txt').read_text().split('|')
        msg=f"Rejected cold-beam comparison {bad[0]} ({bad[3]} seconds) after GPU allocation failures. Its clocks and errors are excluded. The replacement keeps the reference on the host and adds the background during the last drift. See the memory amendment in the design."
        lines.extend(['',msg])
        log.extend(['',msg])
    for path in sorted(Path("runs").glob("r*/accounting.txt")):
        z=path.read_text().split("|")
        if z[2]=="COMPLETED": continue
        note=f"Rejected {path.parent.name} in job {z[0]} after {z[3]} seconds. Native cold-beam storage exhausted GPU memory. No partial scores or clocks enter the search."
        lines.append(note)
        log.append(note)
    log.append("Open questions include nonlinear saturation, transfer to larger output grids, and whether the product basis can be compressed further. The original wider comparison fixed the product time step and precision. The follow-up reuses its test inputs. The position sampling study uses a separate fresh cohort. Threshold matches depend on the finite solver menu.")
    log+=['',usage,'','Jobs '+', '.join(str(z['job']['job']) for z in proofs.values())+'.',
          'Full-grid replay reuses job-computed reference projections and block sums. Raw-sample replay checks the reconstruction without those projections. The jobs listed above were accepted. Results are in experiments/vlasov4d-onepct on exp/2026-12-19-vlasov4d-onepct.']
    lines.append("The reproducibility script checks the archived content hashes, numerical summaries, generated Markdown and PNG files. Each chart is generated from the checked summaries and uses one GPU type.")
    lines+=['','## Glossary','',
            '- A bank is a list of learned basis functions. Width counts the functions used. Encode projects the initial wave, solve advances its coefficients, and decode reconstructs the distribution.',
            '- A side counts points along each position and velocity axis. Train side counts velocity samples in the training data. A rule specifies integration points per velocity axis. Tests are the smooth functions used to measure the equation residual.',
            '- A case is a set of input parameters, including amplitude and wave number. Held-out cases were excluded from training and bank selection. The perturbation is the departure from the equilibrium distribution $F$.',
            '- Median is the middle case value and worst is the largest. Misses count cases above the target. Slow counts total times above three times the within-case median. A millisecond is denoted by ms.',
            '- A job is a single GPU allocation. Commit identifies its exact code. Replay gap is the largest scaled disagreement. Swaps change case identity and shifts change output time.']
    lines+=['- FFT is the fast Fourier transform. Delta advances only the perturbation. FD8 applies exact exponentials of an eighth-order centered stencil by FFT. Lin2 and Lin4 solve the linearized waves with different splitting orders.', '- Native solves use the output grid. Coarse solves include interpolation. Transfer can also sample a finer source. The ratio divides solver time by bank time. A bootstrap interval measures how that result changes when cases are resampled.', '- A marginal describes one position and velocity pair. An additive bank shares that marginal across pairs. The tensor count multiplies per-pair quadrature sizes.']
    lines.extend(['- Real uses direct finite differences for advection. Marg solves one nonlinear grid and extends it across coordinate pairs. Strict requires the solver to meet the bank median and maximum. A threshold match only imposes the shared ceiling.',
                  '- Oblique waves vary along multiple coordinates at once. A phase shifts a wave. A mode is one spatial frequency. A snapshot is one field at one time. Codes are coordinates of training snapshots in a learned basis.',
                  '- A moment is an integral against a test function. A node is a numerical integration site. Development cases choose the configuration before the separate test cases are generated. A slope describes how the logarithm of time changes with the logarithm of size.'])
    lines.extend(['- Tensor counts every product site in phase space. Sobol uses a scrambled low-discrepancy sequence. A visit is one draw, possibly repeated. Field sites count the separate auxiliary grid in position.',
                  '- A projection floor is the smallest error possible in the chosen space, even with exact coefficients. A rank limits the number of separated products of a position function and a velocity function.',
                  '- New modes measure the fraction of perturbation energy outside the driven position frequencies and their mean. Warm beams have a finite velocity spread. Final time stops at the source state. Dense time includes reconstruction on the requested grid.'])
    lines.extend(['- In the wider test, POD means proper orthogonal decomposition. It finds velocity functions explaining the variance of the training fields. A tensor site counts a velocity-product quadrature point. A Sobol visit supplies samples for all marginal integrals.',
                  '- The native state is the final internal representation. Common output is charge density relative to neutrality plus electric-field energy. Dense output contains the full distribution on the requested mesh.',
                  '- A batch runs several inputs in one compiled call. JIT means compilation before the timed calls. Payback counts queries needed for online savings to recover setup costs. A dash marks an unavailable comparison or no payback.'])
    lines+=['- Full evaluates the coupling on every training position. Sample uses a smaller position quadrature. Support counts position and joint velocity modes available to the POD surrogate. A stage is one evaluation of the derivative in a time step.',
            '- Latency times one query. Throughput time is the best measured milliseconds per query over the batch menu. Dim counts all space and velocity dimensions. Fit seconds measure offline model construction.']
    lines+=['- EQ is empirical quadrature. It learns positive integration weights by nonnegative least squares (NNLS). Q-DEIM uses pivoted matrix factorization to choose points for interpolation.',
            '- A phase pair gives one sampled position and velocity. Stage work counts the main matrix products per derivative evaluation. Payback counts queries to recover one-time costs. The projection floor is the error left by the best fit within the selected span.']
    emit('REPORT.md',lines)
    emit('LAB-LOG-ENTRY.md',log)


if __name__=='__main__':
    generate()
