from report import pct,table,read


def section(lines,log):
    z=read('checks/longN.json')['summary']
    config=read('runs/longN/output/result.json')
    threshold=read('report_config.json')['target']
    total=config['T']
    last=config['frames']
    trained=read('checks/fitN.json')['summary']
    title='## What happens over a longer cold-beam transient?'
    final=z['extended'][str(last)]
    frozen=z['frozen'][str(last)]
    if not z['refs_ok']:
        outcome='The reference refinement check failed. These errors are provisional and cannot support an accuracy claim.'
    elif final['qualified']:
        outcome=f"The extended bank met the {threshold:.0%} full-distribution target through $T={total}$."
    else:
        outcome=f"The extended bank missed the {threshold:.0%} full-distribution target at $T={total}$."
    text=(f"{outcome} The worst full-distribution errors were {pct(frozen['worst'][1])} with the original bank "
          f"and {pct(final['worst'][1])} after retraining. The latter corresponds to {pct(final['worst'][0])} of the perturbation at its worst.")
    details=[title,'',text,'',
             f"The original bank was trained through $T={total/3:.2g}$. A new network saw the same training parameters through $T={total}$. "
             f"The largest training reconstruction error at full training width was {pct(trained['training_worst'])} of the perturbation. Both evaluations used width {config['width']}. "
             "This test measures accuracy only. It does not establish nonlinear saturation or speed.",
             '',f"Reference checks relative to the full distribution gave a fine-grid gap of {pct(z['gaps'][0][1])} and estimated time error of {pct(z['gaps'][1][1])}. "
             f"Relative to the perturbation these are {pct(z['gaps'][0][0])} and {pct(z['gaps'][1][0])}.",
             '',"Each window includes all earlier times. Best in span fits each reference frame directly with the bank. It measures the representation limit without any time stepping."]
    rows=[]
    for tag in ('frozen','extended'):
        for frames,value in z[tag].items():
            med,w=value['median'],value['worst']
            rows.append([tag,f'{total*int(frames)/last:.2g}',pct(med[1]),pct(w[1]),pct(w[3]),pct(med[0]),pct(w[0]),value['misses']])
    table(details,['Training','End time','Full median','Full worst','Best in span worst, full','Ripple median','Ripple worst','Full misses'],rows)
    if frozen['worst'][3]>threshold:
        details.append("Even a direct fit to the answers exceeds the target for the frozen bank. More coefficient steps alone cannot fix that limitation.")
    elif frozen['worst'][1]>threshold:
        details.append("The frozen bank can represent the answers within the target. Its evolved coefficients lose accuracy outside the training window.")
    if final["worst"][2]>threshold:
        details.append(f"The harder perturbation criterion would fail. Even fitting every answer separately gives {pct(final['worst'][2])} worst error relative to the perturbation. Increasing only the number of time steps cannot fix that representation limit.")
        text+=' '+details[-1]
    lines.extend(['',*details])
    log.extend(['',title,'',text])
