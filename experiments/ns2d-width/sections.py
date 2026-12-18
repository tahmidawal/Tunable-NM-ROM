"""Numerically grounded report sections shared by both closeout files."""
def diagnosis(f,pct,interval,table):
    c=f['config']
    small,large=c['widths'][0],c['widths'][-1]
    dev=f['choice']['development']
    d=dev['original']
    orig=d['active']
    p=d['projection']['median']
    refit=dev['refit']['active']
    a=orig['rollout']['GAL640']['median']
    b=refit['rollout']['GAL640']['median']
    answer=(f"On development, increasing width from {small} to {large} reduced the original bank’s best aligned error "
            f"from {pct(p[0])} to {pct(p[-1])}. Yet GAL rollout error rose from {pct(a[0])} to {pct(a[-1])}. "
            f"Peak drift from the projected coefficients grew from {pct(orig['peak'][0])} to {pct(orig['peak'][-1])}. "
            f"At the largest width the extra columns carried a median {pct(orig['tail'][-1])} of squared drift at its peak. "
            f"The refit used the same rule for choosing tests and brought the widest GAL error to {pct(b[-1])}.")
    s=d['sensitivity']
    full=d['full']
    num=(
         f"The original bank is orthonormal. Tested mass and step Jacobian condition numbers peaked at "
         f"{max(orig['mass']):.4g} and {max(orig['jac']):.4g}.")
    num+=(f" Dense quadrature changed the residual and Jacobian by at most {max(max(z) for z in orig['dense']):.3g} "
          f"in relative norm. The largest median time and solver changes were "
          f"{pct(max(s['time']))} and {pct(max(s['solver']))}. The coarse and loose controls made both effects "
          "larger at every width. These numerical effects are too small to explain the rise.")
    assert all(x>y for n,h in [('coarse','time'),('loose','solver')] for x,y in zip(s[n],s[h]))
    test=(f"Restoring all tests brought the largest absolute nonlinear power down from {max(orig['power']):.3g} "
          f"to {max(full['power']):.3g}. The widest error fell to {pct(full['rollout']['GAL640']['median'][-1])}, "
          "but the upward trend persisted. Switching to LSPG also preserved the rise. "
          "The comparisons point to how the learned span evolves, with a smaller contribution from test truncation. "
          "They do not identify a single loss term or prove dynamical instability.")
    post=f['post']
    band=post['omitted']
    note=(f"**Post-data diagnostic A2.** The median peak reference norm outside the bank’s allowed Fourier band "
          f"was {pct(band['median'][0])} [{pct(band['median_ci'][0][0])}, {pct(band['median_ci'][1][0])}]. "
          f"Even exact coefficients cannot recover these modes. The refitted width-{large} projection reached "
          f"{pct(dev['refit']['projection']['median'][-1])}, close to that bound. "
          f"Independent sums over velocity and vorticity agreed to {band['gap']:.3g}. "
          f"The following paired ratios compare width {large} to {small} on development only.")
    tab=table(['Bank','Tests','GAL median error ratio [interval]','GAL median drift ratio [interval]'],
              [[bank,t,*[interval(d['value'],d['ci']) for d in (post[bank][t]['error'],post[bank][t]['drift'])]]
               for bank in ('original','refit') for t in ('active','full')])
    return answer,num,test,note,tab

def correction(f):
    a=f['choice']['a1']
    jobs=', '.join(v['job'] for v in a['first_attempts'].values())
    notes=list(a['rechecks'].values())
    return (f"**Retraction A1.** Jobs {jobs} integrated a whole horizon on every restart. "
            f"We withdrew all {sum(n['retracted'] for n in notes)} restart trajectories from those jobs. "
            "Reconstruction verified the saved states but could not check their physical times. "
            f"In the repeats, the first corrected endpoint agreed with continuous integration to "
            f"{max(n['first'] for n in notes):.3g}. Across {sum(n['kept'] for n in notes)} other trajectories, "
            f"the largest change in a frame score was {max(n['gap'] for n in notes):.3g}. "
            "The selection was unchanged. Only the corrected restarts appear in the analysis.")

def timing(f,vector):
    def ratios(src,window):
        panel=src['match'][window]
        return vector([panel[str(r)]['choices'].get('joint',{}).get('speedup') for r in f['config']['widths']],
                      lambda v:f'{v:.4f}×' if v is not None else 'unmatched')
    return (f"With both median and worst error matched, the dense-window classical-to-model time ratios were "
            f"{ratios(f['old'],'dense')} in v3 and {ratios(f,'dense')} with the selected method. "
            f"On the sparse window they were {ratios(f['old'],'outputs')} and {ratios(f,'outputs')}, respectively. "
            "A ratio above unity favors the model.")

def component_costs(f,table):
    panel=f['match']
    def ms(stage):
        return f"{stage['median'][0]*1000:.2f}"
    values=[]
    for r in f['config']['widths']:
        name=panel['dense'][str(r)]['model']
        rec=panel['configurations'][name]
        values.append([r,ms(rec['time']),*[ms(rec['stages'][k]) for k in ('project','evolve','decode')],rec['time']['outliers'][0]])
    return table(['Width','Total ms','Project ms','Evolve ms','Decode ms','Time outliers'],values)

def width_summary(f,pct):
    c=f['config']
    widths=c['widths']
    parts=[]
    for method in ('GAL','LSPG'):
        row=f['floors'][method][-1]
        y=row['median']
        minimum=y.index(min(y))
        factor=f['old'][method]['median'][-1]/y[-1]
        increases=[f"{widths[i-1]} to {widths[i]} by {pct(y[i]/y[i-1]-1)}"
                   for i in range(1,len(y)) if y[i]>y[i-1]]
        trend=('Median error rose from '+', then from '.join(increases)+'.') if increases else 'No adjacent median rose.'
        parts.append(f"{method} had its lowest median at width {widths[minimum]} ({pct(y[minimum])}). {trend} "
                     f"At width {widths[-1]} the v3 median was {factor:.2f} times the new median.")
    return ' '.join(parts)

def criteria(f,pct):
    c=f['config']
    d=f['floors']
    worst=max(max(y['checks'][1]) for panel in d.values() for y in panel[-1:])
    a=f['criteria']
    return (f"The registered repair criterion allows at most a {pct(a['rise'])} rise between adjacent medians. "
            f"It requires a time-converged slope with upper interval endpoint below {a['upper']:g} "
            "and a lower error than v3 at the widest setting. "
            f"The largest final time-refinement distance was {pct(worst)} of the median error "
            f"against the {pct(c['floor'])} cutoff. A negative overall slope can coexist with local increases.")
