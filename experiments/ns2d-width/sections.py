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
