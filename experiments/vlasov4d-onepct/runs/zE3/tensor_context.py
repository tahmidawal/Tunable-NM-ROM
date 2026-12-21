"""Interpret only within-job ratios. The change between studies is descriptive."""
import numpy as np
from report import read,table,pct
from report_three import seq,num

def correction(c,runs,hi,two):
    from report_sites import stage
    repeat=[k for k in c if k.startswith('R')]
    def ratios(keys,s,b,m='Sample'):
        return seq(f"{c[k][s][str(b)][m]['ratio']:.3f}×" for k in keys)
    def clocks(s,b,m='Sample'):
        return seq(f"{c[k][s][str(b)][m]['ms']:.2f}" for k in hi)
    def gain(keys):
        return seq(f"{c[k]['state']['0']['Full']['ms']/c[k]['state']['0']['Sample']['ms']:.3f}×" for k in keys)
    sides=seq(int(k[1:]) for k in hi)
    t=c[hi[0]]
    one=t['dense']['2']
    eight=t['dense']['8']
    old=read('checks/three_matched.json')['panels']['3']['2']
    prior=old['dense']
    q=t['dense']['0']['Sample']
    w,h=stage(3,q)
    x,v=t['dense']['0']['Grid']['spec'][1:3]
    spread=[]
    for k in two:
        for mode in c[k]:
            tag=c[k][mode]['64']['Grid']['key']
            raw=runs['yT'+k]['times'][tag]
            spread.append(np.ptp(raw['timing'])/raw['ms'])
    result=[
        f"**6D solve only.** At output sides {sides}, final native state took {clocks('state',1)} ms per sampled query. The grid / sampled ratios were {ratios(hi,'state',1)} for single calls and {ratios(hi,'state',64)} at equal batch 64. Sampling the nonlinear term improved native-state throughput over the full-site factor model by {gain(hi)} in 6D and {gain(repeat)} in the separate 4D repeat.",'',
        f"**Side means output size.** Each per-axis output side also selects a training mesh for the factor model. The grid chooses a source mesh from a side-independent list and interpolates. In 6D it kept {x} position points and {v} velocity points per axis. Changing output size did not force grid refinement. This sweep cannot test grid solve cost proportional to $N^d$.",'',
        f"**The old sampling rule is a uniform tensor trapezoid sub-grid.** It still uses the full training velocity grid for initialization. The main compression is in velocity, with {q['spec'][2]} modes versus {num(v**3)} grid values. Position counts are comparable to or larger than the grid in the higher dimensions. Site contractions consume {w/(w+h):.1%} of the 6D principal work estimate. The table counts position points separately from velocities.",'']
    rows=[]
    for k in [*two,*repeat,*hi]:
        g=c[k]['dense']['0']
        p=int(k[-3])
        rows.append([2*p,int(k[-2:]),num(g['Sample']['spec'][3]**p),num(g['Grid']['spec'][1]**p),num(g['Sample']['spec'][2]),num(g['Grid']['spec'][2]**p)])
    table(result,['Dimensions (repeat for 4D)','Side','Tensor positions','Grid positions','Velocity rank','Grid velocities'],rows)
    result.extend([f"**Dense output.** At equal batch 8, grid / sampled drops from {eight['Sample']['ratio']:.3f}× to {c[hi[1]]['dense']['8']['Sample']['ratio']:.3f}×. The output is responsible for most of the drop. The larger output writes {len(runs['yT'+hi[1]]['quality'][0]['space'])} distributions per query. At batch 8 the sampled dense and final-state clocks are {clocks('dense',8)} and {clocks('state',8)} ms. Differences include reconstruction and output traffic.",'',
        f"**What changed from the earlier paired result?** At the smaller side, the old paired ratio was {prior['Factor']['ratio']['ratio']:.3f}×. The same-batch successor is {one['Sample']['ratio']:.3f}×. The grid clock changed from {prior['Grid']['ms']:.2f} to {one['Grid']['ms']:.2f} ms ({one['Grid']['ms']/prior['Grid']['ms']:.2f}×), while the reduced clock contributed {prior['Factor']['ms']/one['Sample']['ms']:.2f}×. Increasing the common batch from 2 to 8 adds {eight['Sample']['ratio']/one['Sample']['ratio']:.2f}×. This accounting compares ratios across two different cohorts and jobs. It is not a controlled speedup for the sampling method.",'',
        f"**Charge and energy.** Equal batch 64 gives {ratios(hi,'common',64)} under a single configuration selected for all outputs. At batch 2 the smaller-side grid needed {t['common']['2']['Grid']['ms']:.2f} ms, while the earlier separately tuned service used {old['common']['Grid']['ms']:.2f} ms on its own cohort. The joint search cannot establish the gain against a service-tuned grid.",'',
        f"GPU launches dominate 2D even at batch 64. The winning grid repetition range divided by its median spans {min(spread):.0%}–{max(spread):.0%}. The 4D timings at batches 1 and 2 are launch-bound too. Only the model in the 4D repeat faced the tighter development margin. Neither the original selected 2D nor 6D rank pair met it. The original screens stopped at the first primary pass.",''])
    return result
