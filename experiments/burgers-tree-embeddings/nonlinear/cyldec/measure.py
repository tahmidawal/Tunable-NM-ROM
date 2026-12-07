"""Force admission and complete-run timing from one invocation's raw samples."""
import time
import numpy as np
from bench import cylinder_case as CY

class Observer:
    """Sample clock includes host diagnostics, adaptation and checkpoint I/O.

    The first clock is before solver construction-independent initialization.
    End is replaced after final state/history retention. The final-window cost
    therefore includes final output and every regrid inside that window.
    """
    def __init__(self,configuration_seconds=0.):
        self.configuration_seconds=configuration_seconds
        self.start=time.perf_counter();self.trace=[[0.,0.]];self.history=[]
    def sample(self,t):self.trace.append([float(t),time.perf_counter()-self.start])
    def watch(self,solver):
        name='diagnostics_mixed' if hasattr(solver,'diagnostics_mixed') else 'diagnostics'
        original=getattr(solver,name)
        def wrapped(*args,**kwargs):
            value=original(*args,**kwargs)
            # Polynomial implicit diagnostics also evaluate a tentative velocity
            # at the same time. The physical final state is evaluated first.
            if not self.history or value[0]>self.history[-1][0]:self.history.append(value)
            return value
        setattr(solver,name,wrapped)
        return lambda:setattr(solver,name,original)
    def checkpoint(self,path):
        path=__import__('pathlib').Path(path);temp=path.with_suffix('.tmp.npz')
        h=np.asarray(self.history)
        np.savez_compressed(temp,history=h,wall_trace=np.asarray(self.trace));temp.replace(path)
    def finish(self,end,window=2.):
        elapsed=time.perf_counter()-self.start+self.configuration_seconds
        a=np.asarray(self.trace);a[1:,1]+=self.configuration_seconds;a[-1]=[end,elapsed]
        begin=max(0.,end-window);w0=float(np.interp(begin,a[:,0],a[:,1]))
        return dict(measurement_version=2,configuration_seconds=self.configuration_seconds,wall_seconds=elapsed,seconds_per_time=elapsed/end,
                    developed_window_begin=begin,developed_window_end=end,
                    developed_window_seconds=elapsed-w0,developed_seconds_per_time=(elapsed-w0)/(end-begin),
                    sample_wall_trace=a.tolist())

def peak_vertices(t,y):
    vertices=[]
    for i in range(1,len(t)-1):
        if y[i]>y[i-1] and y[i]>=y[i+1]:
            x=t[i-1:i+2]-t[i];aa,bb,cc=np.polyfit(x,y[i-1:i+2],2)
            shift=float(np.clip(-bb/(2*aa),x[0],x[-1])) if aa<0 else 0.
            vertices.append((float(t[i]+shift),float(aa*shift**2+bb*shift+cc)))
    return vertices

def interval_maximum(t,y,begin,end,vertices=None):
    x=y[(t>=begin)&(t<=end)].tolist()+[float(np.interp(begin,t,y)),float(np.interp(end,t,y))]
    x += [v for tt,v in (peak_vertices(t,y) if vertices is None else vertices) if begin<=tt<=end]
    return max(x)

def assess(hist,reference,window=2.,max_error=.02):
    t,cd,cl,dp=np.asarray(hist)[:,:4].T
    window=min(window,t[-1]-t[0]);begin=t[-1]-window
    legacy=CY.cycle_statistics(t,cd,cl,dp,window) if window>.01 else {}
    # Refine the native samples, not the piecewise-linear resampling. The
    # latter suppresses the sub-sample peak correction and creates artificial
    # period spread even on an exactly periodic analytic signal.
    candidates=[x for x in peak_vertices(t,cl) if begin<=x[0]<=t[-1] and x[1]>.5*cl[t>=begin].max()]
    peaks=[]
    for candidate in sorted(candidates,key=lambda x:-x[1]):
        if all(abs(candidate[0]-x[0])>=.2 for x in peaks):peaks.append(candidate)
    refined=sorted(peaks);cycles=[];cd_vertices=peak_vertices(t,cd)
    for left,right in zip(refined[:-1],refined[1:]):
        t0,t1=left[0],right[0]
        cycles.append(dict(begin=t0,end=t1,period=t1-t0,CD_max=interval_maximum(t,cd,t0,t1,cd_vertices),
                           CL_max=float((left[1]+right[1])/2),CL_min=-interval_maximum(t,-cl,t0,t1),
                           dp=float(np.interp((t0+t1)/2,t,dp))))
    stats=dict(cycles=len(cycles))
    if len(refined)>=3:
        periods=np.diff([x[0] for x in refined]);period=float(periods.mean());t0=refined[-2][0]
        stats.update(period=period,St=CY.DIAMETER/(period*CY.UMEAN),period_spread=float(np.ptp(periods)/period),
                     CD_max=interval_maximum(t,cd,t0,t0+period,cd_vertices),CD_min=-interval_maximum(t,-cd,t0,t0+period),
                     CL_max=float(np.mean([x[1] for x in refined])),CL_min=-interval_maximum(t,-cl,t0,t0+period),
                     dp=float(np.interp(t0+.5*period,t,dp)))
    drifts={}
    for key in ('CD_max','CL_max','dp'):
        x=np.array([c[key] for c in cycles]);drifts[key]=float(np.ptp(x)/max(abs(np.mean(x)),1e-30)) if len(x)>=2 else None
    drift=max(drifts.values()) if drifts and all(x is not None for x in drifts.values()) else None
    stats.update(cycle_amplitude_spread=drift,cycle_spreads=drifts,complete_cycles=cycles,lift_peaks=refined)
    errors={k:abs(stats[k]/v-1) if k in stats else None for k,v in reference.items()} if reference else None
    reasons=[]
    if stats.get('cycles',0)<4:reasons.append('fewer than four cycles')
    if stats.get('period_spread',1)>=.005:reasons.append('period spread at least 0.5%')
    if drift is None or drift>=.005:reasons.append('cycle amplitude spread absent or at least 0.5%')
    if errors is None:reasons.append('no qualified reference')
    elif any(v is None or v>max_error for v in errors.values()):reasons.append('one or more force errors exceed tier')
    return dict(statistics=stats,legacy_statistics=legacy,statistics_estimator='quadratic extrema of native samples',
                errors=errors,force_admitted=not reasons,force_admission_reasons=reasons,
                force_tier=max_error,numerical_sensitivity_qualified=False)

def repetition_summary(values):
    x=np.asarray(values,float);med=float(np.median(x));mad=float(np.median(abs(x-med)))
    # A robust descriptive outlier count, never a reason to delete a timing.
    flags=abs(x-med)>max(3*1.4826*mad,.1*med)
    return dict(values=x.tolist(),median=med,minimum=float(x.min()),maximum=float(x.max()),outlier_count=int(flags.sum()),
                outlier_rule='absolute deviation exceeds max(3 scaled MAD, 10% median); all observations retained')
