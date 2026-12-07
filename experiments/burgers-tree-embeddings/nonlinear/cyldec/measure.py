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

def assess(hist,reference,window=2.,max_error=.02):
    t,cd,cl,dp=np.asarray(hist)[:,:4].T
    window=min(window,t[-1]-t[0]);stats=CY.cycle_statistics(t,cd,cl,dp,window) if window>.01 else {}
    # Use the same uniform resampling and parabolic maxima as the retained
    # released estimator; additionally retain every complete cycle's amplitude.
    step=5e-4;tu=np.arange(t[-1]-window,t[-1],step);lift=np.interp(tu,t,cl)
    candidates=[i for i in range(1,len(tu)-1) if lift[i]>lift[i-1] and lift[i]>=lift[i+1] and lift[i]>.5*lift.max()]
    peaks=[]
    for i in sorted(candidates,key=lambda j:-lift[j]):
        if all(abs(tu[i]-tu[j])>=.2 for j in peaks):peaks.append(i)
    refined=[]
    for i in sorted(peaks):
        a,b,c=lift[i-1:i+2];den=a-2*b+c;off=.5*(a-c)/den if den!=0 else 0.
        refined.append([tu[i]+off*step,b-.25*(a-c)*off])
    cycles=[]
    for left,right in zip(refined[:-1],refined[1:]):
        t0,t1=left[0],right[0];mask=(tu>=t0)&(tu<=t1)
        cycles.append(dict(begin=float(t0),end=float(t1),period=float(t1-t0),CD_max=float(np.interp(tu[mask],t,cd).max()),
                           CL_max=float((left[1]+right[1])/2),CL_min=float(lift[mask].min()),
                           dp=float(np.interp((t0+t1)/2,t,dp))))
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
    return dict(statistics=stats,errors=errors,force_admitted=not reasons,force_admission_reasons=reasons,
                force_tier=max_error,numerical_sensitivity_qualified=False)

def repetition_summary(values):
    x=np.asarray(values,float);med=float(np.median(x));mad=float(np.median(abs(x-med)))
    # A robust descriptive outlier count, never a reason to delete a timing.
    flags=abs(x-med)>max(3*1.4826*mad,.1*med)
    return dict(values=x.tolist(),median=med,minimum=float(x.min()),maximum=float(x.max()),outlier_count=int(flags.sum()),
                outlier_rule='absolute deviation exceeds max(3 scaled MAD, 10% median); all observations retained')
