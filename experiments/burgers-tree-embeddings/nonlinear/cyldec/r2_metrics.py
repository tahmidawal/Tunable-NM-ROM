"""Independent physical-time integration of retained tree/type events."""
import numpy as np

def natural_event_metrics(row,end,begin,initial_leaves,degree,pressure_degree):
    state=float(initial_leaves);last=0.;total=0.
    for event in [*row['changes'],[end,None]]:
        t=event[0];duration=max(0.,min(t,end)-max(last,begin));total+=duration*state
        if event[1] is not None:state=float(event[1])
        last=t
    leaves=total/(end-begin)
    return dict(begin=begin,end=end,mean_leaves=leaves,mean_unknowns=2*(degree+1)**2*leaves,
        mean_pressure_coefficients=(pressure_degree+1)**2*leaves)

def event_metrics(row,end,begin=0.):
    # State after each event: leaves, reduced leaves, wake leaves, fixed reduced
    # coordinates, active reduced coordinates, wake area, reduced area.
    state=np.array([row['initial_leaves'],0,row['initial_wake_leaves'],0,0,row['initial_wake_area'],0.],float)
    sums=np.zeros(7);last=0.
    for event in [*row['changes'],[end,None]]:
        t=event[0];duration=max(0.,min(t,end)-max(last,begin));sums+=duration*state
        if event[1] is not None:state=np.array([event[1],event[2],event[4],event[7],event[8],event[5],event[6]],float)
        last=t
    duration=end-begin;L,R,W,F,Z,WA,RA=sums
    total=18*(L-R)+F+Z;wake=18*(W-R)+F+Z
    return dict(begin=begin,end=end,mean_unknowns=total/duration,mean_pressure_coefficients=4*L/duration,
        mean_leaves=L/duration,mean_reduced_leaves=R/duration,mean_native_unknowns=18*(L-R)/duration,
        mean_fixed_reduced_unknowns=F/duration,mean_reduced_coordinates=Z/duration,
        reduced_coordinate_fraction=Z/max(total,1e-30),wake_reduced_coordinate_fraction=Z/max(wake,1e-30),
        wake_reduced_leaf_fraction=R/max(W,1e-30),wake_reduced_area_fraction=RA/max(WA,1e-30))

def energy_diagnostic(row,begin):
    activity=np.asarray(row.get('coordinate_activity',[]))
    if not activity.size:return None
    values=activity[activity[:,0]>=begin-1e-12]
    if not len(values):return None
    share=values[:,3]/np.maximum(values[:,3]+values[:,4],1e-30)
    return dict(samples=len(values),median_reduced_field_share_of_nonmean_energy_on_reduced_leaves=float(np.median(share)),
        minimum_latent_norm=float(values[:,1].min()),minimum_latent_rate_norm=float(values[:,2].min()),
        note='Sampled diagnostic on reduced leaves only, excluding their velocity means. It is the learned component only for trained kind; POD/untrained are controls. It is not a whole-wake energy fraction or a learned-over-POD force win.')
