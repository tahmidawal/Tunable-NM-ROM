"""Flow past a cylinder in a channel: the DFG 2D-2 benchmark (Schaefer & Turek 1996), unsteady, Reynolds 100.

Channel [0, 2.2] x [0, 0.41]; cylinder of diameter 0.1 centred at (0.2, 0.2), slightly off the centre line.
Inflow: parabolic, maximum 1.5 (mean 1). No-slip walls and cylinder. Viscosity 0.001 gives Reynolds 100
(mean velocity x diameter / viscosity). The flow sheds vortices periodically.

Benchmark quantities over one shedding period of the developed flow:
  C_D = 2 F_x / (mean velocity^2 * diameter),  C_L likewise with F_y,
  Strouhal number St = diameter / (period * mean velocity),
  pressure difference between the front (0.15, 0.2) and the back (0.25, 0.2) of the cylinder, half a period after a lift maximum.
"""
import numpy as np

LENGTHS = (2.2, .41)
ROOTS = (16, 3)                                     # nearly square root cells: 0.1375 x 0.1367
CENTER = (.2, .2); RADIUS = .05; DIAMETER = .1; UMEAN = 1.; UMAX = 1.5
FRONT = (.15, .2); BACK = (.25, .2)
# reference values at Reynolds 100: finest level of the FeatFlow reference computation, as reproduced
# (to 4 digits) by the finite-element reference of the study this repository came from
REFERENCE = dict(CD_max=3.2274, CL_max=0.9866, St=0.30184, dp=2.4832)
RANGES_1996 = dict(CD_max=(3.22, 3.24), CL_max=(.99, 1.01), St=(.295, .305), dp=(2.46, 2.50))


def inflow(y):
    return 4*UMAX*y*(LENGTHS[1]-y)/LENGTHS[1]**2


def distance(pts):
    return np.hypot(pts[..., 0]-CENTER[0], pts[..., 1]-CENTER[1])-RADIUS


def cycle_statistics(t, cd, cl, dp, window, step=5e-4, min_period=.2):
    """Benchmark quantities from force histories over the last `window` time units.
    Histories are resampled to a uniform step; lift maxima closer than `min_period` are merged (keeps the largest)."""
    t, cd, cl, dp = map(np.asarray, (t, cd, cl, dp)); tu = np.arange(t[-1]-window, t[-1], step)
    cd, cl, dp = (np.interp(tu, t, f) for f in (cd, cl, dp)); t = tu
    cand = [i for i in range(1, len(t)-1) if cl[i] > cl[i-1] and cl[i] >= cl[i+1] and cl[i] > .5*cl.max()]; peaks = []
    for i in sorted(cand, key=lambda i: -cl[i]):
        if all(abs(t[i]-t[j]) >= min_period for j in peaks): peaks.append(i)
    peaks.sort(); refined = []
    for i in peaks:                                   # parabolic refinement of each lift maximum
        a, b, c = cl[i-1], cl[i], cl[i+1]; den = a-2*b+c; off = .5*(a-c)/den if den != 0 else 0.
        refined.append((t[i]+off*step, b-.25*(a-c)*off))
    if len(refined) < 3: return dict(cycles=max(len(refined)-1, 0))
    tp = np.asarray([r[0] for r in refined]); period = float(np.mean(np.diff(tp))); last = tp[-2]
    one = (t >= last) & (t <= last+period)
    return dict(cycles=len(tp)-1, period=period, St=DIAMETER/(period*UMEAN), CD_max=float(cd[one].max()), CD_min=float(cd[one].min()), CL_max=float(np.mean([r[1] for r in refined])),
                CL_min=float(cl[one].min()), dp=float(np.interp(last+.5*period, t, dp)), period_spread=float(np.ptp(np.diff(tp))/period))
