"""Seeded family of TRAINING flows: periodic double shear layers, distinct from the two development cases.

  u(y) = sum over periodic images of [ tanh(rho1 (y - y1)) - tanh(rho2 (y - y2)) ] - 1,     v(x) = sum_m delta_m sin(2 pi k_m x + phi_m)

  rho1, rho2  log-uniform in [20, 120]     (development: 30 and 80, both layers equal)
  y1 in [0.15, 0.35], y2 in [0.65, 0.85]   (development: 0.25, 0.75)
  1 or 2 perturbation modes, k_m in {1, 2, 3}, delta_m log-uniform in [0.02, 0.1], phi_m uniform   (development: one mode, k = 1, delta = 0.05, phi = 0)
  nu log-uniform in [5e-5, 1e-3]           (development: 5e-4 and 1e-4)

Case i uses numpy default_rng([SEED, i]). Training cases: i = 0 .. 255; validation (monitoring only): i = 1000 .. 1015.
With rho1 = rho2 = rho, y1 = .25, y2 = .75, one mode (k = 1, phi = 0) the formula equals bench/ns_cases.py up to tanh(rho/4) - 1 < 1e-6.
The mean of u is 2 (y2 - y1) - 1, generally not zero; the vorticity solver works in the frame moving with the mean velocity, which only shifts
the leaf offsets (the decoder never sees a leaf's mean).
"""
import numpy as np

SEED = 20261204; TIMES = [round(.1*k, 1) for k in range(13)]


def case(i):
    r = np.random.default_rng([SEED, i]); lu = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); nm = int(r.integers(1, 3))
    return dict(case=f'nstrain{i:04d}', seed=[SEED, i], rho1=lu(20, 120), rho2=lu(20, 120), y1=float(r.uniform(.15, .35)), y2=float(r.uniform(.65, .85)),
                modes=[dict(k=int(r.integers(1, 4)), delta=lu(.02, .1), phi=float(r.uniform(0, 2*np.pi))) for _ in range(nm)], nu=lu(5e-5, 1e-3))


def dev_like(c):
    """A development case (bench/ns_cases.py entry) written in this family's parameters; used only to test the generator and the solver."""
    return dict(case=c['case'], rho1=c['rho'], rho2=c['rho'], y1=.25, y2=.75, modes=[dict(k=1, delta=c['delta'], phi=0.)], nu=c['nu'])


def velocity(x, y, c):
    u = -1.+0*x
    for j in (-1, 0, 1): u = u+np.tanh(c['rho1']*(y-c['y1']-j))-np.tanh(c['rho2']*(y-c['y2']-j))
    return u, sum(m['delta']*np.sin(2*np.pi*m['k']*x+m['phi']) for m in c['modes'])+0*y


def vorticity(x, y, c):
    """omega = v_x - u_y."""
    uy = 0*x
    for j in (-1, 0, 1): uy = uy+c['rho1']/np.cosh(c['rho1']*(y-c['y1']-j))**2-c['rho2']/np.cosh(c['rho2']*(y-c['y2']-j))**2
    return sum(2*np.pi*m['k']*m['delta']*np.cos(2*np.pi*m['k']*x+m['phi']) for m in c['modes'])-uy
