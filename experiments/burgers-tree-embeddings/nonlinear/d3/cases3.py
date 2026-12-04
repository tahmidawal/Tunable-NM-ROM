"""Seeded family of random 3D TRAINING initial fields (never scored; the four development cases dev3* are never produced here).

u0(x) = prod_a sin^2(pi x_a) * (0.15 + sum_j A_j exp(-0.5 |diag(1/sigma_j) R_j^T (x - c_j)|^2)),  x in the unit cube.

Case i is drawn from numpy's default_rng(SeedSequence([SEED, i])); family = FAMILIES[i % 8]:
  pulse (3 of 8)      one isotropic pulse: sigma log-uniform in [.035, .075], centre uniform in [.25, .65]^3, amplitude in [.8, 1.4]
  sheet (3 of 8)      one thin sheet: thickness sigma_n in [.022, .04], the two in-plane widths independently in [.16, .28], centre in [.3, .6]^3,
                      amplitude in [.8, 1.4]. Orientation: in even blocks of eight cases the normal is within 25 degrees of a random coordinate axis,
                      in odd blocks it is uniform on the sphere; the in-plane rotation is uniform.
  two pulses (2 of 8) one stronger pulse (centre in [.25, .4]^3, amplitude in [1, 1.5]) and one weaker (centre in [.5, .65]^3, amplitude in [.5, 1]),
                      each isotropic with sigma in [.04, .075]
The ranges of the 2D study (bench_cases.random_definition) are kept; the only new ingredient is the random orientation of the sheet.
The development cases use fixed centres/widths and an axis-aligned sheet; with continuous random draws no training case coincides with one.
"""
import numpy as np

SEED = 2026120401
COUNT = 192
FAMILIES = ['pulse', 'sheet', 'two_pulses', 'pulse', 'sheet', 'two_pulses', 'pulse', 'sheet']
BACKGROUND = .15


def _rot_from_normal(n, phi):
    n = n/np.linalg.norm(n); a = np.eye(3)[np.argmin(np.abs(n))]; t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.stack([n, np.cos(phi)*t1+np.sin(phi)*t2, -np.sin(phi)*t1+np.cos(phi)*t2], 1)           # columns: normal, two in-plane axes


def definition(i, seed=SEED):
    rng = np.random.default_rng(np.random.SeedSequence([seed, i])); fam = FAMILIES[i % 8]; I = np.eye(3).tolist()
    if fam == 'pulse':
        s = float(np.exp(rng.uniform(np.log(.035), np.log(.075))))
        g = [dict(center=rng.uniform(.25, .65, 3).tolist(), sigma=[s, s, s], rotation=I, amplitude=float(rng.uniform(.8, 1.4)))]
    elif fam == 'sheet':
        c = rng.uniform(.3, .6, 3).tolist(); sig = [float(rng.uniform(.022, .04)), float(rng.uniform(.16, .28)), float(rng.uniform(.16, .28))]; amp = float(rng.uniform(.8, 1.4))
        aligned = (i // 8) % 2 == 0; v = rng.standard_normal(3); v /= np.linalg.norm(v); axis = int(rng.integers(3)); tilt = np.deg2rad(rng.uniform(0., 25.)); sign = float(rng.choice([-1., 1.])); phi = float(rng.uniform(0, 2*np.pi))
        if aligned:
            e = np.eye(3)[axis]; w = v-(v@e)*e; w /= np.linalg.norm(w); n = sign*(np.cos(tilt)*e+np.sin(tilt)*w)
        else: n = v
        g = [dict(center=c, sigma=sig, rotation=_rot_from_normal(n, phi).tolist(), amplitude=amp)]
    else:
        g = []
        for low, high, amin, amax in [(.25, .4, 1., 1.5), (.5, .65, .5, 1.)]:
            w = float(rng.uniform(.04, .075)); g.append(dict(center=rng.uniform(low, high, 3).tolist(), sigma=[w, w, w], rotation=I, amplitude=float(rng.uniform(amin, amax))))
    return dict(case=f'd3train{i:03d}', family=fam, seed=seed, index=i, background=BACKGROUND, gaussians=g)


def initial(x, y, z, case):
    """Initial field at broadcastable coordinate arrays."""
    u = case['background']*np.ones(np.broadcast(x, y, z).shape)
    for g in case['gaussians']:
        R = np.asarray(g['rotation']); d = [x-g['center'][0], y-g['center'][1], z-g['center'][2]]; q = 0.
        for j in range(3): q = q+((R[0, j]*d[0]+R[1, j]*d[1]+R[2, j]*d[2])/g['sigma'][j])**2
        u = u+g['amplitude']*np.exp(-.5*q)
    return np.sin(np.pi*x)**2*np.sin(np.pi*y)**2*np.sin(np.pi*z)**2*u


def cohort(count=COUNT, seed=SEED):
    return [definition(i, seed) for i in range(count)]
