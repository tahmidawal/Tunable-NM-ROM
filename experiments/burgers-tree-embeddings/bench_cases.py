"""Frozen benchmark v1 case definitions. Never edit a released version; add a new one.

2D: u_t + u (u_x + u_y) = nu Lap u on the unit square, zero walls, end time 0.25.
3D: u_t + u (u_x + u_y + u_z) = nu Lap u on the unit cube, zero walls, end time 0.25.
Development cases are the four named definitions. Training and test cohorts are seeded
random draws from the same three localized families; the test cohort is sealed: its
references may be generated, but no method is scored on it before the method is frozen.
"""
import json
from pathlib import Path
import numpy as np

VERSION = 'v1'
HERE = Path(__file__).resolve().parent
SEEDS = dict(train=2026113001, test=2026113003)
COUNTS = dict(train=24, test=12)
OUT_IDX = [0, 2, 4, 6, 8, 10]                  # t = 0, .05, .10, .15, .20, .25 of the 11 saved times
EVOLVED = [1, 2, 3, 4, 5]                      # positions of the five evolved outputs inside OUT_IDX
FAMILIES = ['pulse', 'ridge', 'two_pulse']
DEV_LABELS = ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']


def named():
    return json.loads((HERE/'neural/named_cases.json').read_text())['burgers']['cases']


def random_definition(cohort, index):
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS[cohort], index]))
    family = FAMILIES[index % 3]
    if family == 'pulse':
        s = float(np.exp(rng.uniform(np.log(.035), np.log(.075))))
        g = [dict(center=rng.uniform(.25, .65, 2).tolist(), sigma_t=s, sigma_n=s, angle_degrees=0.,
                  amplitude=float(rng.uniform(.8, 1.4)))]
    elif family == 'ridge':
        g = [dict(center=rng.uniform(.3, .6, 2).tolist(), sigma_t=float(rng.uniform(.18, .28)),
                  sigma_n=float(rng.uniform(.025, .04)), angle_degrees=float(rng.uniform(-60., -30.)),
                  amplitude=float(rng.uniform(.8, 1.4)))]
    else:
        g = []
        for low, high, amin, amax in [(.25, .4, 1., 1.5), (.5, .65, .5, 1.)]:
            w = float(rng.uniform(.04, .075))
            g.append(dict(center=rng.uniform(low, high, 2).tolist(), sigma_t=w, sigma_n=w,
                          angle_degrees=0., amplitude=float(rng.uniform(amin, amax))))
    return dict(name=f'{VERSION} {cohort} {family} {index:03d}', background=.15, gaussians=g), family


def cohort(name):
    """List of dict(case, family, definition) for 'dev', 'train' or 'test'."""
    if name == 'dev':
        fam = ['smooth', 'pulse', 'ridge', 'two_pulse']
        return [dict(case=l, family=f, definition=d) for l, f, d in zip(DEV_LABELS, fam, named())]
    rows = []
    for i in range(COUNTS[name]):
        d, f = random_definition(name, i)
        rows.append(dict(case=f'{name}{i:03d}', family=f, definition=d))
    return rows


# 3D: separable definitions so exact sine coefficients need only 1D integrals.
CASES3D = [
    dict(case='dev3A_smooth', family='smooth', background=.8, gaussians=[]),
    dict(case='dev3B_pulse', family='pulse', background=.15,
         gaussians=[dict(amplitude=1.2, center=[.35, .35, .35], sigma=[.045, .045, .045])]),
    dict(case='dev3C_sheet', family='sheet', background=.15,
         gaussians=[dict(amplitude=1.2, center=[.42, .42, .42], sigma=[.025, .23, .23])]),
    dict(case='dev3D_two_pulses', family='two_pulse', background=.15,
         gaussians=[dict(amplitude=1.4, center=[.35, .35, .35], sigma=[.05, .05, .05]),
                    dict(amplitude=.7, center=[.58, .58, .58], sigma=[.07, .07, .07])]),
]


def initial3d(x, y, z, case):
    """u0 = prod sin^2(pi x_a) * (background + sum amplitude * separable Gaussian)."""
    u = case['background']*np.ones(np.broadcast(x, y, z).shape)
    for g in case['gaussians']:
        c, s = g['center'], g['sigma']
        u = u+g['amplitude']*np.exp(-.5*(((x-c[0])/s[0])**2+((y-c[1])/s[1])**2+((z-c[2])/s[2])**2))
    return np.sin(np.pi*x)**2*np.sin(np.pi*y)**2*np.sin(np.pi*z)**2*u
