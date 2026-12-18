"""One self-contained study panel per allocation."""
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import vp
import jax
from scipy.optimize import least_squares

OUT = Path('output')


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=1, allow_nan=False,
                            default=lambda a: a.tolist())+'\n')


def fit_wave(y, dt):
    t = np.arange(len(y))*dt
    keep = t >= 4
    t, y = t[keep], y[keep]/y[0]

    def residual(x):
        g, w, a, b = x
        return np.exp(g*t)*(a*np.cos(w*t)+b*np.sin(w*t))-y
    fit = least_squares(residual, [-.1, 1.4, .8, .15], gtol=1e-13, ftol=1e-13, xtol=1e-13)
    assert fit.success
    return fit.x


def validation(r):
    a, k = .0001, .5
    r.update(a=a, k=k, width=None, target=[-.1533, 1.4156], grids={})
    for n, steps, dt in [(48, 640, .025)] + [(n, 32, vp.T/32) for n in (16, 32, 64)]:
        s, rho, vel, sq = map(np.asarray, vp.history(n, a, k, dt, steps))
        d = dict(N=n, steps=steps, dt=dt, stats=s, drift=abs(s[:, 1:]/s[0, 1:]-1).max(0))
        if n == 48:
            d.update(fit=fit_wave(s[:, 0], dt), fit_start=4)
        r['grids'][str(n)] = d
        print(n, d['drift'], d.get('fit'), flush=True)
        np.savez_compressed(OUT/f'history{n}.npz', rho=rho, vel=vel, sq=sq)
    u = {}
    r['halving'] = {}
    for steps in (16, 32, 64, 128):
        u[str(steps)] = vp.restrict(vp.solve(32, a, k, steps))
        if steps > 16:
            r['halving'][str(steps//2)] = np.asarray(vp.errors(
                u[str(steps//2)], u[str(steps)], vp.restrict(vp.initial(32, a))))
    np.savez_compressed(OUT/'halving.npz', **u)


def main():
    start = time.monotonic()
    attempt, panel = sys.argv[1:]
    assert jax.default_backend() == 'gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision == 'highest'
    print('x64=True precision=highest', flush=True)
    OUT.mkdir()
    r = dict(attempt=attempt, panel=panel, job_id=os.environ['SLURM_JOB_ID'],
             commit=os.environ['SOURCE_COMMIT'], gpu=jax.devices()[0].device_kind,
             jax_backend=jax.default_backend(), jax=jax.__version__, precision='highest',
             dtype='float64', T=vp.T, family='weak Landau', seeds=vp.SEEDS)
    if panel[-1] in "LT":
        import physics
        physics.run(r)
    elif panel == "validate":
        validation(r)
    else:
        import study
        study.run(r)
    r.update(complete=True, elapsed=time.monotonic()-start)
    dump(OUT/'result.json', r)
    (OUT/'COMPLETE').touch()
    print('Finished', panel, r['elapsed'], flush=True)


if __name__ == '__main__':
    main()
