"""B10 3D regime sweep and benchmark v1 3D references: uniform spectral resolution needed in 3D.

Classical only. Spectral sine / ETDRK4 (vendor.pscore, d = 3) on uniform resolutions for the four
separable 3D cases in bench_cases.CASES3D. Errors against the finest finite level, current-time L2.
"""
import argparse, time
from functools import lru_cache
from common import *
import bench_cases as B
from vendor import pscore as P

TOLS = [.01, .005, .001]
BLOCKS = 5                                   # outputs at t = .05 ... .25


def dt_for(n, factor=8):
    return .05/int(np.ceil(.05*factor*n))


@lru_cache(None)
def trajectory(N, dt, nu):
    co = P.etdrk4_coefs(P.lin_eig(N, 3, nu), dt, 32); steps = round(.05/dt)
    @jax.jit
    def run(b0, co):
        def step(v):
            nv, _ = P.nonlinear(v, N, 3); a = co['E2']*v+co['Q']*nv
            na, _ = P.nonlinear(a, N, 3); b = co['E2']*v+co['Q']*na
            nb, _ = P.nonlinear(b, N, 3); c = co['E2']*a+co['Q']*(2*nb-nv)
            nc, _ = P.nonlinear(c, N, 3)
            return co['E']*v+co['f1']*nv+2*co['f2']*(na+nb)+co['f3']*nc
        def block(v, _):
            v = jax.lax.fori_loop(0, steps, lambda i, x: step(x), v)
            return v, v
        _, v = jax.lax.scan(block, b0, None, length=BLOCKS)
        return jnp.concatenate([b0[None], v])
    return lambda b: run(b, co)


def coefficients(case, N):
    """Exact sine coefficients of the separable initial field from 1D composite Gauss integrals."""
    x, w = P.composite_gl(64, 32); base = np.sin(np.pi*x)**2
    g0 = P.sine_integrals(base, x, w, N)
    b = case['background']*np.einsum('i,j,k->ijk', g0, g0, g0)
    for g in case['gaussians']:
        ax = [P.sine_integrals(base*np.exp(-.5*((x-c)/s)**2), x, w, N) for c, s in zip(g['center'], g['sigma'])]
        b = b+g['amplitude']*np.einsum('i,j,k->ijk', *ax)
    return b


def pad(v, n):
    q = np.zeros(v.shape[:-3]+(n-1,)*3); m = min(n-1, v.shape[-1]); q[..., :m, :m, :m] = v[..., :m, :m, :m]
    return q


def reldiff(lo, hi):
    q = pad(lo, hi.shape[-1]+1); t = hi.shape[0]
    return np.linalg.norm((q-hi).reshape(t, -1), axis=1)/np.linalg.norm(hi.reshape(t, -1), axis=1)


def synth(b, points):
    x = (jnp.arange(points)+.5)/points; k = jnp.arange(1, b.shape[-1]+1, dtype=jnp.float64)
    S = jnp.sin(jnp.pi*x[:, None]*k)
    return jnp.einsum('ia,jb,kc,abc->ijk', S, S, S, jnp.asarray(b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='0,1,2,3'); ap.add_argument('--nus', default='0.005,0.002,0.001')
    ap.add_argument('--levels', default='16,32,64,128'); ap.add_argument('--climb', default='256')
    ap.add_argument('--max-seconds', type=float, default=4500.); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); started = time.perf_counter(); elapsed = lambda: time.perf_counter()-started
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = [int(x) for x in a.cases.split(',')]; nus = [float(x) for x in a.nus.split(',')]
    base = [int(x) for x in a.levels.split(',')]; climb = [int(x) for x in a.climb.split(',') if x]
    result = dict(meta=meta() if a.smoke else preflight(), status='running', version=B.VERSION,
                  cases_sha256=digest(HERE/'bench_cases.py'), driver_sha256=digest(Path(__file__)),
                  equation='u_t + u*(u_x+u_y+u_z) = nu*Lap(u), unit cube, zero walls, T=0.25',
                  base_levels=base, climb_levels=climb, viscosities=nus, tolerances=TOLS,
                  normalization='current-time reference physical L2', rows=[])
    save(out/'result.json', result); last = {}
    for ci in cases:
        case = B.CASES3D[ci]; bmax = coefficients(case, max(base+climb)); bfine = coefficients(case, 16)
        check = float(np.linalg.norm(bmax[:15, :15, :15]-bfine)/np.linalg.norm(bfine)); assert check < 1e-12
        for nu in nus:
            label = f"{case['case']}_nu{nu:g}"; sol = {}; rec = {}; half = {}
            def solve(n, dt):
                b0 = jnp.asarray(bmax[:n-1, :n-1, :n-1])
                v, first = timer(lambda: trajectory(n, dt, nu)(b0)); warm = None
                if first < 15: _, warm = timer(lambda: trajectory(n, dt, nu)(b0))
                v = np.asarray(v); return v, first, warm, bool(np.isfinite(v).all())
            for n in base:
                v, first, warm, finite = solve(n, dt_for(n)); sol[n] = v; last[n] = first
                rec[n] = dict(N=n, dt=dt_for(n), unknowns=(n-1)**3, seconds_first=first, seconds_warm=warm, finite=finite)
                if n <= 64:
                    vh, _, _, fh = solve(n, dt_for(n)/2)
                    half[n] = float(np.max(reldiff(v, vh)[1:])) if finite and fh else None
                    rec[n]['temporal_change_half_dt'] = half[n]
                print('sweep3d', label, n, round(first, 2), finite, flush=True)
            top = base[-1]; log = []
            for n in climb:
                gap = float(np.max(reldiff(sol[top//2], sol[top])[1:])); need = gap > 2e-4
                est = last.get(n, last[top]*20.); room = elapsed()+1.2*est < a.max_seconds
                log.append(dict(candidate=n, previous_gap=gap, needed=need, estimated_seconds=est, time_available=room))
                if not (need and room and rec[top]['finite']): break
                v, first, warm, finite = solve(n, dt_for(n)); sol[n] = v; last[n] = first; top = n
                rec[n] = dict(N=n, dt=dt_for(n), unknowns=(n-1)**3, seconds_first=first, seconds_warm=warm, finite=finite)
                print('sweep3d climb', label, n, round(first, 2), finite, flush=True)
            levels = [n for n in sorted(sol) if rec[n]['finite']]; top = levels[-1]; ref = sol[top]
            gap = reldiff(sol[levels[-2]], ref); ref_gap = float(np.max(gap[1:]))
            temporal = max([x for x in half.values() if x is not None] or [0.]); allowance = ref_gap+(half.get(64) or 0.)
            errors = {}
            for n in levels[:-1]:
                e = reldiff(sol[n], ref); errors[n] = float(np.max(e[1:])); rec[n].update(error_by_time=e, worst_evolved_error=errors[n])
            need = {f'{t:g}': (min([n for n in errors if errors[n]+allowance <= t]) if any(errors[n]+allowance <= t for n in errors) else None) for t in TOLS}
            # where is a coarse (32-mode) solve wrong, on a 96-cube grid at its worst evolved time
            coarse = 32 if 32 in errors else levels[0]; tw = 1+int(np.argmax(reldiff(sol[coarse], ref)[1:]))
            e2 = np.asarray(synth(pad(sol[coarse][tw], top)-ref[tw], 96))**2; s = np.sort(e2.ravel())[::-1]; c = np.cumsum(s)
            local = float((np.searchsorted(c, .9*c[-1])+1)/s.size)
            keep = min(top//2, 128); kept = ref[:, :keep-1, :keep-1, :keep-1]
            tail = np.sqrt(np.maximum(0, (ref**2).sum((1, 2, 3))-(kept**2).sum((1, 2, 3)))/(ref**2).sum((1, 2, 3)))
            path = out/f'{label}.npz'
            np.savez_compressed(path, coefficients=kept, times=np.arange(BLOCKS+1)*.05, nu=nu, case=case['case'],
                                definition_json=json.dumps(case, sort_keys=True))
            mid = np.asarray(synth(ref[-1], 96))[:, :, 48].astype(np.float32)
            np.savez_compressed(out/f'{label}_slice.npz', final_midplane=mid, coarse_error_midplane=np.asarray(synth(pad(sol[coarse][tw], top)-ref[tw], 96))[:, :, 48].astype(np.float32), coarse_N=coarse)
            result['rows'].append(dict(label=label, case=case['case'], family=case['family'], nu=nu, definition=case,
                spectral=[rec[n] for n in levels], reference_N=top, reference_gap_to_half_resolution=ref_gap,
                temporal_change_max=temporal, allowance=allowance, reference_converged=bool(allowance <= 1e-3),
                climb=log, required_spectral_N=need, coarse_N=coarse, error_localization_volume_fraction=local,
                stored_modes=keep, truncation_tail=tail, file=path.name, sha256=digest(path), bytes=path.stat().st_size,
                norm=np.sqrt((kept**2).sum((1, 2, 3)))/np.sqrt(8.), elapsed_seconds=elapsed()))
            save(out/'result.json', result); print('sweep3d row', label, 'ref', top, 'gap', ref_gap, 'need', need, flush=True)
    result.update(status='complete', elapsed_seconds=elapsed()); save(out/'result.json', result)


if __name__ == '__main__':
    main()
