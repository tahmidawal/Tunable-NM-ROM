"""B9 regime sweep: uniform resolution a classical Burgers solve needs, by viscosity.

Classical solvers only (no ROM, no training, no sealed cohort). For every named case and viscosity:
spectral sine/ETDRK4 ladders (the study's verified reference integrator) and the vendored central /
sign-upwind finite-difference Crank-Nicolson solver are run on uniform resolutions; errors are
measured against the finest admitted spectral level in the current-time physical L2 norm.
The answer sought: the smallest uniform resolution meeting 1% / 0.5% / 0.1%, and whether the
coarse-solve error is spatially localized. See configs/B9-REGIME-SWEEP.md.
"""
import argparse, time
from common import *
import data, fd_reference as F
from neural.named_references import initial, initial_coefficients, trajectory
from references import relative_difference

OUT_IDX = [2, 4, 6, 8, 10]            # t = .05 ... .25, the study's five evolved output times
TOLS = [.01, .005, .001]


def dt_for(n, factor):
    """Largest dt = .025/m with dt <= 1/(factor*n); m integer so saved times are exact."""
    return .025/int(np.ceil(.025*factor*n))


def pad(v, n):
    q = np.zeros(v.shape[:-2]+(n-1, n-1)); m = min(n-1, v.shape[-1]); q[..., :m, :m] = v[..., :m, :m]
    return q


def spectral(b512, n, dt, nu):
    b0 = jnp.asarray(pad(np.asarray(b512), n))
    v, first = timer(lambda: trajectory(n, dt, nu)(b0))
    warm = None
    if first < 20:
        _, warm = timer(lambda: trajectory(n, dt, nu)(b0))
    v = np.asarray(v)
    return v, first, warm, bool(np.isfinite(v).all())


def grid_error(lo, hi, points=4096):
    """Actual uniform-grid witness at every saved time (both spectrally evaluated on the grid)."""
    x = jnp.linspace(0., 1., points); out = []
    for t in range(hi.shape[0]):
        a = data.synth_grid(jnp.asarray(lo[t]), x); b = data.synth_grid(jnp.asarray(hi[t]), x)
        out.append(float(jnp.linalg.norm(a-b)/jnp.linalg.norm(b)))
    return out


def gradient_stats(b, points=2048):
    """max |grad u| and a front-thickness estimate (range of u)/max|grad u| at one saved time."""
    x = jnp.linspace(0., 1., points); k = jnp.arange(1, b.shape[-1]+1, dtype=jnp.float64)
    S = jnp.sin(jnp.pi*x[:, None]*k); C = jnp.cos(jnp.pi*x[:, None]*k)*(jnp.pi*k)
    bj = jnp.asarray(b); u = S@bj@S.T; ux = C@bj@S.T; uy = S@bj@C.T
    g = float(jnp.max(jnp.sqrt(ux*ux+uy*uy))); span = float(jnp.max(u)-jnp.min(u))
    return dict(max_gradient=g, value_range=span, thickness=span/g if g > 0 else None)


def localization(lo, hi, points=1024):
    """Area fraction holding 90% of the squared error of a coarse solve (1 = spread everywhere)."""
    x = jnp.linspace(0., 1., points)
    e = np.asarray(data.synth_grid(jnp.asarray(lo), x)-data.synth_grid(jnp.asarray(hi), x))**2
    s = np.sort(e.ravel())[::-1]; c = np.cumsum(s)
    return float((np.searchsorted(c, .9*c[-1])+1)/s.size)


def required(levels, errors, allowance):
    """Smallest resolution whose worst evolved error plus reference allowance meets each tolerance."""
    out = {}
    for tol in TOLS:
        ok = [n for n in levels if n in errors and errors[n] is not None and errors[n]+allowance <= tol]
        out[f'{tol:g}'] = min(ok) if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='0,1,2,3')
    ap.add_argument('--nus', default='0.005,0.002,0.001,0.0005,0.00025')
    ap.add_argument('--levels', default='32,64,128,256,512,1024')
    ap.add_argument('--climb', default='2048,4096')
    ap.add_argument('--fd-levels', default='64,128,256,512,1024,2048')
    ap.add_argument('--max-seconds', type=float, default=4200.)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    started = time.perf_counter(); elapsed = lambda: time.perf_counter()-started
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec_path = HERE/'neural/named_cases.json'
    definition = json.loads(spec_path.read_text())['burgers']
    cases = [int(x) for x in a.cases.split(',')]; nus = [float(x) for x in a.nus.split(',')]
    base = [int(x) for x in a.levels.split(',')]; climb = [int(x) for x in a.climb.split(',') if x]
    fd_levels = [int(x) for x in a.fd_levels.split(',') if x]
    result = dict(meta=preflight() if not a.smoke else meta(), status='running', spec_sha256=digest(spec_path),
                  driver_sha256=digest(Path(__file__)), cases=cases, viscosities=nus, base_levels=base,
                  climb_levels=climb, fd_levels=fd_levels, output_time_indices=OUT_IDX, tolerances=TOLS,
                  equation=definition['equation'], normalization='current-time reference physical L2',
                  role='classical-only regime diagnostic; no ROM, no training, no sealed cohort',
                  final_test_opened=False, rows=[])
    save(out/'result.json', result)
    fd_solvers = {}; last_seconds = {}
    for ci in cases:
        case = definition['cases'][ci]
        b512 = initial_coefficients(case, 512); fine = initial_coefficients(case, 512, 64)
        initial_change = float(jnp.linalg.norm(b512-fine)/jnp.linalg.norm(fine)); assert initial_change < 1e-10
        tail = float(jnp.linalg.norm(b512[384:, :])/jnp.linalg.norm(b512))   # zero-padding above 512 is exact
        for nu in nus:
            label = f'case{ci}_nu{nu:g}'; sol = {}; rec = {}; half = {}
            for n in base:
                dt = dt_for(n, 8); v, first, warm, finite = spectral(b512, n, dt, nu)
                sol[n] = v; rec[n] = dict(N=n, dt=dt, seconds_first=first, seconds_warm=warm, finite=finite)
                last_seconds[n] = first
                if n <= 512:   # temporal check at the same resolution
                    vh, _, _, fh = spectral(b512, n, dt/2, nu)
                    half[n] = float(np.max(relative_difference(v, vh)[1:])) if finite and fh else None
                    rec[n]['temporal_change_half_dt'] = half[n]
                print('sweep spectral', label, n, dt, round(first, 3), finite, flush=True)
            top = base[-1]; climb_log = []
            for n in climb:
                gap = float(np.max(relative_difference(sol[top//2], sol[top])[1:]))
                need = gap > (2e-4 if n == climb[0] else 1e-3)
                estimate = last_seconds.get(n, last_seconds.get(top, 1.)*9.)
                room = elapsed()+estimate*1.3 < a.max_seconds
                climb_log.append(dict(candidate=n, previous_gap=gap, needed=need, estimated_seconds=estimate, time_available=room))
                if not (need and room and rec[top]['finite']): break
                dt = dt_for(n, 8); v, first, warm, finite = spectral(b512, n, dt, nu)
                sol[n] = v; rec[n] = dict(N=n, dt=dt, seconds_first=first, seconds_warm=warm, finite=finite)
                last_seconds[n] = first; top = n
                print('sweep spectral climb', label, n, dt, round(first, 3), finite, flush=True)
            nonfinite = [rec[n] for n in sorted(sol) if not rec[n]['finite']]
            levels = [n for n in sorted(sol) if rec[n]['finite']]; assert len(levels) >= 2, label
            top = levels[-1]; ref = sol[top]
            gap = relative_difference(sol[levels[-2]], ref)
            temporal = max(x for x in half.values() if x is not None) if any(x is not None for x in half.values()) else None
            ref_gap = float(np.max(gap[1:])); allowance = ref_gap+(half.get(512) or 0.)
            errors = {}; errors_all = {}
            for n in levels[:-1]:
                e = relative_difference(sol[n], ref); errors_all[n] = e
                errors[n] = float(np.max(e[OUT_IDX]))
                rec[n].update(error_by_time=e, worst_evolved_error=errors[n], initial_error=float(e[0]))
            need = required(levels[:-1], errors, allowance)
            # Actual 4096-square witness for the coarsest passing level at 1% and for N=64.
            witness = {}
            for n in sorted({x for x in [need['0.01'], 64 if 64 in levels[:-1] else None] if x}):
                witness[str(n)] = grid_error(sol[n][OUT_IDX], ref[OUT_IDX], 512 if a.smoke else 4096)
            worst_t = OUT_IDX[int(np.argmax(errors_all[levels[0]][OUT_IDX]))] if len(levels) > 1 else OUT_IDX[-1]
            local = {str(n): localization(pad(sol[n][worst_t], top), ref[worst_t]) for n in (64, 128, 256) if n in levels and n != top}
            grads = {str(t): gradient_stats(ref[t]) for t in (0, 2, 4, 6, 8, 10)}
            # Finite differences: nodal error against the spectral reference at the same nodes.
            fd = []
            for adv in ('central', 'upwind'):
                for L in fd_levels:
                    key = (adv, L)
                    if elapsed()+last_seconds.get(key, last_seconds.get((adv, L//2), 1.)*10.)*1.3 > a.max_seconds:
                        fd.append(dict(scheme=adv, L=L, skipped='time budget')); continue
                    if key not in fd_solvers: fd_solvers[key] = F.make_solver(2, L, adv)
                    axis = np.arange(1, L)/L
                    xy = np.stack(np.meshgrid(axis, axis, indexing='ij'), -1).reshape(-1, 2)
                    dt = dt_for(L, 2)
                    r, seconds = timer(lambda: fd_solvers[key](initial(jnp.asarray(xy), case), nu, dt, 'cnr', 1e-10, 1e-10))
                    warm = None
                    if seconds < 20:
                        _, warm = timer(lambda: fd_solvers[key](initial(jnp.asarray(xy), case), nu, dt, 'cnr', 1e-10, 1e-10))
                    last_seconds[key] = warm if warm is not None else seconds
                    state = np.asarray(r['out']).reshape(11, L-1, L-1); finite = bool(np.isfinite(state).all())
                    truth = np.asarray(data.synth_grid(jnp.asarray(ref), jnp.asarray(axis)))
                    e = np.linalg.norm((state-truth).reshape(11, -1), axis=1)/np.linalg.norm(truth.reshape(11, -1), axis=1)
                    used = int(r['stages']); residual = float(np.nanmax(np.asarray(r['res'])[:used])) if finite else None
                    newton = int(np.max(np.asarray(r['nwt'])[:used]))
                    fd.append(dict(scheme=adv, L=L, dt=dt, seconds_first=seconds, seconds_warm=warm, finite=finite,
                                   worst_evolved_error=float(np.max(e[OUT_IDX])) if finite else None,
                                   error_by_time=e if finite else None, max_solver_residual=residual,
                                   max_newton_iterations=newton, converged=bool(finite and residual is not None and residual <= 1e-10)))
                    print('sweep fd', label, adv, L, dt, round(seconds, 3), fd[-1]['worst_evolved_error'], flush=True)
            fd_need = {}
            for adv in ('central', 'upwind'):
                e = {r['L']: r['worst_evolved_error'] for r in fd if r['scheme'] == adv and r.get('converged')}
                fd_need[adv] = required(sorted(e), e, allowance)
            # Small picture payload: reference fields and the N=64 error map at the worst time.
            x = jnp.linspace(0., 1., 384)
            fields = np.asarray(data.synth_grid(jnp.asarray(ref[[0, 5, 10]]), x), dtype=np.float32)
            coarse = 64 if 64 in levels and top != 64 else levels[0]
            emap = np.asarray(data.synth_grid(jnp.asarray(pad(sol[coarse][worst_t], top)-ref[worst_t]), x), dtype=np.float32)
            path = out/f'{label}_fields.npz'
            np.savez_compressed(path, reference=fields, times=data.TIMES[[0, 5, 10]], coarse_error=emap,
                                coarse_N=coarse, coarse_time=data.TIMES[worst_t], nu=nu, case=ci)
            result['rows'].append(dict(
                label=label, case=ci, name=case['name'], nu=nu, initial_quadrature_change=initial_change,
                initial_tail_above_384=tail, spectral=[rec[n] for n in levels], nonfinite_spectral=nonfinite, reference_N=top,
                reference_gap_to_half_resolution=ref_gap, reference_gap_by_time=gap,
                temporal_change_max=temporal, allowance=allowance,
                reference_converged=bool(allowance <= 1e-3 and rec[top]['finite']),
                climb=climb_log, required_spectral_N=need, required_fd_L=fd_need,
                actual4096_witness=witness, error_localization_area_fraction=local,
                localization_time=float(data.TIMES[worst_t]), gradients=grads, fd=fd,
                fields=dict(file=path.name, sha256=digest(path)), elapsed_seconds=elapsed()))
            save(out/'result.json', result)
            print('sweep row', label, 'ref', top, 'gap', ref_gap, 'need', need, fd_need, flush=True)
    result.update(status='complete', elapsed_seconds=elapsed()); save(out/'result.json', result)


if __name__ == '__main__':
    main()
