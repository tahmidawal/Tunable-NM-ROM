"""Cost against resolution for the adaptive tree with trained-decoder leaves and with polynomial leaves (2D Burgers, nu = 0.001).

  python nonlinear/scaling/sweep.py --out DIR [--cases devB,devC] [--parts a,b] [--repeats 3] [--grids 256,512,1024,2048,4096]

Part a: fixed tolerances, deepest allowed level lmax = 4..9 (decoder tree: decoder leaves may split down to min(lmax, 6); level 6 is
        the end of the decoder's trained leaf-size range at nu = 0.001, so levels 7-9 can only hold polynomial leaves).
Part b: fixed lmax, tighter tolerances.
Every row: fresh solver object, `repeats` solves (first = cold, includes compilation; warm = median of the others), then the six saved
states are rendered on uniform grids of every size in --grids (timed, warm) and scored there against the spectral reference
evaluated on the same grid. The reference enters scoring only. Writes DIR/scaling.json after every row.

Timers (seconds, warm):
  decoder tree : setup = initial tree + latent fits (Adaptive.run init_seconds) + evaluation of u0 on the 1024^2 pixels it fits to;
                 stepping = time loop incl. on-device sensing (loop_seconds); adapt = fits + sensing + regrid on the host.
  polynomial   : setup = initial tree + L2 projection of u0 (init_seconds); stepping = the jitted RK4 chunks, synchronised
                 (wrapper around Solver.advance); adapt = the rest of the loop (sensor, regrid, transfers).
  decode       : rendering the six saved states on an M^2 grid (decoder: network evaluation in double precision, as Adaptive.render).
"""
import sys, os, json, time, pickle, argparse
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); NL = os.path.dirname(HERE); sys.path.insert(0, f'{NL}/adaptive')
import atsolve as A                                                    # noqa: E402  (adds nonlinear/ and the released tree to sys.path)
C = A.C
from atree import dg, solver as PS                                    # noqa: E402
from bench import burgers_cases as B, score as SC, refs as R          # noqa: E402

NU = 1e-3
FAST = 'face_mode=interp,pad=fine,init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1'
DEC_BASE = dict(tol_up='3e-3', tol_split='0.05')
DEC_TOLS = [('1e-2', '0.1'), ('3e-3', '0.05'), ('1e-3', '0.02'), ('3e-4', '0.01')]
POLY_TOLS = [3e-2, 1e-2, 3e-3, 1e-3]


def dec_cfg(lmax, tol_up, tol_split):
    return f'tol_up={tol_up},tol_split={tol_split},tol_merge=3e-3,tol_fit=3e-3,{FAST},lmax={lmax},dsplit_max={min(lmax, 6)}'


def plan(parts):
    rows = []
    if 'a' in parts:
        for L in (4, 5, 6, 7, 8, 9):
            rows.append(dict(part='a', method='decoder', lmax=L, cfg=dec_cfg(L, **DEC_BASE), tol=DEC_BASE['tol_up']))
            rows.append(dict(part='a', method='poly3', lmax=L, tol=1e-2))
    if 'b' in parts:
        for tu, ts in DEC_TOLS:
            rows.append(dict(part='b', method='decoder', lmax=6, cfg=dec_cfg(6, tu, ts), tol=tu))
        for t in POLY_TOLS:
            rows.append(dict(part='b', method='poly3', lmax=8, tol=t))
    return rows


def render_dec(sv, st, M):
    out = np.zeros((M, M)); lev, idx = st['lev'], st['idx']
    for l in np.unique(lev):
        m = M >> int(l); sel = np.flatnonzero(lev == l); d = st['isd'][sel]; blocks = np.zeros((len(sel), m, m))
        if (~d).any(): blocks[~d] = sv.poly_pixels(st['Cp'][sel[~d]], m)
        if d.any(): blocks[d] = sv.dec_eval(st['th'][sel[d]], np.full(d.sum(), l), sv.grid(m)).reshape(-1, m, m)
        for b_, i in zip(blocks, sel): out[idx[i, 0]*m:(idx[i, 0]+1)*m, idx[i, 1]*m:(idx[i, 1]+1)*m] = b_
    return out


def render_poly(sv, st, M):
    lev, idx, Cc = st; return dg.to_grid(sv.ref, 2, lev, idx, Cc, M)


def solve_dec(row, params, u0fn, u0pix_fn, repeats):
    kw = A_parse(row['cfg']); runs = []; sv = A.Adaptive(params, nu=NU, **kw)
    for rep in range(repeats):
        t0 = time.perf_counter(); u0 = u0pix_fn(); t_in = time.perf_counter()-t0
        saved, info = sv.run(u0fn, u0, B.OUTPUTS)
        adapt = info['fit_seconds']+info['sense_seconds']+info['regrid_seconds']
        runs.append(dict(wall=info['wall']+t_in, setup=info['init_seconds']+t_in, setup_u0_pixels=t_in, stepping=info['loop_seconds'], adapt=adapt,
                         other=info['wall']-info['init_seconds']-info['loop_seconds']-adapt))
    lev_hist = info['mean_by_level']
    stats = dict(ok=info['ok'], steps=info['steps'], dt_min=info['dt_min'], dt_max=info['dt_max'], mean_unknowns=info['mean_unknowns'], max_unknowns=info['max_unknowns'],
                 mean_leaves=info['mean_leaves'], max_leaves=info['max_leaves'], mean_decoder_leaves=info['mean_decoder_leaves'], smallest_leaf=info['smallest_leaf'],
                 mean_by_level=lev_hist, weighting='per time step', fits=info['fits'], tree_changes=info['tree_changes'], settings=kw)
    return sv, saved, runs, stats


def A_parse(cfg):
    sys.path.insert(0, f'{NL}/adaptive'); import run_adaptive as RA
    return RA.parse(cfg)


def solve_poly(row, u0fn, repeats):
    sv = PS.burgers(2, 3, NU, lmax=row['lmax'], lmin=2, tol=row['tol'], buffer=1, regrid_every=16, cfl=.7)
    orig = sv.advance; acc = [0.]
    def adv(*a):
        t0 = time.perf_counter(); U = orig(*a); U.block_until_ready(); acc[0] += time.perf_counter()-t0; return U
    sv.advance = adv; mon = []
    sv.monitor = lambda t, lev, idx, Cc, mesh: mon.append((t, np.bincount(lev, minlength=12)))
    runs = []
    for rep in range(repeats):
        acc[0] = 0.; mon.clear(); saved, info = sv.run(u0fn, B.OUTPUTS)
        runs.append(dict(wall=info['wall_seconds'], setup=info['init_seconds'], stepping=acc[0], adapt=info['wall_seconds']-info['init_seconds']-acc[0], other=0.))
    ts = np.asarray([0.]+[m[0] for m in mon]); w = np.diff(ts); H = np.asarray([m[1] for m in mon]); avg = (H*w[:, None]).sum(0)/w.sum()
    lev_hist = {'poly': {str(l): float(avg[l]) for l in range(12) if avg[l] > 0}, 'dec': {}}
    stats = dict(ok=True, steps=info['steps'], dt_min=info['dt_min'], dt_max=info['dt_max'], mean_unknowns=float((H*w[:, None]).sum()/w.sum()*16), max_unknowns=info['max_unknowns'],
                 mean_leaves=float((H*w[:, None]).sum()/w.sum()), max_leaves=info['max_leaves'], mean_decoder_leaves=0., smallest_leaf=2.**-int(max(np.flatnonzero(H.sum(0))[-1], 0)),
                 mean_by_level=lev_hist, weighting='per unit simulated time', tree_changes=info['tree_changes'])
    states = [saved[t] for t in [0.]+B.OUTPUTS]
    return sv, states, runs, stats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='devB,devC'); ap.add_argument('--parts', default='a,b')
    ap.add_argument('--repeats', type=int, default=3); ap.add_argument('--grids', default='256,512,1024,2048,4096'); ap.add_argument('--only', default='', help='comma list of row indices (testing)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); grids = [int(g) for g in a.grids.split(',')]
    params = pickle.load(open(f'{C.HERE}/out/model_k8.pkl', 'rb')); p = f'{a.out}/scaling.json'
    res = dict(meta=dict(gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null').read().strip(), jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                         source_commit=os.environ.get('SOURCE_COMMIT', '')), rows=[])
    rows = plan(a.parts.split(','))
    if a.only: rows = [rows[int(i)] for i in a.only.split(',')]
    x1 = (np.arange(1024)+.5)/1024
    for case in a.cases.split(','):
        z, crow = R.load(C.DEV, case, NU); b = z['coefficients']; defn = crow['definition']; nrm = [SC.reference_norm(b[k]) for k in range(6)]
        u0fn = lambda pts: B.initial(pts, defn); u0pix_fn = lambda: B.initial2d(x1[:, None], x1[None, :], defn)
        refs = {}
        for M in grids:
            xm = (np.arange(M)+.5)/M; S = SC.sines(xm, b.shape[-1]); refs[M] = [S@b[k]@S.T for k in range(6)]
        for row in rows:
            rec = dict(case=crow['case'], **{k: v for k, v in row.items()}); t0 = time.perf_counter()
            try:
                if row['method'] == 'decoder':
                    sv, states, runs, stats = solve_dec(row, params, u0fn, u0pix_fn, a.repeats); rnd = render_dec
                else:
                    sv, states, runs, stats = solve_poly(row, u0fn, a.repeats); rnd = render_poly
            except Exception as e:
                rec.update(status='failed', error=repr(e)[:400]); res['rows'].append(rec); json.dump(res, open(p, 'w'), indent=1); print(case, row, 'FAILED', repr(e)[:300], flush=True); continue
            warm = {k: float(np.median([r[k] for r in runs[1:]])) for k in runs[0]}
            rec.update(status='ok' if stats['ok'] else 'blew up', cold=runs[0], warm=warm, runs=runs, **stats)
            dec = {}
            for M in grids:
                tc = time.perf_counter(); fields = [rnd(sv, s, M) for s in states]; cold_r = time.perf_counter()-tc
                tw = time.perf_counter(); fields = [rnd(sv, s, M) for s in states]; warm_r = time.perf_counter()-tw
                errs = [float(np.sqrt(((f-refs[M][k])**2).mean())/nrm[k]) for k, f in enumerate(fields)]
                dec[str(M)] = dict(decode_warm=warm_r, decode_first=cold_r, errors=errs, worst_evolved=max(errs[1:]))
                del fields
            rec['grids'] = dec; rec['worst_evolved'] = dec['1024']['worst_evolved'] if '1024' in dec else None; rec['row_seconds'] = time.perf_counter()-t0
            res['rows'].append(rec); json.dump(res, open(p, 'w'), indent=1)
            print(crow['case'], row['part'], row['method'], 'lmax', row['lmax'], 'tol', row['tol'], '| err %.3f%%' % (100*rec['worst_evolved']), 'unk', round(stats['mean_unknowns']), 'leaves', round(stats['mean_leaves'], 1),
                  'hmin 1/%d' % round(1/stats['smallest_leaf']), 'steps', stats['steps'], '| warm', {k: round(v, 3) for k, v in warm.items()}, 'cold', round(runs[0]['wall'], 2),
                  'decode1024', round(dec.get('1024', {}).get('decode_warm', -1), 3), 'levels', stats['mean_by_level'], flush=True)
    res['status'] = 'complete'; json.dump(res, open(p, 'w'), indent=1)


if __name__ == '__main__':
    main()
