"""Option-2 exploration on NS DEVELOPMENT cases only (after the round-2 freeze): compiled runs of
  head_584           the comparator,
  span               the frozen round-2 span (offline weighted compression, tol 1e-6),
  span_noframe       the same with the three frame unknowns pinned to zero (stiff penalty rows),
  span_dt005         the frozen span at half the time step (errors over its own steps, truth at 0.005).
Errors are max over evolved steps; times are compiled medians of 5."""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import unified_ns as U
import compress as CP
import fast_lm as FL
from span_r2c import truncated_basis
S, P, A, F, SR, H = U.S, U.P, U.A, U.F, U.SR, U.H
np, jax, jnp = U.np, U.jax, U.jnp
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest' and jax.config.jax_enable_x64
    for s, _ in cfg['cohorts']:
        assert s in (202609202, 2026111901), 'development cohorts only'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='opt2-diag-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip(), cases=[])
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), S.dump(a.out / 'summary.json', rep))
    n, k, r = 64, 8, 64; T_end = cfg['horizon']
    G, _ = S.learned_basis(n); basis = jnp.asarray(G)
    sv = np.load(HERE / 'assets/bank_selected.npz')['singular_values']; sv = sv / sv[0]
    hp, codes = S.load_head(HERE / 'assets/head_k8_n64.npz'); cands = np.asarray(H.head_apply(hp, jnp.asarray(codes)))
    opsall, _ = SR.build_operators_fast(G, n, 40000, check_modes=8)
    cap = np.cumsum(opsall['A'] ** 2, axis=0); ok = np.nonzero(np.all(cap >= .98, axis=1))[0]; m = int(4 * np.ceil((ok[0] + 1) / 4))
    raw = (jnp.asarray(opsall['A'])[:m], jnp.asarray(opsall['T'])[:m], jnp.asarray(opsall['lam'])[:m], jnp.asarray(opsall['Dd'])[:, :m])
    off, rows = truncated_basis(*raw, sv, 1e-6)
    rep.update(M_rule=m, rows=rows); save()
    geom = F.geometry(n); oa = tuple(jnp.asarray(opsall[x]) for x in ('A', 'T', 'lam', 'Dd'))
    tdt = 0.000125
    truths = {dt: F.make_solver(tdt, round(T_end / tdt), round(dt / tdt), scheme='cnab2') for dt in (0.01, 0.005)}
    runs = {}
    for seed, ci in [(s, i) for s, c in cfg['cohorts'] for i in range(c)]:
        par = F.parameters(seed, 16)[ci]; init = F.initial(n, par); norm = float(np.linalg.norm(init)); nu = float(par[-1])
        _, fit = A.fit_initial_field(init, basis, hp, codes, cands, 1e-9, normalization=norm)
        z0, center, atarget = (np.asarray(fit[x]) for x in ('code', 'center', 'target'))
        truth = {dt: np.asarray(f(jnp.asarray(init), nu, geom)) for dt, f in truths.items()}
        case = dict(seed=seed, index=ci, runs={})
        for tag, kind, dt, frame in (('head_584', 'head', .01, True), ('span', 'span', .01, True),
                                     ('span_noframe', 'span', .01, False), ('span_dt005', 'span', .005, True)):
            steps = round(T_end / dt)
            if kind == 'head':
                _, prep, _ = SR.make_frozen_step(dt, n, 64, 1, 1e-6)
                ops = prep(nu, oa[0][:584], oa[1][:584], oa[2][:584], oa[3][:, :584])
            else:
                ops = CP.prepare_unweighted(off, nu, dt, r)
            use_head = kind == 'head'; p = 0 if use_head else r
            key = (tag,)
            if key not in runs:
                ev, _, _ = U.make_eval(dt, n, r, k, p, use_head)
                if not frame:
                    base = ev
                    @jax.jit
                    def ev(w, prev, ops_, hp_, E, pen, base=base):
                        rr, jj = base(w, prev, ops_, hp_, E, pen)
                        pin = jnp.zeros((3, w.shape[0])).at[:, -3:].set(jnp.eye(3) * 1e8)
                        return jnp.concatenate((rr, 1e8 * w[-3:])), jnp.concatenate((jj, pin), axis=0)
                runs[key] = FL.make_rollout(ev, k, p, use_head, H.head_apply, steps, 250)
            E = np.zeros((r, 0)) if use_head else np.eye(r)
            w0 = np.r_[z0, np.zeros(3)] if use_head else np.r_[atarget, np.zeros(3)]
            argv = (jnp.asarray(w0), ops, hp, jnp.asarray(E), jnp.zeros((0, p)), jnp.float64(1e-9))
            jax.block_until_ready(runs[key](*argv)); times = []
            for _ in range(5):
                U.burn(.2); tt = time.perf_counter(); res = jax.block_until_ready(runs[key](*argv)); times.append(time.perf_counter() - tt)
            ws, cs, st = (np.asarray(x) for x in res)
            cen = (center + np.cumsum(np.r_[np.zeros((1, 3)), ws[1:, -3:]], axis=0)) % 1.
            bas = basis
            met, _ = U.evaluate_fields(cs, cen, bas, truth[dt], geom, norm)
            err = [x['relative_error'] for x in met]
            case['runs'][tag] = dict(evolved_max_error=float(max(err[1:])), seconds=float(np.median(times)),
                                     stationary=bool(np.all(st[:, 1] == 1)), iterations=int(st[:, 0].sum()))
            print(f"case {seed}/{ci} {tag} err={max(err[1:]):.4e} t={np.median(times)*1e3:.1f}ms stat={case['runs'][tag]['stationary']}", flush=True)
        rep['cases'].append(case); save()
    rep['complete'] = True; save(); print('done', flush=True)


if __name__ == '__main__':
    main()
