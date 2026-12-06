"""Wide-test control for the energy-rule span on the harder NS family (HARD-WIDE-PROTOCOL.md).

The benchmark's test enumeration stops at |k_i| <= ceil(n/3)-1 (21 at 64^3) while the per-mesh POD bank
holds Fourier content up to |k_i| < n/2 (31). This driver extends the same enumeration (same half-space,
polarisations, cos/sin rows, ordering by |k|^2) to |k_i| <= test_kmax and applies the unchanged 98% rule.

Arms on one cohort and mesh, same frozen bank:
  head_frozen, span_frozen       the paper's frozen arms for rank r (unchanged)
  old_s{steps}_i{iters}          control: the item-4 rule span (tests up to 21, registered fallback),
                                 through THIS file's operator builder and chunked compression; must
                                 reproduce runs/c4*-hard-dev-r{rank}
  wide_s{steps}_i{iters}         the rule span on the wide test space
Everything else (unweighted residual, importance-weighted truncation, fixed damped Gauss-Newton sweeps,
errors, timing) is that of hard_span.py.

The compression never forms the M x columns block matrix: three chunked passes (Gram + eigh, a second
Gram to re-orthonormalise, then the small projected matrix) followed by an exact SVD of the small matrix.
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, HEAD, F, log, jdump, stats
import rank as RK
import hard_span as HS


# ---------------------------------------------------------------- tests ------------
def wide_ids(n, kmax):
    """SR.test_mode_ids with the wavenumber cap as an argument; returns every test of the cube."""
    assert kmax < n / 2
    cand = [(a * a + b * b + c * c, a, b, c)
            for a in range(-kmax, kmax + 1) for b in range(-kmax, kmax + 1) for c in range(-kmax, kmax + 1)
            if (a > 0 or (a == 0 and b > 0) or (a == 0 and b == 0 and c > 0))]
    cand.sort()
    ids, lams = [], []
    for square, a, b, c in cand:
        wave = np.asarray([a, b, c], dtype=float)
        axis = np.eye(3)[np.argmin(np.abs(wave))]
        first = np.cross(wave, axis); first /= np.linalg.norm(first)
        second = np.cross(wave / np.sqrt(square), first)
        for pol in (first, second):
            for label in ("cos", "sin"):
                ids.append(dict(wave=[a, b, c], polarization=pol.tolist(), kind=label))
                lams.append((2 * np.pi) ** 2 * square)
    return ids, np.asarray(lams)


def tested_bank(G, n, ids, chunk=8):
    arrays = SR.ids_to_arrays(ids, n)
    r = G.shape[1]
    A = np.empty((len(ids), r)); Dd = np.empty((3, len(ids), r))
    for s in range(0, r, chunk):
        block = jnp.asarray(G[:, s:s + chunk].T.reshape(-1, 3, n, n, n))
        base, der = SR.extract_tests(block, arrays, n)
        A[:, s:s + chunk] = np.asarray(base).T
        Dd[:, :, s:s + chunk] = np.asarray(der).transpose(0, 2, 1)
    return A, Dd


def rule_count(cap, rule):
    """Smallest multiple of 4 at which every column is seen to `rule`; registered fallback otherwise."""
    ok = np.nonzero(np.all(cap >= rule, axis=1))[0]
    if ok.size:
        return int(4 * np.ceil((ok[0] + 1) / 4)), 'absolute'
    ok = np.nonzero(np.all(cap / cap[-1][None] >= rule, axis=1))[0]
    return int(4 * np.ceil((ok[0] + 1) / 4)), 'relative to complete test space (registered fallback)'


# ---------------------------------------------------------------- operators --------
def build_ops_ids(G, n, ids, lam, A, Dd, check_modes=8, seed=11):
    """pipeline.build_ops for an explicit id list (alias-free tensor on a zero-padded mesh), validated
    against densely built tests on the padded mesh."""
    import ns3d_rom as R
    r = G.shape[1]
    kmax = max(max(abs(w) for w in row["wave"]) for row in ids)
    N = n + 2 * (kmax + 2); N += N % 2
    Gp = np.empty((3 * N ** 3, r))
    for s in range(0, r, 8):
        block = jnp.asarray(G[:, s:s + 8].T.reshape(-1, 3, n, n, n))
        Gp[:, s:s + 8] = np.asarray(P.pad_or_truncate(block, N)).reshape(block.shape[0], -1).T
    scale = (n / N) ** 1.5
    T = P.build_tensor_chunked(Gp, N, ids, chunk=16)
    T *= scale
    rng = np.random.default_rng(seed)
    subset = np.sort(rng.choice(len(ids), size=min(check_modes, len(ids)), replace=False))
    subset[-1] = len(ids) - 1                       # always include the highest test
    subset = np.unique(subset)
    c = rng.normal(size=r)
    Phi = SR.dense_test_modes(n, [ids[i] for i in subset])
    rep = dict(modes=len(ids), rank=int(r), pad_mesh=int(N), kmax=int(kmax))
    rep["test_orthonormality"] = float(np.max(np.abs(Phi.T @ Phi - np.eye(len(subset)))))
    rep["A_relative"] = float(np.linalg.norm(Phi.T @ (G @ c) - A[subset] @ c) / np.linalg.norm(A[subset] @ c))
    geom = F.geometry(n); field = jnp.asarray(G @ c).reshape(1, 3, n, n, n)
    direct = np.asarray(SR.spectral_derivative(field, n, geom).reshape(3, -1)) @ Phi
    rep["derivative_relative"] = float(np.max(np.linalg.norm(direct - Dd[:, subset] @ c, axis=1)
                                              / np.maximum(np.linalg.norm(direct, axis=1), 1e-300)))
    del Phi
    PhiN = SR.dense_test_modes(N, [ids[i] for i in subset])
    gN = F.geometry(N); uh = F.fft(jnp.asarray(Gp @ c).reshape(3, N, N, N))
    adv = np.asarray(F.cross(F.ifft(uh), F.ifft(1j * F.cross(gN[0], uh)))).ravel()
    want = scale * (PhiN.T @ adv)
    got = np.asarray(R.contract(jnp.asarray(T[subset]), jnp.asarray(c)))
    rep["tensor_relative"] = float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-300))
    if max(rep["A_relative"], rep["derivative_relative"], rep["tensor_relative"], rep["test_orthonormality"]) > 1e-9:
        raise RuntimeError(f"reduced operators failed validation: {rep}")
    return T, rep


# ---------------------------------------------------------------- compression ------
def chunked_compress(A, T, lam, Dd, sv, tol, chunk=8192):
    """compress.truncated_basis without the M x columns matrix. Returns (ops dict, rows, diagnostics)."""
    M, r = A.shape
    iu = np.triu_indices(r)
    w = jnp.asarray(np.concatenate((sv, sv, (sv[:, None] * sv[None, :])[iu], np.tile(sv, 3))))
    i0, i1 = jnp.asarray(iu[0]), jnp.asarray(iu[1])

    @jax.jit
    def block(a, t, l, d):                           # unweighted rows of [A | lam A | sym(T) | Dd]
        sym = t + jnp.swapaxes(t, 1, 2)
        return jnp.concatenate((a, l[:, None] * a, sym[:, i0, i1], jnp.transpose(d, (1, 0, 2)).reshape(a.shape[0], -1)), axis=1)

    def chunks():
        for s in range(0, M, chunk):
            e = min(s + chunk, M)
            yield block(jnp.asarray(A[s:e]), jnp.asarray(T[s:e]), jnp.asarray(lam[s:e]), jnp.asarray(Dd[:, s:e]))

    cols = int(w.shape[0])
    g1 = jnp.zeros((cols, cols))
    for B in chunks():
        Bw = B * w
        g1 = g1 + Bw.T @ Bw
    ev, V = jnp.linalg.eigh(g1)
    k1 = np.asarray(ev) > 1e-15 * float(ev[-1])
    X1 = V[:, k1] / jnp.sqrt(ev[k1])
    g2 = jnp.zeros((X1.shape[1], X1.shape[1]))
    for B in chunks():
        Q1 = (B * w) @ X1
        g2 = g2 + Q1.T @ Q1
    ev2, V2 = jnp.linalg.eigh(g2)
    k2 = np.asarray(ev2) > 1e-8 * float(ev2[-1])
    X2 = X1 @ (V2[:, k2] / jnp.sqrt(ev2[k2]))
    S = jnp.zeros((X2.shape[1], cols)); g3 = jnp.zeros((X2.shape[1], X2.shape[1]))
    for B in chunks():
        Q2 = (B * w) @ X2
        S = S + Q2.T @ B
        g3 = g3 + Q2.T @ Q2
    orth = float(jnp.max(jnp.abs(g3 - jnp.eye(g3.shape[0]))))
    U, s, _ = jnp.linalg.svd(S * w, full_matrices=False)
    def cut(t):
        keep = int(jnp.sum(s > t * s[0]))
        C = U[:, :keep].T @ S
        sym = jnp.zeros((keep, r, r)).at[:, i0, i1].set(C[:, 2 * r:2 * r + len(iu[0])])
        sym = sym.at[:, i1, i0].set(C[:, 2 * r:2 * r + len(iu[0])])
        Dc = jnp.transpose(C[:, 2 * r + len(iu[0]):].reshape(keep, 3, r), (1, 0, 2))
        return dict(A=C[:, :r], sym=sym, lamA=C[:, r:2 * r], Dd=Dc), keep
    tols = [tol] if np.isscalar(tol) else list(tol)
    res = {t: cut(t) for t in tols}
    diag = dict(columns=cols, stage1_kept=int(k1.sum()), stage2_kept=int(k2.sum()), basis_orthonormality=orth,
                singular_values=np.asarray(s / s[0]).tolist(), rows={f'{t:g}': v[1] for t, v in res.items()})
    if np.isscalar(tol):
        return res[tol][0], res[tol][1], diag
    return res, None, diag


def prepare_rule(G, n, ids, lam, A, Dd, m, sv, tol):
    tb = time.perf_counter()
    T, checks = build_ops_ids(G, n, ids[:m], lam[:m], A[:m], Dd[:, :m])
    tt = time.perf_counter() - tb
    off, rows, diag = chunked_compress(A[:m], T, lam[:m], Dd[:, :m], sv, tol)
    del T
    return off, rows, dict(tensor_seconds=tt, seconds=time.perf_counter() - tb, compressed_rows=rows if rows is not None else diag['rows'],
                           operator_checks=checks, compression=diag)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); cfg = json.loads(a.config.read_text())
    assert jax.default_backend() == 'gpu' and os.environ['JAX_DEFAULT_MATMUL_PRECISION'] == 'highest'
    assert '2026111113' not in json.dumps(cfg['cohort']) and 'genB_test' not in json.dumps(cfg['cohort']), 'sealed test cohort'
    a.out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    rep = dict(schema='hard-span-wide-v1', config=cfg, source_commit=os.environ.get('SOURCE_COMMIT'), job_id=os.environ.get('SLURM_JOB_ID'),
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip(), arms={})
    save = lambda: (rep.__setitem__('elapsed', time.perf_counter() - t0), jdump(a.out / 'summary.json', rep))
    n, r, T = cfg['mesh'], cfg['rank'], cfg['horizon']
    Gfull, ops = P.load_rom(cfg['bank'], n)
    rep['input_sha256'] = {x: HS_sha(Path(cfg['bank']) / 'output' / x) for x in (f'G_{n}.npy', f'ops_{n}.npz', 'bank.json')}
    G = np.ascontiguousarray(Gfull[:, :r])
    orth = float(np.max(np.abs(G.T @ G - np.eye(r))))
    if orth > 1e-10:
        Q, Rq = np.linalg.qr(G); G = np.ascontiguousarray(Q * np.sign(np.diag(Rq))[None, :])
    rep['bank_orthonormality_before'] = orth
    bank = json.loads((Path(cfg['bank']) / 'output/bank.json').read_text())
    ev = np.asarray(bank['meshes'][str(n)]['pod_eigenvalues'], dtype=np.float64)[:r]
    sv = np.sqrt(np.maximum(ev, 0)); sv = sv / sv[0]
    rule = cfg['energy_rule']
    # ---- step 1: where the bank lives, and the two test spaces
    kold = int(np.ceil(n / 3)) - 1
    full_old = ((2 * kold + 1) ** 3 - 1) // 2 * 4
    ids_old, lam_old = SR.test_mode_ids(n, full_old)
    chk, _ = wide_ids(n, kold)
    assert chk == ids_old, 'wide enumeration differs from the benchmark enumeration at the benchmark cap'
    del chk
    ids_w, lam_w = wide_ids(n, cfg['test_kmax'])
    A_w, Dd_w = tested_bank(G, n, ids_w)
    cap_w = np.cumsum(A_w ** 2, axis=0)
    kinf = np.asarray([max(abs(x) for x in row['wave']) for row in ids_w])
    band = np.stack([np.sum(A_w[kinf == q] ** 2, axis=0) for q in range(1, cfg['test_kmax'] + 1)])   # (kmax, r)
    inside_old = np.sum(A_w[kinf <= kold] ** 2, axis=0)
    m_w, basis_w = rule_count(cap_w, rule)
    worst = int(np.argmin(inside_old))
    rep['energy'] = dict(
        old=dict(kmax=kold, complete_tests=full_old, min_capture=float(inside_old.min()), median_capture=float(np.median(inside_old))),
        wide=dict(kmax=cfg['test_kmax'], complete_tests=len(ids_w), min_capture=float(cap_w[-1].min()),
                  median_capture=float(np.median(cap_w[-1])), M_rule=m_w, rule_basis=basis_w,
                  min_capture_M_rule=float(cap_w[m_w - 1].min()), kmax_at_M_rule=int(kinf[:m_w].max())),
        least_seen_column=worst, band_energy_least_seen=band[:, worst].tolist(),
        band_energy_median=np.median(band, axis=1).tolist(), capture_per_column_old=inside_old.tolist(),
        capture_per_column_wide=cap_w[-1].tolist())
    log(f"energy: old {rep['energy']['old']} wide {rep['energy']['wide']}"); save()
    del cap_w
    if cfg.get('diagnose_only'):
        rep['complete'] = True; save(); log('done (diagnosis only)'); return
    # ---- offline: control (old tests, registered fallback) and wide
    prepared = {}
    if cfg.get('control', True):
        A_o, Dd_o = tested_bank(G, n, ids_old)
        m_o, basis_o = rule_count(np.cumsum(A_o ** 2, axis=0), rule)
        off, rows, info = prepare_rule(G, n, ids_old, lam_old, A_o, Dd_o, m_o, sv, cfg['trunc_tol'])
        info.update(M=m_o, rule_basis=basis_o); prepared['old'] = (off, rows, m_o); rep.setdefault('offline', {})['old'] = info
        log(f"offline old: M={m_o} rows={rows} {info['seconds']:.0f}s"); save(); del A_o, Dd_o
    wtols = cfg.get('wide_trunc_tols')
    off, rows, info = prepare_rule(G, n, ids_w, lam_w, A_w, Dd_w, m_w, sv, wtols if wtols else cfg['trunc_tol'])
    info.update(M=m_w, rule_basis=basis_w); rep.setdefault('offline', {})['wide'] = info
    if wtols:
        for t, (o_, k_) in off.items():
            prepared[f'wide{t:g}'] = (o_, k_, m_w)
    else:
        prepared['wide'] = (off, rows, m_w)
    log(f"offline wide: M={m_w} rows={info['compression']['rows']} {info['seconds']:.0f}s"); save(); del A_w, Dd_w
    # ---- cohort
    arrs, pars = P.load_truth(cfg['cohort'])
    truth = [P.to_mesh(f, n) for f in P.iter_cases(arrs)]
    if cfg.get('cases'):
        truth = truth[:cfg['cases']]; pars = pars[:cfg['cases']]
    nus = pars[:, -1]
    rep['cases'] = len(truth)
    # ---- arms
    fz = json.loads((Path(cfg['frozen']) / f'frozen_{n}.json').read_text())['arms']
    arms = RK.RankArms(n, T, Gfull, ops); del ops
    calls = {}
    for name, c in fz.items():
        if c['rank'] != r or name.endswith('_fast'):
            continue
        if c['kind'] == 'head':
            tag = (r, c['k'], c['width'])
            arms.add_head(tag, r, RK.load_head(Path(cfg['heads']) / 'output' / RK.head_file(*tag)))
            calls['head_frozen'] = (arms.head(tag, c['M'], c['steps'], c['iters']), c)
        else:
            calls['span_frozen'] = (arms.span(r, c['M'], c['steps'], c['iters']), c)
    Gj = jnp.asarray(G)
    for label, (off, rows, m) in prepared.items():
        oargs = (off['A'], off['sym'], off['lamA'], off['Dd'])
        grid = [(s, i) for s in cfg['rule_steps'] for i in cfg['rule_iters']] if label.startswith('wide') else [tuple(x) for x in cfg['control_settings']]
        for steps, iters in grid:
            run = HS.make_rule_run(T / steps, steps, steps // 5, n, r, iters, HEAD['damping'])
            calls[f'{label}_s{steps}_i{iters}'] = ((lambda run, oargs: lambda u0, nu: run(u0, nu, Gj, *oargs))(run, oargs),
                                                   dict(kind=f'span_rule_{label}', rank=r, M=m, rows=rows, steps=steps, iters=iters))
    if cfg.get('diagnostics'):
        cen = jax.jit(lambda f: SR.grid_centroid(f))
        fl = np.empty((len(truth), 6))
        for c in range(len(truth)):
            tr = jnp.asarray(truth[c]); best = []
            for f in tr:
                ce = cen(f); a_ = Gj.T @ SR.shift_field(f, -ce * n).ravel()
                best.append(SR.shift_field((Gj @ a_).reshape(3, n, n, n), ce * n))
            fl[c] = np.asarray(P.rel_err(jnp.stack(best), tr))
        rep['projection_floor'] = dict(stats=stats(fl), errors=fl.tolist()); save()
        log(f"projection floor: {rep['projection_floor']['stats'].get('evolved_worst'):.4e} / {rep['projection_floor']['stats'].get('evolved_median'):.4e}")
        dtv = T / 20
        _, _, resjac = SR.make_frozen_step(dtv, n, r, 1, HEAD['damping'])
        vis = {}
        for label, (off, rows, m) in prepared.items():
            rows_v = []
            for c in cfg['timing_cases']:
                if c >= len(truth):
                    continue
                u0 = jnp.asarray(truth[c][0]); nu = float(nus[c])
                a0 = Gj.T @ SR.shift_field(u0, -cen(u0) * n).ravel()
                lamApre = nu * off['lamA']
                opsv = (off['A'], off['sym'], off['A'] + 0.5 * dtv * lamApre, lamApre, off['Dd'])
                _, jj = resjac(jnp.concatenate((a0, jnp.zeros(3))), a0, opsv)
                sg = np.linalg.svd(np.asarray(jj[:, :r]), compute_uv=False)
                rows_v.append([float(sg[0]), float(sg[-1])])
            vis[label] = dict(sigma_max_min=rows_v, median_ratio=float(np.median([b / a_ for a_, b in rows_v])))
        rep['visibility'] = vis; save(); log(f"visibility (sigma_min/sigma_max): { {k: v['median_ratio'] for k, v in vis.items()} }")
    outs = {}
    for name, (call, c) in calls.items():
        keep = set(range(len(truth))) if name.startswith('wide') else None
        errs, kept = P.run_cohort(call, truth, nus, keep=keep)
        rep['arms'][name] = dict(cfg=c, stats=stats(errs), errors=errs.tolist())
        if keep:
            outs[name] = kept
        log(f"{name}: {rep['arms'][name]['stats'].get('evolved_worst'):.4e} / {rep['arms'][name]['stats'].get('evolved_median'):.4e}")
        save()
    for wl, steps in [(w_, s_) for w_ in prepared if w_.startswith('wide') for s_ in cfg['rule_steps']]:
        names = [f'{wl}_s{steps}_i{i}' for i in cfg['rule_iters']]
        lo, hi = names[0], names[-1]
        gaps = [float(np.max(np.linalg.norm((outs[lo][c] - outs[hi][c]).reshape(6, -1), axis=1)) / np.linalg.norm(np.asarray(truth[c][0])))
                for c in range(len(truth))]
        rep['arms'][lo]['gap_to_more_iterations'] = dict(compare=hi, max=float(max(gaps)), median=float(np.median(gaps)))
    del outs
    # ---- timing (warm full calls, interleaved); every repetition kept
    tcases = [c for c in cfg['timing_cases'] if c < len(truth)]
    timing = {}
    for c in tcases:
        u0, nu = jnp.asarray(truth[c][0]), float(nus[c])
        samples, _ = P.time_block2({k: (lambda f: (lambda: f(u0, nu)))(v[0]) for k, v in calls.items()},
                                   cfg['reps'], 2, 20261204 + c)
        for k, v in samples.items():
            timing.setdefault(k, []).append([float(x) for x in v])
    rep['timing_ms'] = {k: dict(samples=v, per_case_median=[float(np.median(x)) for x in v],
                                median=float(np.median([np.median(x) for x in v]))) for k, v in timing.items()}
    rep['complete'] = True; save(); log('done')


def HS_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1 << 22), b''):
            h.update(piece)
    return h.hexdigest()


if __name__ == '__main__':
    main()
