"""Stage A (cluster driver): solve the training cases and cut training leaves.

  python gen_data.py --out DIR [--count 192] [--n 128] [--nval 12]

Solver: the benchmark's own sine pseudo-spectral ETDRK4 solver (bench/spectral.py), the solver of the development references.
Its accuracy on the training family is MEASURED first: `nval` cases (the sharpest sheets, the sharpest pulses, and cases spread over
the cohort) are solved with every candidate mode count in --n and with --ref = 256 modes at half the step; the relative L2 difference
at the ten evolved times is recorded. The smallest candidate whose worst difference is below --accept (0.1%) is used for all cases.
Leaves: every case at t = 0, .025, ..., .25 (11 fields); per field and level a fixed number of leaves is drawn without replacement
with probability proportional to clip(10 s/s_max, .02, 1) among leaves with s > 1e-3 s_max (s = standard deviation of the leaf,
s_max the largest at that level in that field); `rel` = s/s_max is stored as a loss weight, `src` = case index, `tix` = time index.
Level 2 leaves are sampled on the 128^3 cell-centre grid (32 voxels across), levels 3/4/5 on the 256^3 grid (32/16/8 across).
Data go to $D3_DATA (cluster scratch, not git); the JSON summary goes to DIR.
"""
import argparse, json, os, time
import numpy as np, jax, jax.numpy as jnp
import common3 as C, cases3 as K3

PER_FIELD = {2: 16, 3: 28, 4: 72, 5: 144}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--count', type=int, default=K3.COUNT); ap.add_argument('--n', type=lambda x: [int(v) for v in x.split(',')], default=[128, 192]); ap.add_argument('--ref', type=int, default=256); ap.add_argument('--accept', type=float, default=1e-3); ap.add_argument('--gridscale', type=float, default=1.)
    ap.add_argument('--nval', type=int, default=16); ap.add_argument('--data', default=C.DATA); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.data, exist_ok=True)
    cases = K3.cohort(a.count); rng = np.random.default_rng(K3.SEED+1); t0 = time.time()
    keep = {l: [] for l in C.LEVELS}; rel = {l: [] for l in C.LEVELS}; src = {l: [] for l in C.LEVELS}; tix = {l: [] for l in C.LEVELS}; secs = []; umax = []
    # ---- accuracy of the training solver, measured first: candidates n against a.ref modes with half the step
    sharp = lambda c: min(min(g['sigma'])/g['amplitude'] for g in c['gaussians'])
    sheets = sorted([c for c in cases if c['family'] == 'sheet'], key=sharp)[:a.nval*3//8]; pulses = sorted([c for c in cases if c['family'] != 'sheet'], key=sharp)[:a.nval//4]
    val = sorted(set([c['index'] for c in sheets+pulses]+[int(i) for i in np.linspace(0, a.count-1, a.nval-len(sheets)-len(pulses)).round()])); acc = []
    for ci in val:
        t1 = time.time(); hi = np.asarray(C.solve_case(cases[ci], a.ref)); row = dict(case=cases[ci]['case'], family=cases[ci]['family'], sigma_min=min(min(g['sigma']) for g in cases[ci]['gaussians']))
        for n in a.n:
            lo = np.asarray(C.solve_case(cases[ci], n)); K = lo.shape[-1]; pad = np.zeros_like(hi); pad[:, :K, :K, :K] = lo
            d = np.linalg.norm((pad-hi).reshape(len(hi), -1), axis=1)/np.linalg.norm(hi.reshape(len(hi), -1), axis=1); row[f'rel_diff_{n}'] = d.tolist(); row[f'worst_{n}'] = float(d[1:].max())
        acc.append(row); print('accuracy', row['case'], row['family'], {n: f"{row[f'worst_{n}']:.2e}" for n in a.n}, f'{time.time()-t1:.0f}s', flush=True)
    worst = {n: max(r[f'worst_{n}'] for r in acc) for n in a.n}; ok = [n for n in a.n if worst[n] <= a.accept]; N = min(ok) if ok else max(a.n)
    accuracy = dict(reference_modes=a.ref, reference_dt=C.dt_for(a.ref), accept=a.accept, cases=acc, worst={str(n): worst[n] for n in a.n}, median={str(n): float(np.median([r[f'worst_{n}'] for r in acc])) for n in a.n}, chosen=N)
    json.dump(dict(accuracy=accuracy), open(f'{a.out}/accuracy.json', 'w'), indent=1); print('chosen modes', N, worst, flush=True); sc = a.gridscale
    for ci, case in enumerate(cases):
        t1 = time.time(); v = C.solve_case(case, N); v.block_until_ready(); secs.append(time.time()-t1); v = np.asarray(v); assert np.isfinite(v).all(), case['case']
        for k in range(v.shape[0]):
            fields = {g: np.asarray(C.synth(v[k], int(g*sc)), np.float32) for g in sorted(set(C.GRID.values()))}
            if k == 0: umax.append(float(np.abs(fields[256]).max()))
            for l in C.LEVELS:
                Pq = C.patches(fields[C.GRID[l]], l); s = Pq.std((1, 2, 3)); r = s/s.max(); w = np.where(r > 1e-3, np.clip(10*r, .02, 1), 0.); n = min(PER_FIELD[l], int((w > 0).sum()))
                sel = np.sort(rng.choice(len(r), n, replace=False, p=w/w.sum()))
                keep[l].append(Pq[sel]); rel[l].append(r[sel].astype(np.float32)); src[l].append(np.full(n, ci, np.int32)); tix[l].append(np.full(n, k, np.int8))
        if ci % 10 == 0: print(ci, len(cases), case['family'], f'solve {secs[-1]:.1f}s total {time.time()-t0:.0f}s', {l: sum(map(len, keep[l])) for l in C.LEVELS}, flush=True)
    meta = dict(seed=K3.SEED, count=a.count, modes=N, dt=C.dt_for(N), accuracy=accuracy, nu=C.NU, times=np.linspace(0, .25, 11).tolist(), per_field=PER_FIELD, grid=C.GRID, kept={}, bytes={},
                solve_seconds_median=float(np.median(secs[1:] or secs)), families={f: sum(c['family'] == f for c in cases) for f in set(K3.FAMILIES)}, cases=cases, data_dir=a.data)
    for l in C.LEVELS:
        Pq = np.concatenate(keep[l]); keep[l] = None; np.save(f'{a.data}/train_L{l}.npy', Pq); np.save(f'{a.data}/rel_L{l}.npy', np.concatenate(rel[l]))
        np.save(f'{a.data}/src_L{l}.npy', np.concatenate(src[l])); np.save(f'{a.data}/tix_L{l}.npy', np.concatenate(tix[l])); meta['kept'][l] = len(Pq); meta['bytes'][l] = int(Pq.nbytes); del Pq
    json.dump(meta, open(f'{a.out}/data_meta.json', 'w'), indent=1); print('leaves', meta['kept'], f'{time.time()-t0:.0f}s', flush=True)
    meta['umax_initial'] = dict(min=min(umax), max=max(umax)); meta['total_seconds'] = time.time()-t0; json.dump(meta, open(f'{a.out}/data_meta.json', 'w'), indent=1)
