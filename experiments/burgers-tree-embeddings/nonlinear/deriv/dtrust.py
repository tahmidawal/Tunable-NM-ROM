"""Diagnosis of the runaway leaf (development cases; the reference is used for scoring only).

  python dtrust.py --out DIR --models old=old,dvtB=SHARE/dvtB/model.pkl [--range 1] [--track 1]

range  Latents the decoder met in training: encoder latents of 20,000 training leaves per level (training cases only; needs nonlinear/data,
       so it runs where that folder exists) and the fitted latents of the held-out development leaves (from <name>_leaf.npz of deval.py if given).
       Per level: quantiles of the largest latent component |z|_max and of the norm.
track  Fixed uniform level-3 tree, every leaf a decoder leaf (msolve.Strong), ridge (and the other cases): every 5 steps and for every leaf the
       largest latent, the scale s, the conditioning of the tangent Gram matrix J^T W J (columns scaled to unit norm), and the share of the
       leaf's right-hand side outside its tangent space; at the outputs the leaf's error. Written to DIR/<name>_track.json.
"""
import sys, os, json, pickle, argparse
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import deval as E
from deval import C, MS, B, SC, R, DM, M
K = 8


def latent_range(params, name, out, leaf=None, n=20000):
    res = dict(model=name, training_encoder={}, development_fitted={}); rng = np.random.default_rng(0); vf = C.val_file_ids(); p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params)
    q = lambda a: {k_: float(np.quantile(a, v_)) for k_, v_ in (('median', .5), ('q99', .99), ('q99.9', .999), ('max', 1.))}
    for l in C.LEVELS:
        f = f'{C.HERE}/data/train_L{l}.npy'
        if os.path.exists(f):
            P = np.load(f, mmap_mode='r'); s = np.load(f'{C.HERE}/data/src_L{l}.npy'); i = np.sort(rng.choice(np.flatnonzero(~np.isin(s, vf)), n, replace=False)); enc = jax.jit(lambda Pb: M.encode(p64['enc'][str(l)], M.normalize(Pb)[0]))
            Z = np.concatenate([np.asarray(enc(jnp.asarray(np.asarray(P[i[a:a+500]], np.float64)))) for a in range(0, n, 500)]); res['training_encoder'][l] = dict(leaves=n, zmax=q(np.abs(Z).max(1)), znorm=q(np.linalg.norm(Z, axis=1)))
        if leaf is not None:
            Z = np.concatenate([leaf[k_][:, :K] for k_ in leaf if k_.endswith(f'|L{l}|lat')]); Z = Z[np.abs(Z).sum(1) > 0]; res['development_fitted'][l] = dict(leaves=len(Z), zmax=q(np.abs(Z).max(1)), znorm=q(np.linalg.norm(Z, axis=1)))
    json.dump(res, open(f'{out}/{name}_range.json', 'w'), indent=1); print(name, json.dumps(res['training_encoder'].get(3)), json.dumps(res['development_fitted'].get(3)), flush=True); return res


def track(params, name, out, level=3, plan=((1, .0025), (1, .00125)), cases=('devC', 'devB', 'devD'), every=5):
    rows = []; x = (np.arange(C.N)+.5)/C.N
    for f32, dt in plan:
        sv = MS.Strong(params, level, 16, f32=bool(f32), penalty=10.)
        for case in cases:
            z, row = R.load(C.DEV, case, C.NU); b = z['coefficients']; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; u0fn = lambda pts: B.initial(pts, row['definition']); u0 = B.initial2d(x[:, None], x[None, :], row['definition'])
            act, th, Cp = sv.initial(u0fn, u0, False); Cpj = jnp.asarray(Cp); T_ = []; ser = dict(zmax=[], s=[], cond=[], res=[]); leaf_err = []; errs = []; t = 0.; nsub = int(round(.05/dt)); ok = True
            def rec():
                a, tj, v = sv.pack(act, th); _, _, res, cn = sv.rate(tj, Cpj, a, v); T_.append(t); ser['zmax'].append(np.abs(th[:, :K]).max(1)); ser['s'].append(th[:, K+1].copy()); ser['cond'].append(np.asarray(cn)[:len(act)]); ser['res'].append(np.asarray(res)[:len(act)])
            def score(k):
                U = sv.render(act, th, Cp); e2 = C.patches((U-ref[k])**2, level).sum((1, 2)); leaf_err.append(e2); errs.append(float(np.sqrt(((U-ref[k])**2).mean())/SC.reference_norm(b[k])))
            rec(); score(0)
            for k in range(1, 6):
                for s0 in range(0, nsub, every):
                    a, tj, v = sv.pack(act, th); tn, _ = sv.advance(tj, Cpj, a, v, dt, min(every, nsub-s0)); th = np.array(tn)[:len(act)]; t += dt*min(every, nsub-s0)
                    if not np.isfinite(th).all(): ok = False; break
                    rec()
                if not ok: break
                score(k)
            w = int(np.argmax(leaf_err[-1])); A = {k_: np.asarray(v_) for k_, v_ in ser.items()}
            rows.append(dict(model=name, case=row['case'], level=level, f32=f32, dt=dt, ok=ok, gpu=E.GPU, errors=errs, times=T_, worst_leaf=[w >> level, w & ((1 << level)-1)], worst_leaf_share=[float(e[w]/e.sum()) for e in leaf_err],
                             worst=dict(zmax=A['zmax'][:, w].tolist(), s=A['s'][:, w].tolist(), cond=A['cond'][:, w].tolist(), res=A['res'][:, w].tolist()),
                             all_leaves=dict(zmax_max=A['zmax'].max(1).tolist(), cond_max=A['cond'].max(1).tolist(), res_max=A['res'].max(1).tolist(), res_median=np.median(A['res'], 1).tolist(), s_abs_min=np.abs(A['s']).min(1).tolist()),
                             other_leaves=dict(zmax_max=np.delete(A['zmax'], w, 1).max(1).tolist(), res_max=np.delete(A['res'], w, 1).max(1).tolist(), cond_max=np.delete(A['cond'], w, 1).max(1).tolist())))
            json.dump(rows, open(f'{out}/{name}_track.json', 'w'), indent=1); r = rows[-1]; i = slice(None, None, max(1, len(T_)//20))
            print(name, row['case'], f'f32={f32} dt={dt} err%', [round(100*e, 2) for e in errs], 'worst leaf', r['worst_leaf'], 'share', [round(s_, 2) for s_ in r['worst_leaf_share']], '\n  t   ', [round(v_, 3) for v_ in T_[i]], '\n  zmax', [round(v_, 1) for v_ in r['worst']['zmax'][i]],
                  '\n  s   ', [round(v_, 3) for v_ in r['worst']['s'][i]], '\n  cond', ['%.0f' % v_ for v_ in r['worst']['cond'][i]], '\n  res ', [round(v_, 2) for v_ in r['worst']['res'][i]], '\n  others: zmax', [round(v_, 1) for v_ in r['other_leaves']['zmax_max'][i]], 'res', [round(v_, 2) for v_ in r['other_leaves']['res_max'][i]], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--models', required=True); ap.add_argument('--range', type=int, default=1); ap.add_argument('--track', type=int, default=1); ap.add_argument('--leafdir', default=''); ap.add_argument('--cases', default='devC,devB,devD')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for item in a.models.split(','):
        name, path = item.split('='); params = E.load(path); DM.patch_widths(params); lf = f'{a.leafdir}/{name}_leaf.npz'
        if a.range: latent_range(params, name, a.out, dict(np.load(lf)) if a.leafdir and os.path.exists(lf) else None)
        if a.track: track(params, name, a.out, cases=tuple(a.cases.split(',')))
