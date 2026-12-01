"""B13 figures: re-run one solve per method per development case and keep the fields at the six saved times.

Ours: adaptive tree (cells and coefficients at each saved time, plus the field on a 512^2 grid).
Baselines: POD-1024 LSPG, autoencoder-64 LSPG and the CROM-style network with latent 64, using the
networks trained and retained by job b12romsolve. No timing is taken here; this job only produces pictures.
"""
import argparse, pickle
from common import *
import adaptive_tree as AT, patch_tree as PT, bench_cases as B, bench_score as SC
import rom_baselines as RB, rom_solve as RS
from neural.named_references import initial
from patch_tree_offline import locate

TIMES = [0., .05, .1, .15, .2, .25]


def march(step, z0, dt):
    marks = {int(round(t/dt)): i for i, t in enumerate(TIMES)}; z = z0; out = {0: z0}
    for n in range(1, int(round(.25/dt))+1):
        z, _ = step(z)
        if n in marks: out[marks[n]] = z
    return [out[i] for i in range(6)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='devB,devC,devD')
    ap.add_argument('--tol', type=float, default=1e-2); ap.add_argument('--nu', type=float, default=.001); ap.add_argument('--dt', type=float, default=1.25e-3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); G = 256; U = 512
    result = dict(meta=preflight(), status='running', purpose='fields for figures; no timing', test_cohort_read=False, cases=[]); save(out/'result.json', result)
    roms = locate('b12romsolve'); v1, _ = RB.load('b10refs2d', a.nu, {'train', 'dev'}); ext, _ = RB.load('b11trainextL', a.nu, {'trainext'})
    x = (np.arange(G)+.5)/G; S = SC.sines(x, 511); xu = (np.arange(U)+.5)/U; Su = SC.sines(xu, 511)
    Xtr = np.concatenate([RB.to_grid(b, S) for r, b in v1 if r['cohort'] == 'train']+[RB.to_grid(b, S) for r, b in ext]).reshape(-1, G*G)
    scale = float(np.abs(Xtr).max()); _, sv, Vt = np.linalg.svd(Xtr/scale, full_matrices=False); Bk = jnp.asarray(Vt[:1024])
    pod_dec = lambda z: Bk.T@z; pod_step = RS.lspg(pod_dec, 1024, G, a.nu, a.dt, scale)
    load = lambda n: jax.tree_util.tree_map(jnp.asarray, pickle.load(open(roms/n, 'rb')))
    pae = load('ae64.pkl'); ae_dec = lambda z: RB.mlp(pae['dec'], z); ae_step = RS.lspg(ae_dec, 64, G, a.nu, a.dt, scale)
    pco = load('coord64.pkl'); freq = jnp.asarray([1., 2., 4., 8., 16., 32.])
    xy = jnp.stack(jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing='ij'), -1).reshape(-1, 2)
    def feats(p):
        ph = 2*jnp.pi*p[..., None]*freq
        return jnp.concatenate([2*p-1, jnp.sin(ph).reshape(p.shape[:-1]+(-1,)), jnp.cos(ph).reshape(p.shape[:-1]+(-1,))], -1)
    FE = feats(xy); bnd = 16*xy[:, 0]*(1-xy[:, 0])*xy[:, 1]*(1-xy[:, 1]); sub = jnp.asarray(np.arange(0, G, G//32)); coarse = (sub[:, None]*G+sub[None]).reshape(-1)
    pts = xy[jnp.asarray(np.random.default_rng(1).choice(G*G, 4096, replace=False))]
    def dec_idx(z, idx):
        hh = jnp.concatenate([FE[idx], jnp.broadcast_to(z, (len(idx), len(z)))], -1); return bnd[idx]*RB.mlp(pco['dec'], hh, jnp.tanh)[:, 0]
    def dec_xy(z, p):
        hh = jnp.concatenate([feats(p), z]); return 16*p[0]*(1-p[0])*p[1]*(1-p[1])*RB.mlp(pco['dec'], hh, jnp.tanh)[0]
    allidx = jnp.arange(G*G); co_full = jax.jit(lambda z: dec_idx(z, allidx)); co_step = RS.crom(dec_xy, 64, pts, a.nu, a.dt, scale)
    fit_idx = jnp.asarray(np.random.default_rng(0).choice(G*G, 16384, replace=False)); V = PT.poly_shapes(21)
    for r, b in v1:
        if r['cohort'] != 'dev' or not any(c in r['case'] for c in a.cases.split(',')): continue
        ref256 = RB.to_grid(b, S); ref512 = Su[:, :b.shape[-1]]@b@Su[:, :b.shape[-1]].T; f0 = jnp.asarray(ref256[0].reshape(-1)/scale)
        pod = np.stack([np.asarray(scale*pod_dec(z)).reshape(G, G) for z in march(pod_step, Bk@f0, a.dt)])
        z0, _ = RB.fit_latent(ae_dec, RB.mlp(pae['enc'], f0), f0); ae = np.stack([np.asarray(scale*ae_dec(z)).reshape(G, G) for z in march(ae_step, z0, a.dt)])
        z0, _ = RB.fit_latent(lambda z: dec_idx(z, fit_idx), RB.mlp(pco['enc'], f0[coarse]), f0[fit_idx]); co = np.stack([np.asarray(scale*co_full(z)).reshape(G, G) for z in march(co_step, z0, a.dt)])
        AT.configure(8, 3); u0 = lambda q: initial(q, r['definition'])
        saved, info = AT.solve(u0, V, a.nu, a.tol, 7, a.dt, TIMES[1:], regrid_every=8, adapt=True, max_cells=650, reproject=True, sensor='l2', buffer=2)
        ours = np.stack([AT.uniform_grid(saved[t][0], V, saved[t][1], U) for t in TIMES]); trees = [[list(map(int, c)) for c in saved[t][0]] for t in TIMES]
        err = lambda f, ref: [float(np.linalg.norm(f[i]-ref[i])/np.linalg.norm(ref[i])) for i in range(6)]
        np.savez_compressed(out/f"{r['case']}.npz", times=np.asarray(TIMES), ref256=ref256.astype(np.float32), ref512=ref512.astype(np.float32),
                            ours512=ours.astype(np.float32), pod256=pod.astype(np.float32), ae256=ae.astype(np.float32), coord256=co.astype(np.float32))
        result['cases'].append(dict(case=r['case'], trees=trees, errors=dict(ours=err(ours, ref512), pod1024=err(pod, ref256), ae64=err(ae, ref256), coord64=err(co, ref256)),
                                    cells=[len(t) for t in trees], file=f"{r['case']}.npz", sha256=digest(out/f"{r['case']}.npz")))
        save(out/'result.json', result); print('snapshots', r['case'], result['cases'][-1]['errors'], flush=True)
    result['status'] = 'complete'; save(out/'result.json', result)


if __name__ == '__main__':
    main()
