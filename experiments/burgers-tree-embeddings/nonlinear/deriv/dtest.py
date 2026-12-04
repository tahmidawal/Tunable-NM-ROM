"""Local checks (a few seconds on a GPU): out/tests.json.
1 the exact evaluator reproduces stored training leaves of nonlinear/data (pixels) and its derivatives match finite differences;
2 default-width initial weights are identical to nonlinear/model.py; 3 decoder jets match autodiff of model.decode."""
import os, sys, json
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ddata as DD, dmodel as DM
from ddata import C
M = DM.M; out = {}; ix = dict(np.load(f'{HERE}/out/index_local.npz')); NF = 40; bank = jnp.asarray(DD.load_bank(NF)); ev0 = jax.jit(DD.make_eval(), static_argnums=(6, 7)); ev = lambda *q: ev0(bank, *q); rng = np.random.default_rng(0)
for l in C.LEVELS:
    n = 1 << l; m = C.N >> l; rows = np.sort(rng.choice(np.flatnonzero(ix[f'fid_L{l}'] < min(NF, len(bank))), 8, replace=False)); P = np.load(f'{C.HERE}/data/train_L{l}.npy', mmap_mode='r')[rows]
    fid = jnp.asarray(ix[f'fid_L{l}'][rows]); lx = jnp.asarray(ix[f'leaf_L{l}'][rows]//n); ly = jnp.asarray(ix[f'leaf_L{l}'][rows] % n); xs = jnp.asarray(rng.random((8, 16))); e = 1e-4/2.**-l*0+1e-5
    pix, U, UX, UY, LP = ev(fid, lx, ly, xs, xs, l, m); h = 2.**-l; d = e/h
    Up = ev(fid, lx, ly, xs+d, xs, l, m)[1]; Um = ev(fid, lx, ly, xs-d, xs, l, m)[1]; Vp = ev(fid, lx, ly, xs, xs+d, l, m)[1]; Vm = ev(fid, lx, ly, xs, xs-d, l, m)[1]
    fdx = (Up-Um)/(2*e); fdy = (Vp-Vm)/(2*e); fdl = (Up+Um+Vp+Vm-4*U)/e**2; rel = lambda A, Bm: float(jnp.abs(A-Bm).max()/jnp.abs(Bm).max())
    out[f'level{l}'] = dict(pixel_leaf_max_difference_from_stored=float(np.abs(np.asarray(pix)-P).max()), ux_vs_finite_difference=rel(fdx, UX), uy_vs_finite_difference=rel(fdy, UY), laplacian_vs_finite_difference=rel(fdl, LP))
a = DM.init(jax.random.PRNGKey(8), 8); b = M.init(jax.random.PRNGKey(8), 8); out['init_identical_to_model_py'] = bool(all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))))
pd = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), a['dec']); z = jnp.asarray(rng.normal(size=8)); xi = jnp.asarray(rng.random((32, 2))); g, gx, gy, gl = DM.jets(pd, DM.hyper(pd, z, .3), xi)
f = lambda x: M.decode(pd, z, .3, x[None])[0]; G = jax.vmap(jax.grad(f))(xi); Hs = jax.vmap(jax.hessian(f))(xi)
out['jets_vs_autodiff_of_model_decode'] = dict(value=float(jnp.abs(g-jax.vmap(f)(xi)).max()), gradient=float(jnp.abs(jnp.stack([gx, gy], -1)-G).max()), laplacian=float(jnp.abs(gl-Hs[:, 0, 0]-Hs[:, 1, 1]).max()))
json.dump(out, open(f'{HERE}/out/tests.json', 'w'), indent=1); print(json.dumps(out, indent=1))
