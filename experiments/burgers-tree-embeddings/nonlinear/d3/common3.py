"""Shared helpers of the 3D study: paths, spectral training solver, field synthesis, leaves."""
import os, sys, functools
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

HERE = os.path.dirname(os.path.abspath(__file__)); LANE = os.path.dirname(os.path.dirname(HERE))
REPO = os.environ.get('ATREE_REPO', f'{LANE}/release/adaptive-patch-tree')
for p in (REPO, HERE):
    if p not in sys.path: sys.path.insert(0, p)
from bench import spectral as P                                                    # noqa: E402
import cases3 as K3                                                                # noqa: E402

NU = 2e-3
LEVELS = [2, 3, 4, 5]                               # decoder levels: leaf widths 1/4 .. 1/32 (same range of nu/h as levels 3-6 of the 2D study)
GRID = {2: 128, 3: 256, 4: 256, 5: 256}             # cell-centre grid each level's training leaves are cut from (32, 32, 16, 8 voxels across)
DEV_CASES = ['dev3A_smooth', 'dev3B_pulse', 'dev3C_sheet', 'dev3D_two_pulses']
DATA = os.environ.get('D3_DATA', '/cluster/tufts/paralab/tawal01/ptb-shared/d3/data')
DEVREFS = os.environ.get('D3_DEVREFS', '/cluster/tufts/paralab/tawal01/burgers-tree-embeddings-20261118-1044bfe3/archive/r2refs/output/burgers3d'
                         if os.path.isdir('/cluster/tufts') else '/home/tahmid/Dev/patch-tree-refs/burgers3d')


def dt_for(n, factor=8):
    return .025/int(np.ceil(.025*factor*n))


@functools.lru_cache(None)
def solver(n, blocks=10):
    dt = dt_for(n); return P.trajectory(n, 3, NU, dt, blocks, round(.25/blocks/dt))


def initial_coefficients(case, n):
    """Sine coefficients (n-1)^3 of the initial field by the trapezoid sine transform on the n-node grid (the fields are smooth: the
    narrowest Gaussian has sigma 0.022, whose spectrum at mode 128 is below 1e-16)."""
    x = np.arange(1, n)/n; X, Y, Z = np.meshgrid(x, x, x, indexing='ij', sparse=True)
    return P.analysis(jnp.asarray(K3.initial(X, Y, Z, case)), n)


def solve_case(case, n=128, blocks=10):
    """Coefficients at t = 0, .025, ..., .25 : (blocks+1, n-1, n-1, n-1)."""
    return solver(n, blocks)(initial_coefficients(case, n))


@functools.lru_cache(None)
def _sines(g, k, lo=0, hi=None):
    x = (np.arange(g)+.5)/g; return jnp.asarray(np.sin(np.pi*np.outer(x[lo:hi], np.arange(1, k+1))))


@jax.jit
def _synth(b, Sx, Sy, Sz):
    return jnp.einsum('ia,ajk->ijk', Sx, jnp.einsum('jb,abk->ajk', Sy, jnp.einsum('kc,abc->abk', Sz, b)))


def synth(b, g, xs=None):
    """Sine coefficients (K, K, K) -> field on the g^3 cell-centre grid (or only the x-slab xs = (lo, hi))."""
    k = b.shape[-1]; S = _sines(g, k); Sx = S if xs is None else S[xs[0]:xs[1]]
    return _synth(jnp.asarray(b), Sx, S, S)


def patches(u, l):
    g = u.shape[0]; n = 1 << l; m = g >> l
    return u.reshape(n, m, n, m, n, m).transpose(0, 2, 4, 1, 3, 5).reshape(n**3, m, m, m)


def dev_coefficients(case):
    """Stored reference coefficients of a development case at t = 0, .05, ..., .25 (6, 127, 127, 127)."""
    return np.load(f'{DEVREFS}/{case}_nu0.002.npz')['coefficients']


def cfeat(level, nu=NU):
    """Leaf-size input of the decoder: scaled log2(nu/h); 0 at nu/h = 1e-3 * 2^4.5 as in the 2D model."""
    return (np.log2(nu*2.0**level)+float(np.log2(1e3)-4.5))/1.5
