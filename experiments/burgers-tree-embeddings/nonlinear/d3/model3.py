"""3D shared patch decoder g(z, xi; c) and per-level encoders: the 2D model of nonlinear/model.py with xi in [0,1]^3.

Leaf field: u(xi) ~ a + s * g(z, xi; c), z in R^k, (a, s) per leaf, c = scaled log2(nu / h) (one network for every level).
A hypernetwork maps (z, c) to the first-layer weights of a coordinate MLP (H1 ridge features tanh(W(z) xi + b(z))) and to FiLM
scales/shifts of two shared hidden layers. Widths are in `cfg` = dict(k, H1, H, HT), stored with the weights.
Encoders give only an initial guess for the latent (one strided 3D CNN per level, on the level's training grid).
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

LEVELS = [2, 3, 4, 5]
DEFAULT = dict(H1=48, H=128, HT=256)


def dense(key, i, o, scale=1.0):
    return dict(W=jax.random.normal(key, (i, o))*scale/np.sqrt(i), b=jnp.zeros(o))


def lin(p, x): return x@p['W']+p['b']


def init_decoder(key, cfg):
    k, H1, H, HT = cfg['k'], cfg['H1'], cfg['H'], cfg['HT']; ks = jax.random.split(key, 12)
    return dict(t1=dense(ks[0], k+1, HT, 1.4), t2=dense(ks[1], HT, HT, 1.4), hW=dense(ks[2], HT, 3*H1, .3), hb=dense(ks[3], HT, H1, .3),
                W0=jax.random.normal(ks[4], (H1, 3))*2.0, b0=jax.random.normal(ks[5], (H1,))*1.0,
                f2=dense(ks[6], HT, 2*H, .1), f3=dense(ks[7], HT, 2*H, .1),
                l2=dense(ks[8], H1, H, 1.4), l3=dense(ks[9], H, H, 1.4), out=dense(ks[10], H+H1, 1, 1.0))


def hyper(p, z, c):
    """Per-leaf quantities (computed once per leaf, not per point)."""
    H1 = p['W0'].shape[0]; H = p['l3']['b'].shape[0]
    t = jax.nn.gelu(lin(p['t1'], jnp.concatenate([z, jnp.full((1,), c, z.dtype)]))); t = jax.nn.gelu(lin(p['t2'], t))
    W = p['W0']+3.0*lin(p['hW'], t).reshape(H1, 3); b = p['b0']+3.0*lin(p['hb'], t)
    f2 = lin(p['f2'], t); f3 = lin(p['f3'], t)
    return W, b, 1+f2[:H], f2[H:], 1+f3[:H], f3[H:]


def point(p, Hy, xi):
    """One point xi (3,) given the per-leaf quantities Hy = hyper(...)."""
    W, b, g2, b2, g3, b3 = Hy; h1 = jnp.tanh(W@(2*xi-1)+b)
    h2 = jax.nn.gelu(g2*lin(p['l2'], h1)+b2); h3 = jax.nn.gelu(g3*lin(p['l3'], h2)+b3)
    return lin(p['out'], jnp.concatenate([h3, h1]))[0]


def decode(p, z, c, xi):
    """z (k,), c scalar, xi (P, 3) in [0,1]^3 -> (P,)."""
    W, b, g2, b2, g3, b3 = hyper(p, z, c)
    h1 = jnp.tanh((2*xi-1)@W.T+b)
    h2 = jax.nn.gelu(g2*lin(p['l2'], h1)+b2); h3 = jax.nn.gelu(g3*lin(p['l3'], h2)+b3)
    return lin(p['out'], jnp.concatenate([h3, h1], -1))[:, 0]


def conv(p, x): return jax.lax.conv_general_dilated(x, p['W'], (2, 2, 2), 'SAME', dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'))+p['b']


def init_encoder(key, k, m):
    """m voxels across (8, 16 or 32): strided convolutions down to 2^3."""
    n = int(np.log2(m))-1; ch = [4]+[32, 64, 128, 128][:n]; ks = jax.random.split(key, n+2)
    cs = [dict(W=jax.random.normal(ks[i], (3, 3, 3, ch[i], ch[i+1]))*np.sqrt(2/(27*ch[i])), b=jnp.zeros(ch[i+1])) for i in range(n)]
    return dict(conv=cs, d1=dense(ks[n], 8*ch[-1], 256, 1.4), d2=dense(ks[n+1], 256, k, 1.0))


def encode(p, Y):
    """Normalized leaves (B, m, m, m) -> latents (B, k)."""
    m = Y.shape[-1]; x = ((jnp.arange(m)+.5)/m*2-1).astype(Y.dtype); o = jnp.ones((m,), Y.dtype)
    co = [jnp.broadcast_to(jnp.einsum('i,j,k->ijk', *[x if a == b else o for b in range(3)]), Y.shape) for a in range(3)]
    h = jnp.stack([Y]+co, -1)
    for cp in p['conv']: h = jax.nn.gelu(conv(cp, h))
    return lin(p['d2'], jax.nn.gelu(lin(p['d1'], h.reshape(h.shape[0], -1))))


def normalize(P):
    a = P.mean((1, 2, 3)); s = P.std((1, 2, 3))+1e-12
    return (P-a[:, None, None, None])/s[:, None, None, None], a, s


def init(key, cfg, sizes):
    """sizes: {level: voxels across of the leaves the encoder of that level sees}."""
    ks = jax.random.split(key, 1+len(sizes))
    return dict(dec=init_decoder(ks[0], cfg), enc={str(l): init_encoder(ks[i+1], cfg['k'], m) for i, (l, m) in enumerate(sorted(sizes.items()))})


def grid(m, st=1):
    """Cell-centre points of an m^3 leaf (every st-th), (P, 3), C order."""
    x = (np.arange(m)+.5)/m; x = x[st//2::st]; X = np.meshgrid(x, x, x, indexing='ij'); return np.stack([a.ravel() for a in X], -1)
