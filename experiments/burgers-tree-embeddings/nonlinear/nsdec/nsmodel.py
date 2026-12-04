"""Vector-valued trained leaf decoder for the velocity (pure JAX). Same architecture as nonlinear/model.py with two outputs.

Leaf field:  (u, v)(xi) ~ (a_u, a_v) + s * g(z, xi; c),   xi in [0,1]^2, z in R^k shared by both components, one scale s, one offset per component:
k + 3 numbers per leaf. c = nscommon.cfeat(level, nu): viscous length over leaf width.
Decoder: a hypernetwork maps (z, c) to the first-layer weights of a coordinate MLP (ridge features tanh(W(z) xi + b(z))) and to FiLM scales/shifts
of two shared hidden layers. Encoders (initial guess for the latent only): one strided CNN per level; inputs u, v, x, y; c joins before the dense layers.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)


def dense(key, i, o, scale=1.0):
    return dict(W=jax.random.normal(key, (i, o))*scale/np.sqrt(i), b=jnp.zeros(o))


def lin(p, x): return x@p['W']+p['b']


def init_decoder(key, k, nout=2, H1=48, H=128, HT=256):
    ks = jax.random.split(key, 12)
    return dict(t1=dense(ks[0], k+1, HT, 1.4), t2=dense(ks[1], HT, HT, 1.4), hW=dense(ks[2], HT, 2*H1, .3), hb=dense(ks[3], HT, H1, .3),
                W0=jax.random.normal(ks[4], (H1, 2))*2.0, b0=jax.random.normal(ks[5], (H1,))*1.0,
                f2=dense(ks[6], HT, 2*H, .1), f3=dense(ks[7], HT, 2*H, .1),
                l2=dense(ks[8], H1, H, 1.4), l3=dense(ks[9], H, H, 1.4), out=dense(ks[10], H+H1, nout, 1.0))


def hyper(p, z, c):
    """Per-leaf quantities (once per leaf, not per point)."""
    H1 = p['W0'].shape[0]; H = p['l2']['b'].shape[0]
    t = jax.nn.gelu(lin(p['t1'], jnp.concatenate([z, jnp.reshape(c, (1,)).astype(z.dtype)]))); t = jax.nn.gelu(lin(p['t2'], t))
    W = p['W0']+3.0*lin(p['hW'], t).reshape(H1, 2); b = p['b0']+3.0*lin(p['hb'], t)
    f2 = lin(p['f2'], t); f3 = lin(p['f3'], t)
    return W, b, 1+f2[:H], f2[H:], 1+f3[:H], f3[H:]


def point(p, Hy, x):
    """One point x (2,) in [0,1]^2 -> (nout,)."""
    W, b, g2, b2, g3, b3 = Hy; h1 = jnp.tanh(W@(2*x-1)+b)
    h2 = jax.nn.gelu(g2*lin(p['l2'], h1)+b2); h3 = jax.nn.gelu(g3*lin(p['l3'], h2)+b3)
    return lin(p['out'], jnp.concatenate([h3, h1], -1))


def decode(p, z, c, xi):
    """z (k,), c scalar, xi (P, 2) -> (P, nout)."""
    Hy = hyper(p, z, c); return jax.vmap(lambda x: point(p, Hy, x))(xi)


def conv(p, x): return jax.lax.conv_general_dilated(x, p['W'], (2, 2), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC'))+p['b']


def init_encoder(key, k, px, nin=2):
    n = int(np.log2(px))-2; ch = [nin+2]+[32, 64, 128, 128, 128][:n]; ks = jax.random.split(key, n+2)
    cs = [dict(W=jax.random.normal(ks[i], (3, 3, ch[i], ch[i+1]))*np.sqrt(2/(9*ch[i])), b=jnp.zeros(ch[i+1])) for i in range(n)]
    return dict(conv=cs, d1=dense(ks[n], 16*ch[-1]+1, 256, 1.4), d2=dense(ks[n+1], 256, k, 1.0))


def encode(p, Y, c):
    """Normalized leaves (B, m, m, nin), c (B,) -> latents (B, k)."""
    m = Y.shape[1]; x = ((jnp.arange(m)+.5)/m*2-1).astype(Y.dtype); X = jnp.broadcast_to(x[:, None], (m, m)); sh = Y.shape[:3]
    h = jnp.concatenate([Y, jnp.broadcast_to(X, sh)[..., None], jnp.broadcast_to(X.T, sh)[..., None]], -1)
    for cp in p['conv']: h = jax.nn.gelu(conv(cp, h))
    return lin(p['d2'], jax.nn.gelu(lin(p['d1'], jnp.concatenate([h.reshape(h.shape[0], -1), c[:, None].astype(Y.dtype)], 1))))


def normalize(P):
    """(B, m, m, C) -> unit mean square per entry, per-component mean removed."""
    a = P.mean((1, 2)); d = P-a[:, None, None]; s = jnp.sqrt((d**2).mean((1, 2, 3)))+1e-12
    return d/s[:, None, None, None], a, s


def augment(P, key):
    """Random element of the symmetry group of the square acting on a velocity leaf (B, m, m, 2): the equations are invariant under each."""
    k1, k2, k3 = jax.random.split(key, 3); B = P.shape[0]; b = lambda k: jax.random.bernoulli(k, .5, (B, 1, 1, 1))
    P = jnp.where(b(k1), jnp.swapaxes(P, 1, 2)[..., ::-1], P)                      # (x, y, u, v) -> (y, x, v, u)
    P = jnp.where(b(k2), P[:, ::-1]*jnp.asarray([-1., 1.], P.dtype), P)            # x -> 1 - x, u -> -u
    return jnp.where(b(k3), P[:, :, ::-1]*jnp.asarray([1., -1.], P.dtype), P)      # y -> 1 - y, v -> -v


def init(key, k, levels, px, **kw):
    ks = jax.random.split(key, len(levels)+1)
    return dict(dec=init_decoder(ks[0], k, **kw), enc={str(l): init_encoder(ks[i+1], k, px[l]) for i, l in enumerate(levels)})
