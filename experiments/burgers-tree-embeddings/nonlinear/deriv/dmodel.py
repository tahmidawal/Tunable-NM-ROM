"""Decoder with layer widths taken from the weights (so a wider variant runs through the same code) and its exact xi-derivatives.

For the default widths (first layer 48, hidden 128, hypernetwork 256) `init` is bit-identical to nonlinear/model.py `init`, and
`point` / `hyper` are the functions of nonlinear/adaptive/smodel.py (= model.py / dsolve.py), so only the loss differs in training.
"""
import os, sys
import numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); NL = os.path.dirname(HERE); sys.path.insert(0, NL); sys.path.insert(0, NL+'/adaptive')
import model as M, smodel as SM

hyper, point = SM.hyper, SM.point


def init(key, k, H1=48, H=128, HT=256):
    ks = jax.random.split(key, 5); d = M.dense; kd = jax.random.split(ks[0], 12)
    dec = dict(t1=d(kd[0], k+1, HT, 1.4), t2=d(kd[1], HT, HT, 1.4), hW=d(kd[2], HT, 2*H1, .3), hb=d(kd[3], HT, H1, .3),
               W0=jax.random.normal(kd[4], (H1, 2))*2.0, b0=jax.random.normal(kd[5], (H1,))*1.0,
               f2=d(kd[6], HT, 2*H, .1), f3=d(kd[7], HT, 2*H, .1), l2=d(kd[8], H1, H, 1.4), l3=d(kd[9], H, H, 1.4), out=d(kd[10], H+H1, 1, 1.0))
    return dict(dec=dec, enc={str(l): M.init_encoder(ks[i+1], k, l) for i, l in enumerate([3, 4, 5, 6])})


def jets(pd, Hh, xi):
    """One leaf: hypernetwork outputs Hh, points xi (P, 2) -> g, g_x, g_y, g_xx + g_yy (derivatives in leaf coordinates)."""
    def one(x):
        f = lambda y: point(pd, Hh, y)
        def d2(v):
            (f0, d1), (_, dd) = jax.jvp(lambda y: jax.jvp(f, (y,), (v,)), (x,), (v,)); return f0, d1, dd
        f0, gx, gxx = d2(jnp.asarray([1., 0.], x.dtype)); _, gy, gyy = d2(jnp.asarray([0., 1.], x.dtype))
        return f0, gx, gy, gxx+gyy
    return jax.vmap(one)(xi)


def patch_widths(params):
    """Make nonlinear/model.py (used by msolve.Strong) follow the widths of these weights."""
    M.H1 = int(params['dec']['W0'].shape[0]); M.H = int(params['dec']['l2']['W'].shape[1]); M.HT = int(params['dec']['t2']['W'].shape[0])
