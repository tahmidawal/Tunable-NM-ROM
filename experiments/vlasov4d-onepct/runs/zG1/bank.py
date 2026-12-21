"""Separable Fourier–Hermite coordinate network and tested CN span solve.

The output layer learns ordered modes of the training fields. The weak form
uses the M=4R and thin QR convention of jcp-combined/c2common.py and t2core.py.
"""
import numpy as np
import scipy.linalg as la
import vp
import jax
import jax.numpy as j

WAVE = np.array([(1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, -1)])
DEG = np.array([(d-i, i) for d in range(12) for i in range(d+1)])
WIDTHS = (4, 8, 12, 16)
RULES = (14, 18, 22, 26, 30, 36)
STEPS = (16, 32, 64, 128, 256, 512)
TOLS = (1e-10, 1e-13)


def space(n, shift=0.):
    z = (np.arange(n)+shift)*2*np.pi/n
    Z = np.stack(np.meshgrid(z, z, indexing='ij'), -1).reshape(-1, 2)
    phase = Z @ WAVE.T
    X = np.column_stack([np.ones(n*n), np.sqrt(2)*np.cos(phase), np.sqrt(2)*np.sin(phase)])
    dX = np.stack([np.column_stack([np.zeros(n*n), -X[:, 7:]*w, X[:, 1:7]*w]) for w in WAVE.T])
    return X, dX


def velocity(v):
    f = [np.exp(-v*v/2)*np.pi**(-.25)]
    for d in range(1, 13):
        f.append(np.sqrt(2/d)*v*f[-1]-(np.sqrt((d-1)/d)*f[-2] if d>1 else 0))
    f = np.array(f).T
    df = f[:, :-1]*v[:, None]-np.sqrt(2*np.arange(1, 13))*f[:, 1:]
    u, w = DEG.T

    def product(a, b):
        return (a[:, None, u]*b[None, :, w]).reshape(len(v)**2, len(DEG))
    return product(f, f), np.stack([product(df, f), product(f, df)])


def tables(n, nv=None):
    nv = nv or n
    return space(n)[0], velocity(np.arange(nv)*12/nv-6)[0]


@jax.jit
def project(frames, x, v):
    return (x.T @ frames.reshape(len(frames), len(x), len(v))) @ v


def learn(projected, rx, rv, width):
    # Eckart–Young solution of structured output-weight regression in the
    # orthonormalized product features. Restore continuous feature coordinates.
    _, sigma, vt = la.svd(projected.reshape(len(projected), -1), full_matrices=False)
    raw = la.inv(rx) @ vt[:width].reshape(width, len(rx), len(rv)) @ la.inv(rv).T
    # Normalize using Lebesgue measure dv and spatial average.
    bank = la.qr(raw.reshape(width, -1).T, mode='economic')[0]
    return bank.reshape(len(rx), len(rv), width), sigma


