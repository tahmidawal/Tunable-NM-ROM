"""Shared paths and helpers for the Navier-Stokes decoder-leaf study (nonlinear/nsdec)."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); NONLIN = os.path.dirname(HERE); LANE = os.path.dirname(NONLIN)
REPO = f'{LANE}/release/adaptive-patch-tree'
for p in (REPO, NONLIN, HERE):
    if p not in sys.path: sys.path.insert(0, p)
_CL = '/cluster/tufts/paralab/tawal01'
SHARED = os.environ.get('NSD_SHARED', f'{_CL}/ptb-shared/nsd' if os.path.isdir(f'{_CL}/ptb-shared') else f'{HERE}/local_shared')   # large files (never committed)
NS_REFS = os.environ.get('NS_REFS', '/home/tahmid/Dev/patch-tree-refs/ns' if os.path.isdir('/home/tahmid/Dev/patch-tree-refs/ns')
                         else f'{_CL}/burgers-tree-embeddings-20261118-1044bfe3/archive/r2refs/output/ns')
N = 1024                                   # scoring grid (cell centres), as scripts/run_ns.py
LEVELS = [2, 3, 4, 5]                      # decoder leaf levels (leaf width 1/4 .. 1/32)
PX = {2: 64, 3: 64, 4: 64, 5: 32}          # samples per axis of a stored training leaf
STRIDE = {2: 4, 3: 2, 4: 1, 5: 1}          # level 2/3 leaves are point samples at every 4th/2nd point (exact values, not averages)
DEV = ['nsA_thick', 'nsB_thin']
C_MID, C_HALF = -2.56, 1.75


def cfeat(level, nu):
    """Leaf-size input of the decoder: log2 of (viscous length sqrt(nu * L / U), L = U = 1) over (leaf width), scaled to about [-1.5, 1.5]."""
    return (0.5*np.log2(nu)+level-C_MID)/C_HALF


def patches(u, l, n=None):
    """(n, n, ...) field -> (4^l, m, m, ...) leaves, leaf index = ix * 2^l + iy."""
    n = n or u.shape[0]; m = n >> l; q = 1 << l; tail = u.shape[2:]
    return u.reshape((q, m, q, m)+tail).transpose((0, 2, 1, 3)+tuple(range(4, 4+len(tail)))).reshape((q*q, m, m)+tail)


def sample_leaves(cc, nd, l):
    """Training samples of the level-l leaves. cc: (1024, 1024, 2) at cell centres (i + 1/2)/1024; nd: at nodes i/1024.
    Stride 1: the cell-centre values. Stride 2 (4): node values at i = 2j+1 (4j+2), which are the cell centres of the 512 (256) grid."""
    s = STRIDE[l]
    return patches(cc, l) if s == 1 else patches(nd[s//2::s, s//2::s], l)


def poly_resid(P, p):
    """Per-leaf squared residual (summed over samples and components) of the best tensor degree-p polynomial per component. P (n, m, m, C)."""
    m = P.shape[1]; x = (np.arange(m)+.5)/m; Q, _ = np.linalg.qr(np.polynomial.legendre.legvander(2*x-1, p))
    Cf = np.einsum('xa,nxyc,yb->nabc', Q, P, Q); R = np.einsum('xa,nabc,yb->nxyc', Q, Cf, Q)
    return ((P-R)**2).sum((1, 2, 3))
