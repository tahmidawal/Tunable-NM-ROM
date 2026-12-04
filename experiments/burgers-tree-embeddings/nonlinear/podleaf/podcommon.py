"""Shared pieces of the POD-leaf baseline (numpy only): Legendre tables, the patch normalisation and weights used to train the decoder."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); NL = os.path.dirname(HERE)
if NL not in sys.path: sys.path.insert(0, NL)
import common as C

D = 15                                             # every mode is a tensor polynomial of degree D per axis on the leaf (the solver's 16 Gauss nodes per axis integrate products of two such modes exactly)
DFIT = {3: 15, 4: 15, 5: 11, 6: 7}                 # degree used when fitting pixel data of a level (128, 64, 32, 16 pixels per axis): higher degrees are not determined stably by so few equispaced pixels
RMAX = 32                                          # modes kept per basis
LEVELS = C.LEVELS


def leg(x, d=D):
    """Orthonormal Legendre polynomials on [0, 1] at points x: (len(x), d + 1)."""
    return np.polynomial.legendre.legvander(2*np.asarray(x, np.float64)-1, d)*np.sqrt(2*np.arange(d+1)+1)[None]


def pix(m): return (np.arange(m)+.5)/m


def fit1d(m, d):
    """Least-squares map from m pixel values to Legendre coefficients of degree d, zero-padded to degree D: (D + 1, m)."""
    out = np.zeros((D+1, m)); out[:d+1] = np.linalg.pinv(leg(pix(m), d)); return out


def normalize(P):
    """As nonlinear/model.py normalize: per-leaf mean and standard deviation over the pixels."""
    P = np.asarray(P, np.float64); a = P.mean((1, 2)); s = P.std((1, 2))+1e-12
    return (P-a[:, None, None])/s[:, None, None], a, s


def train_split(l):
    """Training leaves of level l as the decoder saw them: (memory-mapped patches, loss weight, is-validation-case)."""
    P = np.load(f'{C.HERE}/data/train_L{l}.npy', mmap_mode='r'); r = np.load(f'{C.HERE}/data/rel_L{l}.npy'); s = np.load(f'{C.HERE}/data/src_L{l}.npy')
    return P, np.clip(r, .05, 1).astype(np.float64), np.isin(s, C.val_file_ids())
