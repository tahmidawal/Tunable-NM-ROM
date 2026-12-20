"""Fully resolved 2x2v flows, with phase-space axes x,y,u,v."""
from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as j
import numpy as np

T = 3.2
SEEDS = dict(train=2026121701, test=2026121702)


def cases(split):
    return np.random.default_rng(SEEDS[split]).uniform([.025, .45], [.075, .55], (8, 2))


def axes(n):
    t = j.arange(n, dtype=j.float64) / n
    return 2*j.pi*t, 12*t-6


def initial(n, a):
    z, v = axes(n)
    g = j.exp(-v**2/2)
    return ((1 + a*(j.cos(z)[:, None]+j.cos(z)))[:, :, None, None]
            * (g[:, None]*g/(2*j.pi)))


def frequencies(n):
    return j.fft.fftfreq(n, d=1/n).at[n//2].set(0.)


def field(f, k):
    n = len(f)
    rho = j.sum(f, axis=(2, 3))*(12/n)**2
    h = frequencies(n)
    # Full Laplace symbol, zero gradient on unpaired Nyquist components.
    l = j.fft.fftfreq(n, d=1/n)**2
    c = 1j*j.fft.fft2(rho)/(k*(l[:, None]+l).at[0, 0].set(1.))
    return rho, j.fft.ifft2(c*h[:, None]).real, j.fft.ifft2(c*h).real


def drift(f, phase):
    return j.fft.ifft2(j.fft.fft2(f, axes=(0, 1))*phase, axes=(0, 1)).real


