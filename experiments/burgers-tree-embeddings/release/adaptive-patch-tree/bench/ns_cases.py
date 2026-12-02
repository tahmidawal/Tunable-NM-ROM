"""Navier-Stokes benchmark v1 (2D, incompressible, periodic unit square): double shear layers.

u = tanh(rho * (y - 1/4)) for y <= 1/2, tanh(rho * (3/4 - y)) above;  v = delta * sin(2 pi x).
Two thin layers of vorticity roll up into vortices joined by thin filaments. End time 1.2, outputs
every 0.3. `rho` sets the initial layer thickness (1/rho), `nu` the viscosity (Reynolds number 1/nu).
"""
import numpy as np

VERSION = 'ns-v1'
OUTPUTS = [.3, .6, .9, 1.2]
CASES = [
    dict(case='nsA_thick', rho=30., delta=.05, nu=5e-4),
    dict(case='nsB_thin', rho=80., delta=.05, nu=1e-4),
]


def velocity(x, y, c, xp=np):
    u = xp.where(y <= .5, xp.tanh(c['rho']*(y-.25)), xp.tanh(c['rho']*(.75-y)))
    return u, c['delta']*xp.sin(2*np.pi*x)+0*y


def vorticity(x, y, c, xp=np):
    """omega = v_x - u_y."""
    s = xp.where(y <= .5, c['rho']/xp.cosh(c['rho']*(y-.25))**2, -c['rho']/xp.cosh(c['rho']*(.75-y))**2)
    return 2*np.pi*c['delta']*xp.cos(2*np.pi*x)-s
