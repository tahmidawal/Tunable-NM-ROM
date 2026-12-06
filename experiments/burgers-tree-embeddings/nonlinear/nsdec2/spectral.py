"""Periodic Fourier weak vorticity action used only as a leaf quadrature rule.

No grid field is time-integrated here. The returned rate is tested against each
leaf's polynomial/POD/tangent directions. Orthogonal Fourier differentiation
makes the advective action skew in the discrete inner product; diffusion is
negative semidefinite. An optional Fourier filter is applied symmetrically.
"""
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)


def operators(n, nu, dealias=True):
    kx=2*np.pi*np.fft.fftfreq(n,1/n)[:,None]
    ky=2*np.pi*np.fft.rfftfreq(n,1/n)[None,:]
    k2=jnp.asarray(kx*kx+ky*ky)
    cut=jnp.asarray((np.abs(kx)<=2*np.pi*(n//3))&(np.abs(ky)<=2*np.pi*(n//3))) if dealias else jnp.ones_like(k2)
    # The first derivative of a real Nyquist mode is zero on the nodes, but
    # its Laplacian is not. Keep its physical squared wavenumber in diffusion.
    kx[n//2]=0.
    ky[:,n//2]=0.
    kx,ky=map(jnp.asarray,(kx,ky))
    inv=jnp.where(k2>0,1/jnp.maximum(k2,1.),0.)
    def ir(w): return jnp.fft.irfft2(w,(n,n))
    def velocity(w):
        wh=jnp.fft.rfft2(w)
        return ir(1j*ky*inv*wh),ir(-1j*kx*inv*wh)
    def rate(w):
        wh=jnp.fft.rfft2(w)
        wf=wh*cut
        vorticity=ir(wf)
        u,v=ir(1j*ky*inv*wf),ir(-1j*kx*inv*wf)
        wx,wy=ir(1j*kx*wf),ir(1j*ky*wf)
        adv=.5*(jnp.fft.rfft2(u*wx+v*wy)+1j*kx*jnp.fft.rfft2(u*vorticity)+1j*ky*jnp.fft.rfft2(v*vorticity))
        return ir(-(cut*adv)-nu*k2*wh)
    return jax.jit(rate),jax.jit(velocity)
