"""The pseudo-spectral reference scheme of bench/ns_spectral.py (vorticity form, 2/3 dealiasing, exact viscous factor, RK4) with the
viscosity as a run-time argument (one compilation per grid for the whole training family) and outputs at arbitrary times.
`check_against_release` compares it with bench/ns_spectral.py itself."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import nscommon as C
from bench import ns_spectral as NR

_RUN = {}


def _make(N):
    kx, ky = map(jnp.asarray, NR.wavenumbers(N)); k2 = kx**2+ky**2; ik2 = jnp.where(k2 > 0, 1./jnp.where(k2 > 0, k2, 1.), 0.)
    cut = (jnp.abs(kx) <= 2*np.pi*(N//3)) & (jnp.abs(ky) <= 2*np.pi*(N//3))

    @jax.jit
    def run(w, n, nu, dt):
        E = jnp.exp(-nu*k2*dt/2); E2 = E*E
        def nl(w):
            psi = w*ik2; u = jnp.fft.irfft2(1j*ky*psi, (N, N)); v = jnp.fft.irfft2(-1j*kx*psi, (N, N))
            wx = jnp.fft.irfft2(1j*kx*w, (N, N)); wy = jnp.fft.irfft2(1j*ky*w, (N, N))
            return -(cut*jnp.fft.rfft2(u*wx+v*wy))
        def step(i, w):
            k1 = nl(w); k2_ = nl(E*(w+.5*dt*k1)); k3 = nl(E*w+.5*dt*k2_); k4 = nl(E2*w+dt*E*k3)
            return E2*w+dt/6*(E2*k1+2*E*(k2_+k3)+k4)
        return jax.lax.fori_loop(0, n, step, w)

    @jax.jit
    def vel(w, shift):
        """(N, N, 2) velocity at the points (i + shift)/N."""
        ph = jnp.exp(1j*(kx+ky)*shift/N); psi = w*ik2*ph; psi = psi.at[N//2].set(0.).at[:, N//2].set(0.)
        return jnp.stack([jnp.fft.irfft2(1j*ky*psi, (N, N)), jnp.fft.irfft2(-1j*kx*psi, (N, N))], -1)
    return run, vel


def get(N):
    if N not in _RUN: _RUN[N] = _make(N)
    return _RUN[N]


def solve(vort0, nu, N, times, cfl=.5, umax=1.2):
    """vort0(X, Y) on the node grid -> list of rfft2 vorticity coefficients at `times` (times[0] must be 0). Same step rule as the release."""
    x = np.arange(N)/N; X, Y = np.meshgrid(x, x, indexing='ij'); w = jnp.fft.rfft2(jnp.asarray(vort0(X, Y))); run, _ = get(N); out = [w]; t = 0.
    for tn in times[1:]:
        n = int(np.ceil((tn-t)/(cfl/(N*umax)))); w = run(w, n, nu, (tn-t)/n); out.append(w); t = tn
    return out


def velocity(w, N, shift=.5):
    return get(N)[1](w, shift)


def pressure(uv):
    """Incompressible pressure (zero mean) from a periodic velocity field on an n^2 grid: Lap p = -(u_x^2 + 2 u_y v_x + v_y^2)."""
    n = uv.shape[0]; kx, ky = NR.wavenumbers(n); k2 = kx**2+ky**2; d = lambda f, k: np.fft.irfft2(1j*k*np.fft.rfft2(f), (n, n)); u, v = uv[..., 0], uv[..., 1]
    rhs = -(d(u, kx)**2+2*d(u, ky)*d(v, kx)+d(v, ky)**2)
    return np.fft.irfft2(-np.fft.rfft2(rhs)*np.where(k2 > 0, 1./np.where(k2 > 0, k2, 1.), 0.), (n, n))
