"""CC / UB, copied and adapted from jcp-speed3d/fomcore.py.

The coefficient-dependent Jacobian is nonsymmetric. Its right
preconditioner inverts the diffusion part by orthonormal DST-I.
"""
import numpy as np
import jax
import jax.numpy as jnp


def _pad(u):
    return jnp.pad(u, 1)


def adv_upwind(u, L):
    d = u.ndim
    p = _pad(u)
    if d == 2:          # engines.spatial, verbatim arithmetic
        c, xm, xp, ym, yp = p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
        return c * L * (jnp.where(c > 0, c - xm, xp - c) + jnp.where(c > 0, c - ym, yp - c))
    dx = 1.0 / L        # b3d_common.upwind_adv_field_3d, verbatim arithmetic
    c = p[1:-1, 1:-1, 1:-1]
    pos = c > 0
    ux = jnp.where(pos, (c - p[:-2, 1:-1, 1:-1]) / dx, (p[2:, 1:-1, 1:-1] - c) / dx)
    uy = jnp.where(pos, (c - p[1:-1, :-2, 1:-1]) / dx, (p[1:-1, 2:, 1:-1] - c) / dx)
    uz = jnp.where(pos, (c - p[1:-1, 1:-1, :-2]) / dx, (p[1:-1, 1:-1, 2:] - c) / dx)
    return c * (ux + uy + uz)


def adv_central(u, L):
    d = u.ndim
    p = _pad(u)
    if d == 2:
        c = p[1:-1, 1:-1]
        s = (p[2:, 1:-1] - p[:-2, 1:-1]) + (p[1:-1, 2:] - p[1:-1, :-2])
    else:
        c = p[1:-1, 1:-1, 1:-1]
        s = ((p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) + (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1])
             + (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]))
    return c * s * (L / 2.0)


def lap(u, L):
    d = u.ndim
    p = _pad(u)
    if d == 2:          # engines.spatial
        c, xm, xp, ym, yp = p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
        return L ** 2 * (xm + xp + ym + yp - 4 * c)
    dx = 1.0 / L        # b3d_common.lap_3d (zscale = 1)
    c = p[1:-1, 1:-1, 1:-1]
    lxy = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1] + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1] - 4.0 * c)
    lz = (p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2] - 2.0 * c)
    return (lxy + 1.0 * lz) / dx ** 2


def dst(x):
    # jcp-combined/vendor/quad3d/.../common.dst_axis, all dimensions.
    for axis in range(x.ndim):
        u = jnp.moveaxis(x, axis, -1)
        ni = u.shape[-1]
        z = jnp.zeros(u.shape[:-1] + (1,), dtype=u.dtype)
        odd = jnp.concatenate((z, u, z, -u[..., ::-1]), -1)
        out = -jnp.fft.rfft(odd, axis=-1).imag[..., 1:ni + 1] / jnp.sqrt(2.0 * (ni + 1))
        x = jnp.moveaxis(out, -1, axis)
    return x


def krylov(A, b, M, tol, limit):
    """Right-preconditioned BiCGStab. Count the last partial iteration."""
    dot = jnp.vdot
    target = tol**2*dot(b,b)

    def advance(state):
        x, r, p, v, alpha, omega, rho, it = state
        rhonew = dot(b,r)
        p = r + (rhonew/rho)*(alpha/omega)*(p-omega*v)
        y = M(p)
        v = A(y)
        alpha = rhonew/dot(b,v)
        s = r-alpha*v
        x += alpha*y

        def finish():
            z = M(s)
            t = A(z)
            a = dot(t,s)/dot(t,t)
            return x+a*z, s-a*t, a

        x, r, omega = jax.lax.cond(dot(s,s) <= target, lambda:(x,s,omega), finish)
        return x,r,p,v,alpha,omega,rhonew,it+1

    z = jnp.zeros_like(b)
    state = z,b,z,z,1.,1.,1.,jnp.int32(0)
    x,r,*_,it = jax.lax.while_loop(
        lambda s: (dot(s[1],s[1]) > target) & (s[-1] < limit), advance, state)
    return x,it,dot(r,r) <= target


def build(d, L, kind, steps, ntol=1e-8, ltol=1e-7):
    start = 4 if kind == 'CC' else 0
    count = steps+start//2
    stride = 2*steps//5
    assert steps % 5 == 0
    adv = adv_central if start else adv_upwind
    k = jnp.arange(1,L,dtype=jnp.float64)
    l = 4*L**2*jnp.sin(jnp.pi*k/(2*L))**2
    lam = sum(l.reshape((L-1,)+(1,)*i) for i in range(d))

    @jax.jit
    def run(initial, nu, spectrum):
        u = initial[(slice(1,-1),)*d]
        out = jnp.zeros((6,)+u.shape).at[0].set(u)

        def F(x):
            return adv(x,L)-nu*lap(x,L)

        def step(state, i):
            old, fields = state
            units = jnp.where(i < start, i+1, 2*(i+1)-start)
            dt = (.25/steps)*jnp.where(i < start, .5, 1.)
            theta = jnp.where(i < start, 1., .5 if start else 1.)
            explicit = dt*(1-theta)*F(old)
            scale = jnp.linalg.norm(old)

            def residual(x):
                return x-old+theta*dt*F(x)+explicit

            def M(x):
                return dst(dst(x)/(1+theta*dt*nu*spectrum))

            def newton(s):
                x, r, nr, it, ok = s
                A = lambda v: jax.jvp(residual, (x,), (v,))[1]
                dx, ct, done = krylov(A, -r, M, ltol, 200 if d == 2 else 2000)
                x = x+dx
                return x, residual(x), nr+1, it+ct, ok & done

            init = (old, residual(old), jnp.int32(0), jnp.int32(0), True)
            x, r, nr, it, ok = jax.lax.while_loop(
                lambda s: (s[2] < 20) & (jnp.linalg.norm(s[1]) > ntol*scale), newton, init)
            fields = jax.lax.cond(units % stride == 0, lambda f:f.at[units//stride].set(x),
                                  lambda f:f, fields)
            return (x,fields), (nr,it,jnp.linalg.norm(r)/scale,ok)

        (_,out), (nr,it,res,ok) = jax.lax.scan(step,(u,out),jnp.arange(count))
        return jnp.pad(out,[(0,0)]+[(1,1)]*d), dict(newton=nr,bicgstab=it,residual=res,linear_ok=ok)
    return lambda u,nu:run(u,nu,lam)


def validate(d):
    """Compare both complete histories with the original JAX Krylov path."""
    import fomcore
    if d == 2:
        import engines
        fomcore.E2 = engines
    n = 16
    x = np.arange(n+1)/n
    u = jnp.asarray(np.prod(np.sin(np.pi*np.array(np.meshgrid(*([x]*d), indexing='ij'))),axis=0))
    results = {}
    for name,adv,scheme in [('CC','central','cnr'), ('UB','upwind','be')]:
        native = fomcore.make_solver(d,n,adv)
        v = native(u[(slice(1,-1),)*d],.05,.025,scheme,1e-8,1e-7)['out']
        fields, info = build(d,n,name,10)(u,.05)
        ours = fields[(slice(None),)+(slice(1,-1),)*d].reshape(v.shape)
        err = float(jnp.linalg.norm(v-ours)/jnp.linalg.norm(v))
        assert err < 1e-6 and bool(info['linear_ok'].all()) and float(info['residual'].max()) <= 1e-8
        results[name] = err
    return results
