"""The adaptive loop: project the initial field, then alternate explicit steps and tree updates.

Refinement uses only the numerical solution. On each leaf the size of the highest-degree modes
measures how badly the polynomial is resolving the field there. Large -> split the leaf (children
get the parent's polynomial exactly, so the field is unchanged). Small on all siblings -> merge
them (L2 projection). A buffer of neighbours is refined ahead of moving features and the tree is
kept 2:1 balanced.
"""
import time
import numpy as np
import jax, jax.numpy as jnp
from . import tree as T, dg


class Solver:
    def __init__(self, d, p, nu, flux, speed, maxspeed, ncomp=1, periodic=False, lmax=6, lmin=2, tol=1e-2, coarsen=None,
                 buffer=1, regrid_every=16, cfl=.7, wexp=1., pivot=3, sense=None, max_leaves=10**7, penalty=1., G=None, source=None, scale=None,
                 roots=None, lengths=None, bc=None, mask=None, keep_fine=None, extra_rate=0., monitor=None):
        self.d, self.p, self.nu, self.ncomp, self.periodic = d, p, nu, ncomp, periodic
        self.lmax, self.lmin, self.tol, self.buffer, self.regrid_every = lmax, lmin, tol, buffer, regrid_every
        self.coarsen = .8*2.**-(p+wexp) if coarsen is None else coarsen
        self.cfl, self.penalty, self.wexp, self.pivot, self.max_leaves, self.maxspeed = cfl, penalty, wexp, pivot, max_leaves, maxspeed
        self.sense = list(range(ncomp)) if sense is None else sense; self.scale = scale
        self.roots, self.lengths, self.bc, self.mask, self.keep_fine, self.extra_rate, self.monitor = roots, lengths, bc, mask, keep_fine, extra_rate, monitor
        self.ref = dg.Ref(p, G); self.rhs, self.advance = dg.make_rhs(self.ref, d, ncomp, flux, speed, nu, penalty, source, bc)
        self.shapes = set()

    # ------------------------------------------------------------------ tree updates
    def flags(self, lev, C):
        top, umax = dg.sensor(self.ref, self.d, C, len(lev)); scale = np.maximum(umax if self.scale is None else np.asarray(self.scale), 1e-300)
        ind = (top[:, self.sense]/scale[None, self.sense]).max(1)*2.**(-(lev-self.pivot)*self.wexp)
        refine = ((ind > self.tol) & (lev < self.lmax)) | (lev < self.lmin)
        return refine, (ind < self.coarsen*self.tol) & (lev > self.lmin), umax

    def mesh(self, lev, idx):
        return dg.Mesh(self.ref, lev, idx, self.d, self.periodic, self.roots, self.lengths, self.bc, self.mask, self.ncomp)

    def adapt(self, lev, idx, C):
        refine, coarsen, umax = self.flags(lev, C)
        if self.keep_fine is not None:                                # leaves the user wants at the deepest level (e.g. on a solid's surface)
            fine = self.keep_fine(lev, idx); refine = refine | (fine & (lev < self.lmax)); coarsen = coarsen & ~fine
        refine = T.neighbours(lev, idx, refine, self.buffer, self.lmax, self.periodic, self.roots)
        if len(lev)+refine.sum()*(2**self.d-1) > self.max_leaves: refine[:] = False
        if not refine.any() and not coarsen.any(): return lev, idx, C, False, umax
        nl, ni, kind, src = T.regrid(lev, idx, refine, coarsen, self.periodic, self.roots)
        if len(nl) == len(lev) and (kind == 0).all(): return lev, idx, C, False, umax
        return nl, ni, dg.transfer(self.ref, self.d, C, kind, src, ni), True, umax

    def initial(self, fn):
        lev, idx = T.uniform(self.lmin, self.d, self.roots)
        for _ in range(self.lmax-self.lmin+3):
            C = dg.project(self.ref, self.d, lev, idx, fn, self.ncomp, self.roots, self.lengths)
            lev2, idx2, _, changed, _ = self.adapt(lev, idx, C)
            if not changed: break
            lev, idx = lev2, idx2
        return lev, idx, dg.project(self.ref, self.d, lev, idx, fn, self.ncomp, self.roots, self.lengths)

    def timestep(self, mesh, umax):
        """Explicit limit from the measured largest eigenvalues of the two operators (see tests/test_dg.py):
        advection ~ 1.2 (p+1)^2 * (sum of wave speeds) / h, diffusion ~ 2.1 nu d (p+1)^4 / h^2; RK4 is stable up to about 2.78."""
        P2 = (self.p+1)**2; h = mesh.hmin
        lam = 1.2*P2*max(self.maxspeed(umax), 1e-12)/h+2.1*self.nu*self.d*P2*P2/h**2*max(self.penalty, .5)**.5
        return self.cfl*2.78/(lam+self.extra_rate)

    # ------------------------------------------------------------------ time marching
    def run(self, fn, outputs, log=None, adapt=True, state=None):
        t0 = time.perf_counter(); d = self.d
        lev, idx, C = self.initial(fn) if state is None else state
        t_init = time.perf_counter()-t0; saved = {0.: (lev.copy(), idx.copy(), C.copy())}
        t = 0.; steps = 0; regrids = 0; t_regrid = 0.; hist = []; compiles = 0
        mesh = self.mesh(lev, idx); U = jnp.zeros((mesh.Lp,)+C.shape[1:]).at[:len(lev)].set(jnp.asarray(C))
        umax = dg.sensor(self.ref, d, C, len(lev))[1]
        for t_out in sorted(outputs):
            while t < t_out-1e-13:
                dt = self.timestep(mesh, umax); n = int(np.ceil((t_out-t)/dt-1e-9))
                if n <= self.regrid_every: dt = (t_out-t)/n
                else: n = self.regrid_every
                if mesh.shape_key not in self.shapes: self.shapes.add(mesh.shape_key); compiles += 1
                U = self.advance(U, mesh.invh, mesh.geo, mesh.chi, dt, n); t += dt*n; steps += n
                hist.append((t, len(lev), dt))
                a = time.perf_counter(); C = np.asarray(U)[:len(lev)]
                if not np.isfinite(C).all(): raise FloatingPointError(f'non-finite solution at t={t}')
                if self.monitor is not None: self.monitor(t, lev, idx, C, mesh)
                if adapt:
                    lev, idx, C, changed, umax = self.adapt(lev, idx, C)
                    if changed:
                        mesh = self.mesh(lev, idx); U = jnp.zeros((mesh.Lp,)+C.shape[1:]).at[:len(lev)].set(jnp.asarray(C)); regrids += 1
                else: umax = dg.sensor(self.ref, d, C, len(lev))[1]
                t_regrid += time.perf_counter()-a
                if log and len(hist) % 50 == 0: print(log, 't', round(t, 4), 'leaves', len(lev), 'dt', dt, 'steps', steps, round(time.perf_counter()-t0, 1), flush=True)
            t = t_out; saved[t_out] = (lev.copy(), idx.copy(), np.asarray(U)[:len(lev)].copy())
        wall = time.perf_counter()-t0; nl = np.asarray([h[1] for h in hist]); per = self.ncomp*(self.p+1)**d
        info = dict(wall_seconds=wall, init_seconds=t_init, regrid_seconds=t_regrid, steps=steps, tree_changes=regrids, new_shapes=compiles,
                    mean_leaves=float(nl.mean()), max_leaves=int(nl.max()), mean_unknowns=float(nl.mean()*per), max_unknowns=int(nl.max()*per),
                    unknowns_per_leaf=per, dt_min=float(min(h[2] for h in hist)), dt_max=float(max(h[2] for h in hist)))
        return saved, info


def burgers(d, p, nu, **kw):
    """u_t + u * (sum of first derivatives) = nu Lap u, written as u_t + div(u^2/2 * ones) = nu Lap u."""
    flux = lambda u: jnp.stack([.5*u*u]*d); speed = lambda u, k: jnp.abs(u[:, 0])
    return Solver(d, p, nu, flux, speed, lambda umax: d*float(umax[0]), ncomp=1, **kw)


def weakly_compressible(d, p, nu, c, eta=None, **kw):
    """Navier-Stokes in the weakly compressible (artificial sound speed) form, explicit and local:

        r_t + div(m) = nu Lap r,      m_t + div(m m / r) + c^2 grad r = nu Lap m - (chi / eta) m,      velocity = m / r.

    r is a density-like variable that stays within O(Mach^2) of 1; c is an artificial sound speed. As
    c grows (Mach = U/c -> 0) the velocity tends to the incompressible solution, with an error of order
    Mach^2, and the time step shrinks like 1/c. No global pressure solve is needed.
    A solid body is imposed by penalization: chi = 1 inside the body, and the last term drives the momentum
    to zero there within a time eta. The force on the body is the integral of (chi/eta) m. With `eta` set, the
    `mask` callable returns two fields: [chi, sigma]; sigma is a sponge rate that relaxes r towards 1 (used
    near an outflow to absorb the artificial sound waves; zero elsewhere).
    Unknowns per point: [r, m_1 .. m_d]."""
    c2 = c*c

    def flux(q):
        r = jnp.where(q[:, 0] > 1e-8, q[:, 0], 1.); F = []
        for k in range(d):
            uk = q[:, 1+k]/r
            F.append(jnp.stack([q[:, 1+k]]+[q[:, 1+j]*uk+(c2*q[:, 0] if j == k else 0.) for j in range(d)], 1))
        return jnp.stack(F)

    speed = lambda q, k: jnp.abs(q[:, 1+k]/jnp.where(q[:, 0] > 1e-8, q[:, 0], 1.))+c
    source = None
    if eta is not None:
        ref = dg.Ref(p, kw.get('G')); Bt = jnp.asarray(ref.Bt)
        def source(U, u, chi):                                          # chi[:, 0]: solid indicator; chi[:, 1]: sponge rate pulling r back to 1
            s = jnp.concatenate([-(chi[:, 1:2])*(u[:, :1]-1.), -(chi[:, :1]/eta)*u[:, 1:]], 1)
            return dg.apply(s, [Bt]*d)
        kw['extra_rate'] = 1./eta
    kw.setdefault('sense', list(range(1, 1+d))); kw.setdefault('periodic', True)
    return Solver(d, p, nu, flux, speed, lambda umax: float(sum(umax[1:1+d]))+d*c, ncomp=1+d, source=source, **kw)
