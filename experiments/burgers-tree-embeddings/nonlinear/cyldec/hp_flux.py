"""Degree-aware weak DG action, copied from released atree/dg.py.

Only change: auxiliary LDG gradients are projected into each leaf's actual
polynomial order before their divergence is formed. Full weak loads are
returned for subsequent low/tangent projection and adaptation diagnostics.
"""
import common
import numpy as np
import jax,jax.numpy as jnp
from atree.dg import apply

def make_rhs(ref, d, ncomp, flux, speed, nu, penalty=1., source=None, bc=None):
    """Build rhs(U, invh, geo, chi) for dU/dt. flux(u) -> (d, ncomp, ...) ; speed(u, k) -> (...) largest wave speed along axis k.
    source(U, u, chi) -> extra right-hand side in coefficient space (u: values at the volume Gauss points)."""
    B, Bt, Dt = map(jnp.asarray, (ref.B, ref.Bt, ref.Dt)); e = jnp.asarray(ref.e); Tf = jnp.asarray(ref.T); Tt = jnp.asarray(ref.Tt)
    tr = {2: 'ncb,ngb->ncg', 3: 'ncab,nga,nhb->ncgh'}[d]; lf = {2: 'ncg,nbg->ncb', 3: 'ncgh,nag,nbh->ncab'}[d]
    dm = {(k, si): jnp.asarray(np.ones(ncomp, np.int32) if bc is None or (k, si) not in bc else np.asarray(bc[(k, si)][0]).astype(np.int32)).reshape((1, ncomp)+(1,)*(d-1)) for k in range(d) for si in (0, 1)}

    def trace(Uk, cells, side, codes):
        A = jnp.tensordot(Uk[cells], e[side], axes=[[2], [0]])
        return jnp.einsum(tr, A, *[Tf[codes[:, j]] for j in range(d-1)])

    def lift(Fq, side, codes):
        A = jnp.einsum(lf, Fq, *[Tt[codes[:, j]] for j in range(d-1)])
        return A[:, :, None]*e[side].reshape((1, 1, -1)+(1,)*(d-1))

    def bc_(x): return x.reshape(x.shape+(1,)*(d+1))                    # per-cell scalar against (ncomp, P..)
    def bl(x): return x.reshape(x.shape+(1,)*(d+1))                     # per-face scalar against lifted (ncomp, P..)
    def bq(x): return x.reshape(x.shape+(1,)*(d))                       # per-face scalar against (ncomp, G..)

    def rhs(U, invh, geo, chi, active):
        u = apply(U, [B]*d); F = flux(u); R = jnp.zeros_like(U)
        for k in range(d):
            g = geo[k]; ih = bc_(invh[:, k]); mats = [Bt]*d; mats[k] = Dt; R = R+ih*apply(F[k], mats)
            Uk = jnp.moveaxis(U, 2+k, 2)
            uM = trace(Uk, g['m'], 1, g['cm']); uP = trace(Uk, g['p'], 0, g['cp'])
            a = jnp.maximum(speed(uM, k), speed(uP, k))[:, None]
            Fh = .5*(flux(uM)[k]+flux(uP)[k])-.5*a*(uP-uM)
            Rk = jnp.zeros_like(Uk).at[g['m']].add(-bl(g['sm'])*lift(Fh, 1, g['cm'])).at[g['p']].add(bl(g['sp'])*lift(Fh, 0, g['cp']))
            # domain boundary: fields with a prescribed value g use the mirrored state 2g - u outside, the others copy the inside
            zh = jnp.zeros((g['hi'].shape[0], d-1), dtype=jnp.int32); zl = jnp.zeros((g['lo'].shape[0], d-1), dtype=jnp.int32)
            uh = trace(Uk, g['hi'], 1, zh); ul = trace(Uk, g['lo'], 0, zl); dh, dl = dm[(k, 1)], dm[(k, 0)]
            eh = jnp.where(dh == 1, 2*g['ghi']-uh, jnp.where(dh == 2, g['ghi'], uh)); el = jnp.where(dl == 1, 2*g['glo']-ul, jnp.where(dl == 2, g['glo'], ul))
            Fhi = .5*(flux(uh)[k]+flux(eh)[k])-.5*jnp.maximum(speed(uh, k), speed(eh, k))[:, None]*(eh-uh)
            Flo = .5*(flux(el)[k]+flux(ul)[k])-.5*jnp.maximum(speed(ul, k), speed(el, k))[:, None]*(ul-el)
            Rk = Rk.at[g['hi']].add(-bl(g['shi'])*lift(Fhi, 1, zh)).at[g['lo']].add(bl(g['slo'])*lift(Flo, 0, zl))
            if nu > 0:
                # gradient along k (LDG, value taken from the low side; boundary value where prescribed)
                Qk = -ih*jnp.moveaxis(apply(u, mats), 2+k, 2)
                Qk = Qk.at[g['m']].add(bl(g['sm'])*lift(uM, 1, g['cm'])).at[g['p']].add(-bl(g['sp'])*lift(uM, 0, g['cp']))
                Qk = Qk.at[g['hi']].add(bl(g['shi'])*lift(jnp.where(dh > 0, g['ghi'], uh), 1, zh)).at[g['lo']].add(-bl(g['slo'])*lift(jnp.where(dl > 0, g['glo'], ul), 0, zl))
                Qk = Qk*jnp.moveaxis(active, 2+k, 2)
                q = apply(jnp.moveaxis(Qk, 2, 2+k), [B]*d)
                R = R-nu*ih*apply(q, mats)
                qP = trace(Qk, g['p'], 0, g['cp']); qh = qP+penalty*bq(g['tau'])*(uP-uM)
                Rk = Rk.at[g['m']].add(nu*bl(g['sm'])*lift(qh, 1, g['cm'])).at[g['p']].add(-nu*bl(g['sp'])*lift(qh, 0, g['cp']))
                qhi = jnp.where(dh > 0, trace(Qk, g['hi'], 1, zh)-penalty*bq(g['shi'])*(uh-g['ghi']), 0.)        # zero normal gradient where no value is prescribed
                qlo = jnp.where(dl > 0, trace(Qk, g['lo'], 0, zl)+penalty*bq(g['slo'])*(ul-g['glo']), 0.)
                Rk = Rk.at[g['hi']].add(nu*bl(g['shi'])*lift(qhi, 1, zh)).at[g['lo']].add(-nu*bl(g['slo'])*lift(qlo, 0, zl))
            R = R+jnp.moveaxis(Rk, 2, 2+k)
        if source is not None: R = R+source(U, u, chi)
        return R

    return jax.jit(rhs)
