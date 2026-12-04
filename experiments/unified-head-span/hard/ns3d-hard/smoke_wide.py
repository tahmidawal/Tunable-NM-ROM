"""Local smoke (tiny mesh): wide enumeration, explicit-id operator builder, chunked compression against
compress.truncated_basis. Not a result; run with jaxrun."""
import numpy as np
import pipeline as P
from pipeline import jax, jnp, SR, F
import compress as CP
import hard_span_wide as W

n, r = 16, 6
rng = np.random.default_rng(0)
geom = F.geometry(n)
raw = rng.normal(size=(r, 3, n, n, n))
wide_geom = (geom[0], geom[1], jnp.asarray(P.H.keep_mask(n)) & (geom[1] > 0))   # Leray, content up to |k_i| < n/2
fields = np.array(jax.vmap(lambda u: F.ifft(F.project(F.fft(u), wide_geom)))(jnp.asarray(raw)))
G, _ = np.linalg.qr(fields.reshape(r, -1).T)
kold = int(np.ceil(n / 3)) - 1
full_old = ((2 * kold + 1) ** 3 - 1) // 2 * 4
ids_old, lam_old = SR.test_mode_ids(n, full_old)
chk, lam_chk = W.wide_ids(n, kold)
assert chk == ids_old and np.array_equal(lam_chk, lam_old)
ids, lam = W.wide_ids(n, n // 2 - 1)
A, Dd = W.tested_bank(G, n, ids)
cap = np.cumsum(A ** 2, axis=0)
Ao, _ = W.tested_bank(G, n, ids_old)
print('tests old/wide', len(ids_old), len(ids), 'capture old min', (Ao ** 2).sum(0).min(), 'wide min', cap[-1].min())
m, basis = W.rule_count(cap, 0.98); print('M_rule', m, basis)
T, checks = W.build_ops_ids(G, n, ids[:m], lam[:m], A[:m], Dd[:, :m]); print(checks)
sv = np.linspace(1, 0.05, r)
for tol in (1e-13, 1e-3, 1e-1):
    ref, kref = CP.truncated_basis(jnp.asarray(A[:m]), jnp.asarray(T), jnp.asarray(lam[:m]), jnp.asarray(Dd[:, :m]), sv, tol)
    new, knew, diag = W.chunked_compress(A[:m], T, lam[:m], Dd[:, :m], sv, tol, chunk=97)
    multi, _, _ = W.chunked_compress(A[:m], T, lam[:m], Dd[:, :m], sv, [tol, 1e-13], chunk=97); assert multi[tol][1] == knew
    res = []
    for _ in range(5):
        a, p, d = rng.normal(size=r), rng.normal(size=r), rng.normal(size=3) * 0.01
        def resid(o, nu=0.003, dt=0.01):
            mid = 0.5 * (a + p)
            return np.asarray(o['A'] @ (a - p) - 0.5 * dt * jnp.einsum('msk,s,k->m', o['sym'], mid, mid) + dt * nu * (o['lamA'] @ mid)
                              - jnp.einsum('dmr,r,d->m', o['Dd'], mid, d))
        res.append(abs(np.linalg.norm(resid(ref)) - np.linalg.norm(resid(new))) / np.linalg.norm(resid(ref)))
    print(f'tol {tol:g}: rows ref {kref} new {knew} max residual-norm gap {max(res):.2e}', diag['basis_orthonormality'], diag['stage1_kept'], diag['stage2_kept'])
    assert kref == knew and max(res) < 1e-9
print('SMOKE_OK')
