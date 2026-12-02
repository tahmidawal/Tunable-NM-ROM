"""Exact row compression of the prepared NS weak operators.

The prepared step residual (shift_rom.make_frozen_step) is
    r = Apre (a - prev) - 0.5 dt sym[mid] mid + dt lamApre mid - (Ddpre mid) delta
and its Jacobian is built from the same blocks. Every residual and Jacobian column therefore lies in
range(B), B = [Apre | lamApre | sym[:, i, j] (i <= j) | Ddpre_d (d = 1..3)]. With Q an orthonormal basis
of range(B), ||Q^T r|| = ||r|| and (Q^T J)^T (Q^T r) = J^T r for every state, so the LM iterates are
unchanged (up to round-off) while the row count drops from M to rank(B) <= 2r + r(r+1)/2 + 3r.
Q is computed once per query (it depends on the viscosity through the row preconditioner).
"""
import jax
import jax.numpy as jnp


@jax.jit
def basis_blocks(Apre, sym, lamApre, Ddpre):
    M, r = Apre.shape
    iu = jnp.triu_indices(r)
    tens = sym[:, iu[0], iu[1]]                       # (M, r(r+1)/2)
    dd = jnp.transpose(Ddpre, (1, 0, 2)).reshape(M, -1)  # (M, 3r)
    return jnp.concatenate((Apre, lamApre, tens, dd), axis=1)


def compress(ops, rel_tol=1e-13):
    """Return compressed ops (same tuple layout) and the retained rank."""
    Apre, sym, jconst, lamApre, Ddpre = ops
    B = basis_blocks(Apre, sym, lamApre, Ddpre)
    # orthonormal basis of range(B) via eigen-decomposition of the small Gram (cols << M)
    scale = jnp.maximum(jnp.linalg.norm(B, axis=0), 1e-300)
    Bs = B / scale
    U, s, _ = jnp.linalg.svd(Bs, full_matrices=False)
    keep = int(jnp.sum(s > rel_tol * s[0]))
    Q = U[:, :keep]
    c = lambda X: jnp.tensordot(Q.T, X, axes=(1, 0))
    out = (c(Apre), c(sym), c(jconst), c(lamApre), jnp.transpose(c(jnp.transpose(Ddpre, (1, 0, 2))), (1, 0, 2)))
    return out, keep
