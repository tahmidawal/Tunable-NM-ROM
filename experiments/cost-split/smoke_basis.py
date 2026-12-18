"""Tiny GB10 check for the shared constructor and indexing across blocks."""
import jax
import jax.numpy as j
import numpy as np
from basis_build import score_rows
from burgers import Panel

print(jax.devices(),jax.config.x64_enabled,jax.config.jax_default_matmul_precision)
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
for d,L,N in [(2,64,16),(3,16,8)]:
    panel = object.__new__(Panel)
    panel.d,panel.p,panel.rot = d,None,np.eye(d)
    panel.table = jax.jit(lambda p,x,v:x@v)
    blocks = panel.build_rows(L)
    rows = score_rows(blocks,L,d,N)
    expected = (np.indices((N-1,)*d).reshape(d,-1).T+1)/N
    np.testing.assert_allclose(rows,expected)
    np.testing.assert_allclose(score_rows(j.split(blocks[0],[5,12,400]),L,d,N),expected)
    print('PASS',d,rows.shape)
