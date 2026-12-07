"""Optional tree-native sparse pressure factorization reused between regrids.

The matrix is exactly D M^-1 D^T from pressure.py. SuperLU runs on the host;
GPU momentum invokes the factor through a synchronous JAX callback. No grid
rendering or uniform surrogate is involved. CPU factors and transfer costs are
online costs, and the actual GPU-computed residual is returned every solve.
"""
import common
from collections import OrderedDict
import itertools,time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import jax,jax.numpy as jnp
from atree import dg
import pressure as PR

_factors=OrderedDict();_keys=itertools.count(1)
def geometry(ref,lev,idx,roots,lengths,inflow,pressure_degree=None):
    pref=dg.Ref(ref.p-1 if pressure_degree is None else pressure_degree,ref.G)
    q=pref.P**2;n=len(lev);npad=dg.bucket(n);vsize=2*ref.P**2
    D,mass,bc=PR.divergence(ref,pref,lev,idx,roots,lengths,inflow)
    A=(D@sp.diags(1/mass)@D.T).tocsr();A=(A+A.T)*.5
    begin=time.perf_counter();factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
    seconds=time.perf_counter()-begin;key=next(_keys);_factors[key]=factor
    # Sequential complete-run drivers need only the active tree; keep several
    # recent factors for verification helpers, with bounded host storage.
    while len(_factors)>4:_factors.popitem(last=False)
    nnz=factor.L.nnz+factor.U.nnz
    return pref,dict(D=PR.pad_sparse(D,npad*q,npad*vsize),DT=PR.pad_sparse(D.T,npad*vsize,npad*q),
        A=PR.pad_sparse(A,npad*q,npad*q,True),imass=jnp.asarray(np.r_[1/mass,np.zeros((npad-n)*vsize)]),
        bc=jnp.asarray(np.r_[bc,np.zeros((npad-n)*q)]),factor_key=jnp.asarray(key,dtype=jnp.int64)),dict(
        pressure_backend='host_sparse_lu',pressure_coefficients=n*q,pressure_auxiliary_padded=npad*q,
        coarse_coefficients=0,sparse_nonzeros=A.nnz,levels=0,direct_factor_nonzeros=nnz,
        direct_factorization_seconds=seconds,direct_factor_cache_limit=4,
        direct_tolerance_note='Direct solve has no iterative tolerance; actual residual is measured. Compare against tight iterative solves.')

def _host_solve(rhs,key):
    factor=_factors[int(np.asarray(key))];n=factor.shape[0]
    result=np.array(rhs,dtype=np.float64,copy=True);result[:n]=factor.solve(result[:n])
    return result

def make_solver(tol=1e-8):
    # tol is accepted for interface compatibility, not used to manufacture an
    # iterative-tolerance comparison. Metadata makes that distinction explicit.
    @jax.jit
    def solve(b,guess,g):
        x=jax.pure_callback(_host_solve,jax.ShapeDtypeStruct(b.shape,b.dtype),b,g['factor_key'])
        residual=jnp.linalg.norm(b-g['A']@x)/jnp.maximum(jnp.linalg.norm(b),1e-30)
        return x,jnp.array(1),residual
    return solve
