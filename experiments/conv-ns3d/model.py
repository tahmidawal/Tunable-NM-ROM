"""Frozen December span with off-mesh assembly and separate query stages."""
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
COST = HERE.parent / "unified-head-span/cost"
sys.path.insert(0, str(COST))
import ns_query as E3
import bankio
import compress

F, SR, jax, j = E3.F, E3.SR, E3.jax, E3.jnp
P = json.loads((HERE / "plan.json").read_text())
BANK = COST / "assets/bank_selected.npz"


def shifted_tensor(G, n, ids, p):
    """November interp rule. Fold the Fourier series BEFORE sampling, never truncate it.

    Bank and curl values retain the original grid normalization. The real test
    extraction includes the original volume factor, independent of p.
    """
    r = G.shape[1]
    k = F.geometry(n)[0]
    shift = j.asarray(np.random.default_rng(P["rule_seed"]).random(3) / p)
    phase = j.exp(1j * j.einsum("i...,i->...", k, shift))
    ix = j.asarray(np.rint(np.fft.fftfreq(n)*n).astype(int) % p)

    def sample(f):
        h = F.fft(f)
        def fold(a):
            a = a * phase
            if n != p:
                # Separate one-dimensional folds minimize scatter work.
                for _ in range(3):
                    a = j.moveaxis(a, 1, -1)
                    a = j.zeros((*a.shape[:-1], p), dtype=a.dtype).at[..., ix].add(a)
            return F.ifft(a)
        return fold(h), fold(1j * F.cross(k, h))

    fields, curls = jax.vmap(sample)(j.asarray(G.T).reshape(r, 3, n, n, n))
    idx, pol, cos, wave = SR.ids_to_arrays(ids, p)
    undo = j.exp(-2j * j.pi * (wave @ shift))

    @jax.jit
    def column(u, omega, index, polar, cosine, phase_inv):
        spec = F.fft(jax.vmap(lambda v: F.cross(v, omega))(u))
        selected = spec[:, :, index[:, 0], index[:, 1], index[:, 2]]
        v = j.einsum("rcm,mc->rm", selected, polar) * phase_inv
        return (np.sqrt(2*n**3) * j.where(cosine, v.real, -v.imag)).T

    return j.stack([column(fields, curls[i], idx, pol, cos, undo) for i in range(r)], axis=2)


def compression_space(A, T, lam, D, sv):
    """cost/compress.truncated_basis with the left subspace retained across rules."""
    r = A.shape[1]
    i, k = j.triu_indices(r)
    B = j.concatenate((A*sv, lam[:,None]*A*sv,
                       (T+T.swapaxes(1,2))[:,i,k]*(sv[i]*sv[k]),
                       D.transpose(1,0,2).reshape(len(A),-1)*j.tile(sv,3)), axis=1)
    U, s, _ = j.linalg.svd(B, full_matrices=False)
    keep = int(j.sum(s > P["compression"]*s[0]))
    return U[:,:keep].T


def setup(kind, smoke=False):
    assert hashlib.sha256(BANK.read_bytes()).hexdigest() == P["bank_sha256"]
    if smoke:
        n, widths, mmax, rules = 12, [4], 684, [8,12]
        a = np.random.default_rng(142).normal(size=(4,3,n,n,n))
        g = jax.vmap(lambda u: F.project_field(u, F.geometry(n)))(j.asarray(a))
        G = np.linalg.qr(np.asarray(g).reshape(4,-1).T)[0]
        sv, dev = np.ones(4), 0.
    else:
        n = P["base"]
        widths = P["widths"] if kind == "core" else [64]
        rules = P["quad"] if kind == "core" else [64]
        mmax = P["Mmax"]
        z = np.load(BANK)
        G, info = bankio.mesh_bank(bankio.load_params(BANK), z["T"], n)
        dev = info["orthonormality_before_lowdin"]
        sv = z["singular_values"]
    print("assembling", kind, n, G.shape, flush=True)
    raw, check = SR.build_operators_fast(G, n, mmax, check_modes=8)
    cap = np.cumsum(raw["A"]**2, axis=0)
    counts = {r: 4*(int(np.flatnonzero((cap[:,:r] >= P["eta"]).all(1))[0])//4+1) for r in widths}
    M = counts[widths[-1]]
    ids = raw["ids"][:M]
    T = shifted_tensor(G, n, ids, n)
    gap = float(j.linalg.norm(T-raw["T"][:M])/j.linalg.norm(T))
    assert gap < 1e-9, gap
    out = dict(tensor_gap=gap, dense=check, pre_lowdin=dev, widths={})
    ops = {}
    for r in widths:
        m = counts[r]
        A = j.asarray(raw["A"][:m,:r])
        lam = j.asarray(raw["lam"][:m])
        D = j.asarray(raw["Dd"][:,:m,:r])
        W = compression_space(A, T[:m,:r,:r], lam, D, j.asarray(sv[:r]/sv[0]))
        out["widths"][str(r)] = dict(M=m, rows=len(W), seen=float(cap[m-1,:r].min()))
        print("width",r,out["widths"][str(r)],flush=True)
        if r == 64:
            assert (m,len(W)) == (35432,279)
        for p in ([n] if r != widths[-1] else rules[::-1]):
            Y = T[:m,:r,:r] if p == n else shifted_tensor(G,n,ids,p)
            ops[r,p] = dict(A=W@A, sym=j.tensordot(W,Y+Y.swapaxes(1,2),axes=1),
                            lamA=W@(lam[:,None]*A), Dd=W@D)
            jax.block_until_ready(ops[r,p])
            print("assembled", r, p, flush=True)
    return j.asarray(G), ops, out


@jax.jit
def project(u0, basis):
    n = u0.shape[-1]
    c = SR.grid_centroid(u0)
    return basis.T @ SR.shift_field(u0, -c*n).ravel(), c


@lru_cache(None)
def solver(n, r, steps):
    dt = P["T"]/steps
    _, _, evaluate = SR.make_frozen_step(dt,n,r,1,1e-6)
    lm = E3.make_lm(evaluate,P["lm_budget"],True)

    @jax.jit
    def evolve(initial, nu, off, tol):
        a, center = initial
        w0 = j.concatenate((a, j.zeros(3)))
        ops = compress.prepare_unweighted(off,nu,dt,r)
        def body(carry, _):
            w, old, c = carry
            new, info = lm(w+(w-old), (w[:r],ops), tol)
            c = (c+new[-3:]) % 1.
            return (new,w,c), (new,c,info)
        _, (w,c,info) = jax.lax.scan(body,(w0,w0,center),None,length=steps)
        return j.vstack((w0,w)), j.vstack((center,c)), info

    @jax.jit
    def jacobian_gap(w, nu, off, direction):
        ops = compress.prepare_unweighted(off,nu,dt,r)
        def check(x, prev, d):
            _, jac = evaluate(x,prev,ops)
            eps = 1e-5
            fd = (evaluate(x+eps*d,prev,ops)[0]-evaluate(x-eps*d,prev,ops)[0])/(2*eps)
            return j.linalg.norm(fd-jac@d)/j.maximum(j.linalg.norm(fd),1e-30)
        return jax.vmap(check)(w[1:],w[:-1,:r],direction)
    return evolve, jacobian_gap


@partial(jax.jit,static_argnums=(3,4))
def decode(basis, w, centers, n, target):
    def one(v,c):
        f = (basis @ v[:-3]).reshape(3,n,n,n)
        return E3.spec_resample(SR.shift_field(f,c*n),target)
    return jax.lax.map(lambda x: one(*x),(w,centers))


def audit_steps(n, steps, nu, op, states, tol):
    w,c,info = states
    r = w.shape[1]-3
    direction = j.asarray(np.random.default_rng(19).standard_normal((steps,r+3)))
    gap = solver(n,r,steps)[1](w,nu,op,direction)
    assert float(j.max(gap)) <= 1e-6
    assert all(np.isfinite(np.asarray(x)).all() for x in (w,c,info))
    valid = bool(j.all((info[:,0]==1) & (info[:,1]<=tol)))
    return dict(valid=valid, jacobian=float(j.max(gap)), iterations=int(j.sum(info[:,3])))
