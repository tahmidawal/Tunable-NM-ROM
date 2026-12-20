"""Split unified-head-span/hard/ns3d-hard/hard_span.py around its fixed sweeps."""
from functools import lru_cache
import hashlib
import json
import numpy as np
import jax
import jax.numpy as jnp
import hard_span as HS
import compress as CP
from pipeline import F, SR


def build_tensor_chunked(G, n, ids, chunk=32):
    """ns3d_rom.build_tensor (T_mjk = <phi_m, G_j x curl G_k>) with the j index processed in
    chunks and the vorticity formed per column, so a rank-128 bank on the padded 144^3 mesh
    fits on one 80 GB GPU (the stock builder holds rank-sized complex spectra at once).
    Same arithmetic per entry; build_ops validates the result against dense tests."""
    rank = G.shape[1]
    fields = jnp.asarray(np.ascontiguousarray(G.T).reshape(rank, 3, n, n, n))
    geom = F.geometry(n)
    indices = jnp.asarray(np.asarray([x["wave"] for x in ids], dtype=int) % n)
    pol = jnp.asarray([x["polarization"] for x in ids])
    cosine = jnp.asarray([x["kind"] == "cos" for x in ids])

    @jax.jit
    def curl(u,geom):
        return F.ifft(1j * F.cross(geom[0], F.fft(u)))

    @jax.jit
    def column(block, one_omega, indices, pol, cosine):
        spectra = F.fft(jax.vmap(lambda u: F.cross(u, one_omega))(block))
        selected = spectra[:, :, indices[:, 0], indices[:, 1], indices[:, 2]]
        value = jnp.einsum("rcm,mc->rm", selected, pol)
        return (np.sqrt(2 * n ** 3) * jnp.where(cosine[None, :], value.real, -value.imag)).T

    result = np.empty((len(ids), rank, rank), dtype=np.float64)
    for k in range(rank):
        om = curl(fields[k],geom)
        for start in range(0, rank, chunk):
            result[:, start:start + chunk, k] = np.asarray(column(fields[start:start + chunk], om, indices, pol, cosine))
    return result


@lru_cache(None)
def load(E,rank,rule):
    n = 64
    folder = E.E.BASE/'bank128_s0b'/'output'
    files = {path:digest for digest,path in (line.split() for line in
             (E.HERE/'MODELS.sha256').read_text().splitlines())}
    files[str(folder/'bank.json')] = '798c4412ee5dd9ba5c4641bed63264223c95dbe32891b6c89a6171b4f8005d1c'
    hashes = {}
    for path in (folder/'G_64.npy',folder/'bank.json'):
        with path.open('rb') as f:
            sha = hashlib.file_digest(f,'sha256').hexdigest()
        assert sha==files[str(path)]
        hashes[str(path)] = sha
    G = np.ascontiguousarray(np.load(folder/'G_64.npy',mmap_mode='r')[:,:rank])
    eig = json.loads((folder/'bank.json').read_text())['meshes']['64']['pod_eigenvalues']
    sv = np.sqrt(np.maximum(eig[:rank],0.))
    if np.max(abs(G.T@G-np.eye(rank)))>1e-10:
        q,t = np.linalg.qr(G)
        G = np.ascontiguousarray(q*np.sign(np.diag(t)))
    cap,full = HS.capture_curve(G,n)
    relative = bool(cap[-1].min()<rule)
    ok = np.flatnonzero(np.all(cap >= rule*(cap[-1] if relative else 1.),1))
    M = 4*((int(ok[0])+4)//4)
    old = HS.P.build_tensor_chunked
    HS.P.build_tensor_chunked = build_tensor_chunked
    try:
        ops,checks = HS.P.build_ops(G,n,M)
    finally:
        HS.P.build_tensor_chunked = old
    off,rows = CP.truncated_basis(*(jnp.asarray(ops[k]) for k in ('A','T','lam','Dd')),
                                  sv/sv[0],1e-6)
    meta = dict(rank=rank,M=M,relative=relative,complete=full,seen=cap[M-1].min(),
                rows=rows,hashes=hashes,checks=checks,bank_side=n)
    return G, (jnp.asarray(G), off),meta


def functions(r,steps):
    dt = .2/steps
    sweep,_,_ = SR.make_frozen_step(dt,64,r,3,1e-6)

    @jax.jit
    def start(u,args):
        G,_ = args
        c = SR.grid_centroid(u)
        a = G.T@SR.shift_field(u,-64*c).ravel()
        return jnp.r_[a,jnp.zeros(3)],c

    @jax.jit
    def run(ic,nu,args,_):
        ops = CP.prepare_unweighted(args[1],nu,dt,r)
        def advance(carry,_):
            w,prev,c = carry
            new,res = sweep(w+(w-prev),w[:r],ops)
            center = (c+new[-3:])%1.
            return (new,w,center),(new,center,jnp.array([1.,0.,res,3.]))
        w0,c0 = ic
        _,(w,c,info) = jax.lax.scan(advance,(w0,w0,c0),None,length=steps)
        return jnp.vstack((w0,w)),jnp.vstack((c0,c)),info
    return start,run
