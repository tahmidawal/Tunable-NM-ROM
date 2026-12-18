"""Production drivers. All device arrays, including operators, are explicit arguments."""
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

import bank
import flow
import reduced
from flow import j, jax, initial, draw, spectral
from plan import QUAD, C, costs, expected, models

out = Path('output')
N = C['ref_grid']
S = C['reference']


def save(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n')


class Recorder:
    """Content address repeated fields. Keep coefficient histories separate for offline decoding."""
    def __init__(self):
        self.z = zipfile.ZipFile(out/'fields.npz','x',allowZip64=True)
        self.ids = set()
        self.rows = {}
        self.states = {}

    def field(self,u):
        u = np.ascontiguousarray(u)
        assert u.dtype==np.float64 and u.shape[0] in (6,21) and u.shape==(len(u),2,u.shape[-1],u.shape[-1])
        key = hashlib.sha256(u).hexdigest()
        if key not in self.ids:
            # Real FFT coefficients, including all high modes.
            f = np.fft.rfft2(u,norm='forward')
            with self.z.open(key+'.npy','w',force_zip64=True) as dst:
                np.lib.format.write_array(dst,f,allow_pickle=False)
            self.ids.add(key)
        return key

    def add(self,key,i,u,ref,state=None,**extra):
        label = f'{key}/{i}'
        assert label not in self.rows
        u,ref = np.asarray(u),np.asarray(ref)
        assert u.shape==ref.shape and np.isfinite(u).all() and np.isfinite(ref).all()
        e = np.sqrt(np.sum((u-ref)**2,axis=(1,2,3))/np.sum(ref[0]**2))
        row = dict(ref=self.field(ref),mesh=u.shape[-1],scores=e.tolist(),valid=True,**extra)
        if state is None:
            row['field'] = self.field(u)
        else:
            a,c,info = map(np.asarray,state)
            assert np.isfinite(info).all()
            row.update(valid=bool((info[:,1]==1).all()),width=a.shape[1],
                       max_stat=float(info[:,2].max()),iters=int(info[:,0].sum()),
                       failed=int((info[:,1]!=1).sum()))
            self.states[label]=np.hstack([a,c])
            self.states['step/'+label]=info
        self.rows[label] = row

    def close(self):
        self.z.close()
        np.savez_compressed(out/'W.npz',**self.states)


def classical(rec,params):
    worst = 0.
    for i,p in enumerate(params):
        nu = p[-1]
        u = initial(N,p)[0]
        ref = np.asarray(spectral(N,S)(u,nu))
        rec.add('timeGap',i,spectral(N,2*S)(u,nu),ref)
        n = C['check_grid']
        fine = np.asarray(spectral(n,S)(initial(n,p)[0],nu))
        # Pad the reference up, retaining the finer run's tail.
        fine_ref = flow.ifft(flow.resize(flow.fft(ref),n))
        rec.add('spaceGap',i,fine,fine_ref)
        rec.add('coarse',i,spectral(C['coarse'],S,N)(u,nu),ref)
        for n in C['spectral']:
            rec.add(f'space/{n}',i,spectral(n,S,N)(initial(n,p)[0],nu),ref)
        for s in C['fom_time']:
            rec.add(f'time/{s}',i,spectral(N,s)(u,nu),ref)
        def fd(n,s):
            v,it,res = flow.finite_difference(n,s)(initial(n,p)[1],nu)
            mx = float(j.max(res))
            assert mx<=C['newton'],(i,n,s,mx)
            return np.asarray(v),dict(max_res=mx,iters=int(j.sum(it)))
        for n in C['fd']:
            v,meta = fd(n,C['fd_reference'])
            rec.add(f'fdSpace/{n}',i,v,ref[:,:,::N//n,::N//n],**meta)
            worst = max(worst,meta['max_res'])
            if n==N:
                fdref = v
        for s in C['fd_time']:
            v,meta = fd(N,s)
            rec.add(f'fdTime/{s}',i,v,fdref,**meta)
            worst = max(worst,meta['max_res'])
        print('classical',i,len(rec.rows),worst,flush=True)
    return dict(max_newton_residual=worst)


def burn():
    x = j.ones((1024,1024),j.float64)/1024
    start = time.perf_counter()
    while time.perf_counter()-start<C['burn']:
        jax.block_until_ready(x@x)


def span(rec,params):
    net = dict(np.load("frozen.npz"))
    np.savez(out/'bank.npz',**net)
    G,k = net['G'],net['k']
    decode = {n:bank.decode_fn(n) for n in C['meshes']}
    meta,ops = {},{}
    for r in C['widths']:
        M,seen = reduced.rules(G[:,:r])
        assert M>r+2
        for q in QUAD:
            ops[r,q] = reduced.operators(G[:,:r],k,q)
        exact = reduced.operators(G[:,:r],k,4*C['band'],True)[-1]
        diff = ops[r,QUAD[-1]][-1]-exact
        gap = float(j.linalg.norm(diff)/j.linalg.norm(exact))
        assert gap<1e-9,(r,gap)
        meta[r] = dict(M=M,min_seen=seen,tensor_gap=gap)
        print('operators',r,meta[r],flush=True)
    k = j.asarray(k)
    g = {r:j.asarray(G[:,:r]) for r in C['widths']}
    for i,p in enumerate(params):
        nu = p[-1]
        case = {}
        for n in C['meshes']:
            u = initial(n,p)[0]
            case[n] = np.asarray(spectral(n,S)(u,nu))
            rec.add(f'gap/{n}',i,spectral(n,2*S)(u,nu),case[n])
        inputs = {(r,n):bank.project(initial(n,p)[0],k,g[r]) for n in C['meshes'] for r in C['widths']}
        def solve(key,r,m,s,l,q,n):
            a,c = inputs[r,n]
            st = reduced.evolve(m,s)(a,c,nu,ops[r,q],C[l])
            v = decode[n](st[0],st[1],k,g[r])
            rec.add(key,i,v,case[n],st)
        for r,m,s,l,q in models():
            solve(f'run/{r}/{m}/{s}/{l}',r,m,s,l,q,N)
        for r in C['widths']:
            for m in C['methods']:
                for n in C['meshes']:
                    solve(f'mesh/{r}/{m}/{n}',r,m,C['mesh_steps'],'prod',C['rule'],n)
            for q in QUAD:
                solve(f'quad/{r}/{q}',r,'LSPG',C['quad_steps'],'tight',q,N)
        print('span',i,len(rec.rows),flush=True)
    return dict(quadrature=QUAD,bank=meta)


def floor_driver(rec,params,task):
    from plan import anchor_levels
    r = C['widths']['abcd'.index(task[-1])]
    with np.load('frozen.npz') as f:
        G,k = f['G'][:,:r],f['k']
    M,seen = reduced.rules(G)
    ops = reduced.operators(G,k,C['rule'])
    print('floor',r,M,seen,flush=True)
    decode = bank.decode_fn(N)
    k,G = j.asarray(k),j.asarray(G)
    for i,p in enumerate(params):
        u = initial(N,p)[0]
        ref = np.asarray(spectral(N,S)(u,p[-1]))
        a,c = bank.project(u,k,G)
        for m in C['methods']:
            for s,lev in anchor_levels:
                st = reduced.evolve(m,s)(a,c,p[-1],ops,C[lev])
                v = decode(st[0],st[1],k,G)
                rec.add(f'run/{r}/{m}/{s}/{lev}',i,v,ref,st)
        print('floor case',i,len(rec.rows),flush=True)
    return dict(width=r,M=M,min_seen=seen,levels=anchor_levels)

def main():
    task = sys.argv[1]
    labels = expected(task)
    out.mkdir()
    assert jax.default_backend()=='gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision=='highest'
    print('x64=True precision=highest',task,len(labels),flush=True)
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
    params = draw(C['seed'],C['cases'])
    rec = Recorder()
    if task in ("scale","match"):
        from bench import benchmark
        meta = benchmark(rec,params,task)
    elif task.startswith("flor"):
        meta = floor_driver(rec,params,task)
    elif task=="train":
        from train import train
        meta = train(rec,params)
    else:
        meta = {'classical':classical,'span':span}[task](rec,params)
    rec.close()
    assert set(rec.rows)==labels
    save(out/'result.json',dict(task=task,job_id=os.environ['SLURM_JOB_ID'],gpu=gpu,
          commit=os.environ['SOURCE_COMMIT'],attempt=os.environ['ATTEMPT'],config=C,
          jax=jax.__version__,jax_backend=jax.default_backend(),x64=True,precision='highest',
          parameters=params.tolist(),rows=rec.rows,meta=meta,complete=True))

if __name__=='__main__':
    main()
