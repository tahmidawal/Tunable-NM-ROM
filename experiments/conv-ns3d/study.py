"""Production driver. All numerical work and independent replay run inside one allocation per panel."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from model import P, jax, j, F, E3, setup, project, solver, audit_steps, decode
import selfconv as S

OUT = Path("output")
N = P["base"]
R = P["widths"][-1]


def save(path, obj):
    path.write_text(json.dumps(obj,allow_nan=False,default=lambda a: np.asarray(a).tolist())+"\n")


@lru_cache(None)
def classical(steps, frames, scheme="cnab2"):
    assert steps % frames == 0
    return F.make_solver(P["T"]/steps,steps,steps//frames,scheme)


@lru_cache(None)
def section7(n, steps, scheme):
    return E3.make_classical(scoring_mesh=N,solver_mesh=n,horizon=P["T"],steps=steps,scheme=scheme)


def reference(kind, u, nu, geom, frames):
    k = P[kind]["ref"]
    ref = classical(k,frames)(u,nu,geom)
    fine = classical(k*2,frames)(u,nu,geom)
    check = S.full_score(fine,ref)
    assert ref.dtype == j.float64
    return ref,check


def admit(score, refgap):
    if score.get("failed"):
        return dict(**score,reference_ok=False)
    score["reference_ok"] = refgap <= min(1e-5,.01*score["e"])
    return score


def trajectory(ci, name, r, steps, op, level, basis, gh, u, nu, ref, refgap, target,
               timed=None, negative=False):
    tol = P["tolerances"][level]
    if timed is None:
        st = solver(N,r,steps)[0](project(u,basis),nu,op,tol)
        stride = 1
        fields = decode(basis,*st[:2],N,target)
    else:
        st,fields = timed
        stride = steps//5
    diag = audit_steps(N,steps,nu,op,st,tol)
    path = OUT / f"W_{ci}_{name}.npz"
    neg = OUT / f"W_0_{name}.npz" if ci == 1 and negative else None
    score, rebuilt = S.witness(path,st,fields,gh,ref,stride,neg)
    score.update(diag)
    return admit(score,refgap),rebuilt


def core(ci, par, G, gh, ops):
    nu = float(par[-1])
    u = j.asarray(F.initial(N,par))
    norm = j.linalg.norm(u)
    frames = max(P["steps"])
    truth, ref = reference("core",u,nu,F.geometry(N),frames)
    common = truth[::frames//20]
    d = dict(reference=ref, time={}, classical={}, runs={}, differences={})
    for k in P["steps"]:
        y = classical(k,20)(u,nu,F.geometry(N))
        d["time"][k] = admit(S.full_score(y,common),ref["e"])
    # Stream all §7 candidates. The same grid and RK4/coarse calls include both transfers.
    for n in P["comparators"]:
        geom = F.geometry(n)
        for method in ("cnab2","rk4"):
            for k in P[method]:
                y = section7(n,k,method)(u,nu,geom)
                key = f"{method}_{n}_{k}"
                if bool(j.all(j.isfinite(y))):
                    d["classical"][key] = admit(S.comparator_score(y,truth[::frames//5]),ref["e"])
                else:
                    d["classical"][key] = dict(e=None,reference_ok=False,failed="nonfinite")
    for r in P["widths"]:
        last = {}
        for k in P["steps"]:
            now = {}
            for level in P["tolerances"]:
                key = f"{r}_{k}_{level}"
                d["runs"][key], now[level] = trajectory(
                    ci,key,r,k,ops[r,N],level,G[:,:r],gh[:r],u,nu,truth[::frames//k],ref["e"],N,
                    negative=(k==20 and level=="tight"))
                if level in last:
                    d["differences"][key] = S.gap(last[level],now[level][::2],norm)
            for a,b in (("prod","tight"),("tight","control")):
                v = d["runs"][f"{r}_{k}_{a}"]
                v["contamination"] = S.gap(now[a],now[b],norm)
                v["tolerance_ok"] = v["contamination"] <= min(1e-6,.01*v["e"])
            if r == R and k == 20:
                finest = now["tight"]
            last = now
        print("completed",ci,r,flush=True)
    d["quad"] = {}
    prev = finest
    for p in P["quad"][-2::-1]:
        key = f"q{p}"
        score, fields = trajectory(ci,key,R,20,ops[R,p],"tight",G,gh,u,nu,common,ref["e"],N)
        d["runs"][key] = score
        d["quad"][p] = dict(finest=S.gap(fields,finest,norm),next=S.gap(fields,prev,norm))
        prev = fields
    return d


@jax.jit
def tail(y):
    n = y.shape[-1]
    k = j.abs(j.fft.fftfreq(n)*n)
    mask = k > .8*(int(np.ceil(n/3))-1)
    union = mask[:,None,None] | mask[None,:,None] | mask[None,None,:]
    def one(u):
        h = F.fft(u)
        return j.linalg.norm(h*union)/j.linalg.norm(h)
    return jax.lax.map(one,y)


@jax.jit
def heat(x):
    return (x@x)*1e-3+1e-3


def burn():
    # E3 round warmup. Compilation and scoring lie outside the measurement.
    x = j.full((1024,1024),1e-3)
    heat(x).block_until_ready()
    stop = time.perf_counter()+.5
    while time.perf_counter()<stop:
        x = heat(x).block_until_ready()


def timed_model(u,nu,G,op,n,k):
    fn = solver(N,R,k)[0]
    tic = time.perf_counter()
    initial = jax.block_until_ready(project(jax.device_put(u),G))
    t1 = time.perf_counter()
    states = jax.block_until_ready(fn(initial,nu,op,P["tolerances"]["prod"]))
    t2 = time.perf_counter()
    out = np.asarray(decode(G,states[0][::k//5],states[1][::k//5],N,n))
    end = time.perf_counter()
    return dict(query=end-tic,input=t1-tic,evolve=t2-t1,decode=end-t2), states, out


def timed_fom(u,nu,geom,k):
    fn = classical(k,5)
    tic = time.perf_counter()
    out = np.asarray(fn(jax.device_put(u),nu,geom))
    return dict(query=time.perf_counter()-tic), None, out


def time_panel(ci,n,base,native,nu,geom,G,gh,op,ref,refgap):
    subjects = [(m,k) for m in ("model","fom") for k in
                (P["cost_steps"] if n == N else [20 if m=="model" else 160])]
    def run(m,k):
        if m == "model":
            return timed_model(base,nu,G,op,n,k)
        return timed_fom(native,nu,geom,k)
    for m,k in subjects:
        run(m,k)
    rng = np.random.default_rng([P["random_seed"],ci,n])
    rounds = []
    for rep in range(P["reps"]):
        order = rng.permutation(len(subjects))
        row = {}
        # Score and audit on the exact returned arrays after each warm query.
        for i in order:
            m,k = subjects[i]
            key = f"{m}_{k}"
            burn()
            timing,st,y = run(m,k)
            if m == "model":
                score,_ = trajectory(ci,f"t{n}_{k}_{rep}",R,k,op,"prod",G,gh,base,nu,
                                     ref,refgap,n,timed=(st,j.asarray(y)))
            else:
                score = admit(S.full_score(j.asarray(y),ref),refgap)
            if rep:
                assert np.max(np.abs(np.subtract(score["errors"],rounds[0][key]["errors"]))) <= 1e-9
            row[key] = dict(**timing,**score)
            del y,st
        rounds.append(row)
    return rounds


def mesh(ci,par,G,gh,ops):
    nu = float(par[-1])
    base = F.initial(N,par)
    d = dict(mesh={},space={})
    coarse = {}
    for n in sorted(set(P["meshes"]+P["space"])):
        geom = F.geometry(n)
        native = F.initial(n,par)
        if n in P["meshes"]:
            ref,check = reference("mesh",j.asarray(native),nu,geom,20)
            high = np.asarray(tail(ref))
            score,_ = trajectory(ci,f"m{n}",R,20,ops[R,N],"tight",G,gh,base,nu,
                                 ref,check["e"],n,negative=(n==N))
            del _
            print("timing",ci,n,flush=True)
            rounds = time_panel(ci,n,base,native,nu,geom,G,gh,ops[R,N],
                                ref[::4],max(check["errors"][::4]))
            d["mesh"][n] = dict(reference=check,tail=high.tolist(),model=score,timing=rounds)
        else:
            ref = classical(P["mesh"]["ref"],20)(j.asarray(native),nu,geom)
        if n in P["space"]:
            coarse[n] = ref
        print("complete mesh",ci,n,flush=True)
    for n,y in coarse.items():
        padded = jax.lax.map(lambda f: E3.spec_resample(f,ref.shape[-1]),y)
        d["space"][n] = S.full_score(padded,ref)
        del padded
    return d


def main():
    a = sys.argv[1]
    assert re.fullmatch("(core|mesh)[0-9]+",a)
    kind = a.rstrip("0123456789")
    if a=="mesh2":  # A3. Same driver and timing panel, doubled reference resolution.
        P["mesh"]["ref"] *= 2
    assert Path.cwd()==Path("/cluster/tufts/paralab/tawal01/conv-ns3d")/a
    assert os.environ["SLURM_JOB_NAME"]=="n3_"+a
    assert jax.default_backend()=="gpu" and jax.config.jax_enable_x64
    assert os.environ["JAX_DEFAULT_MATMUL_PRECISION"]==jax.config.jax_default_matmul_precision=="highest"
    print("x64=True precision=highest")
    OUT.mkdir(exist_ok=False)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid","--format=csv,noheader"],text=True).strip()
    assert P[kind]["gpu"].upper() in gpu and len(jax.devices())==1
    G,ops,meta = setup(kind)
    gh = S.spectral_basis(G,N)
    report = dict(config=P,kind=kind,attempt=a,job_id=os.environ["SLURM_JOB_ID"],commit=os.environ["SOURCE_COMMIT"],
                  gpu=gpu,jax=jax.__version__,jax_backend=jax.default_backend(),x64=True,precision="highest",setup=meta,cases=[])
    pars = F.parameters(P["seed"],16)[:P[kind]["cases"]]
    for ci,x in enumerate(pars):
        print("case",ci,flush=True)
        d = (mesh if kind=="mesh" else core)(ci,x,G,gh,ops)
        d.update(case=ci,params=x.tolist())
        report["cases"].append(d)
        save(OUT/"result.json",report)
    report["complete"]=True
    save(OUT/"result.json",report)
    (OUT/"COMPLETE").write_text(a+"\n")


if __name__=="__main__":
    main()
