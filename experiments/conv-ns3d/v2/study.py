"""Registered hard-family replay and blind paired panels."""
import os, subprocess, sys, hashlib
from engine import *

def settings(n,b,replay):
    out={}
    for key,h in heads(n).items():
        if b==10 and h["steps"]!=10:continue
        if b==20 and h["steps"]==10:
            if replay:continue
            key+="_20"; h=dict(h,steps=20)
        out[key]=h
    return out

def menu(b):
    return [f"{s}|{m}|{t}" for m in P["solverN"] for s in ["cnab2","rk4"]
            for t in P[s] if t%b==0]+[f"fd|{m}|{t}" for m in (32,48,64) for t in [20,40]]

def refs(par,replay,n):
    """Cache only inside this job. Every consumer verifies reference hashes."""
    rows=[]
    for c,p in enumerate(par):
        ref,checks,_=truth(p,replay)
        if not replay:ref=resample(ref,n)
        dst=Path(f"tmp/r{c}.npy")
        np.save(dst,np.asarray(ref))
        rows.append(dict(**checks,sha256=E.sha(dst)))
        print("reference",c,flush=True)
        del ref,_
    return rows

def getref(c,n,refs):
    dst=Path(f"tmp/r{c}.npy")
    assert E.sha(dst)==refs[c]["sha256"]
    return resample(j.asarray(np.load(dst)),n)

def make_classical(key,b,n,u,nu,replay,geoms):
    s,m,t=key.split("|"); m=int(m); t=int(t)
    if s=="fd":
        op=fd(m,t,b)
        def call():
            y,info=op(resample(u,m),nu)
            return resample(y,n),info
    else:
        op=solver(t,b,s)
        if m not in geoms:geoms[m]=F.geometry(m)
        geom=geoms[m]
        if replay:
            u0=resample(u,m)
            def call():return op(u0,nu,geom)
        else:
            def call():return resample(op(resample(u,m),nu,geom),n)
    return call

def score(v,ref,key,n):
    info=None
    if isinstance(v,tuple):v,info=v
    y=resample(v,n)
    out=S.comparator_score(y,ref)
    if info is not None:
        out["cg"]=cg(info)
        if not out["cg"]["ok"]:out["failed"]="CG"
    if key.startswith(("r64_","r96_","r128_","r192_")):assert not out.get("failed")
    return out

def reference_models(n,b,hs,data,par,refs,replay,archive,rows):
    # Keep only one transformed bank at once.
    for r in P["R"]:
        selected=[k for k,h in hs.items() if h["rank"]==r]
        if not selected:continue
        gh=S.spectral_basis(data[r].prefix(r),n)
        for c,p in enumerate(par):
            ref=getref(c,n,refs)[::20//b]
            nu=float(p[-1])
            for key in selected:
                h=hs[key]; x=args(data,h)
                st=states(ref[0],nu,x,h)
                call=query(n,r,h["k"],h["steps"],b)
                pred=call(ref[0],nu,*x)
                row,_=inspect_state(f"M{n}b{b}_{key}",c,st,gh,pred,ref,negative=True)
                if replay:
                    old=archive["arms"][str(n)][key][c]
                    row["published_gap"]=float(np.max(np.abs(np.array(old)[::(len(old)-1)//b]-row["errors"])))
                rows[key]["scores"].append(row)
                del pred,_,st
            del ref
        del gh
        print("model",n,b,r,flush=True)

def timed_group(c,calls,ref,n,rows,repeat,baseline,save):
    # Compile and check first. Burn after compilation, before measurement.
    for key,fn in calls.items():
        before=score(fn(),ref,key,n)
        if key in baseline:
            before=baseline[key]
        else:rows[key]["scores"].append(before)
        baseline[key]=before
    if not repeat:return
    for fn in calls.values():jax.block_until_ready(fn())
    burn()
    def sentinel():
        return {k:E.P.time_block2({k:calls[k]},3,0,1000+c)[0][k] for k in save}
    pre=sentinel()
    ts,last=E.P.time_block2(calls,9,0,1000+c)
    post=sentinel()
    for k in calls:
        a=baseline[k]; y=score(last[k],ref,k,n)
        diff=None
        if not (a.get("failed") or y.get("failed")):
            diff=float(np.max(np.abs(np.array(a["errors"])-y["errors"])))
            assert diff<=(1e-9 if k.startswith(("r64_","r96_","r128_","r192_")) else 1e-7),(k,diff)
        else:
            assert a.get("failed")==y.get("failed")
        rows[k]["timed"][str(c)]=dict(ms=ts[k],gap=diff,score=y)
        if k in save:
            rows[k]["timed"][str(c)].update(before=pre[k],after=post[k])

def panel(n,b,data,par,rep,archive):
    replay=bool(archive)
    hs=settings(n,b,replay)
    cases=range(0,len(par),16 if replay else 2)
    selected=[x for x in archive["rows"] if x["n"]==n and x["b"]==b] if replay else []
    sol=sorted({x["solver"] for x in selected}) if replay else menu(b)
    assert not replay or set(hs)=={x["arm"] for x in selected}
    rows={k:dict(scores=[],timed={}) for k in list(hs)+sol}
    rep["panels"][f"{n}_{b}"]=dict(settings=hs,rows=rows)
    reference_models(n,b,hs,data,par,rep["refs"],replay,archive,rows)
    # Fixed groups limit live trajectories. Sentinels in the interleaved first group.
    geoms={}
    for c in (cases if replay else range(len(par))):
        ref0=getref(c,n,rep["refs"])
        ref=ref0[::20//b]; u=ref[0]; nu=float(par[c,-1])
        calls={}; base={}
        if c in cases:
            for key,h in hs.items():
                op=query(n,h["rank"],h["k"],h["steps"],b); x=args(data,h)
                calls[key]=lambda op=op,x=x:op(u,nu,*x)
                base[key]=rows[key]["scores"][c]
        # The E1 native-grid classical control receives the restricted truth.
        origin=ref0 if not replay or n==128 else getref(c,128,rep["refs"])
        for key in sol:
            calls[key]=make_classical(key,b,n,origin[0] if replay else u,nu,replay,geoms)
        if replay:
            # Native E1 timing, with transfer performed before the timer.
            for key in sol:
                s,m,t=key.split("|"); m=int(m); t=int(t)
                init=resample(origin[0],m)
                op=solver(t,b,s)
                calls[key]=lambda op=op,y=init,g=geoms[m]:op(y,nu,g)
        order=list(calls)
        if c in cases:
            anchors=[next(iter(hs)),sol[0]]
            order=anchors+[k for k in order if k not in anchors]
        for step in range(0,len(order),32):
            block={k:calls[k] for k in order[step:step+32]}
            timed_group(c,block,ref,n,rows,c in cases,base,anchors if c in cases and step==0 else [])
        print("timed",n,b,c,len(sol),flush=True)
    if replay:
        for v in selected:
            a=rows[v["arm"]]; z=rows[v["solver"]]
            def ms(t):return np.median([j["ms"] for j in t["timed"].values()])
            rep["control"].append(dict(**v,repeat=float(ms(z)/ms(a)),gap=max(x["published_gap"] for x in a["scores"])))
    write(OUT/"result.json",rep)

def main():
    job=sys.argv[1]; kind=job.split("_")[0]
    seed,par=parameters(kind)
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled and jax.config.jax_default_matmul_precision=="highest"
    print("x64=True precision=highest")
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid","--format=csv,noheader"],text=True).strip()
    rep=dict(name=job,kind=kind,job=os.environ["SLURM_JOB_ID"],commit=os.environ["SOURCE_COMMIT"],
             gpu=gpu,backend=jax.default_backend(),x64=True,precision="highest",config=P,seed=seed,
             parameters=par,panels={},control=[])
    OUT.mkdir()
    if kind in ("fine","verify"):
        from refine import run_refinement
        run_refinement(par,rep)
    elif kind=="dev":
        from development import study
        study(par,rep)
    else:
        replay=kind=="replay"; mesh=128 if replay else int(kind[4:])
        archive=json.loads((HERE/"archive.json").read_text()) if replay else None
        rep["refs"]=refs(par,replay,mesh)
        for n in (P["N"] if replay else [mesh]):
            data=load(n,rep)
            for b in ([5,10,20] if replay else [5,20]):
                panel(n,b,data,par,rep,archive)
            del data
            jax.clear_caches(); gc.collect()
    pack()
    write(OUT/"result.json",rep)
    (OUT/"COMPLETE").write_text(E.sha(OUT/"result.json")+"\n")
if __name__=="__main__":main()
