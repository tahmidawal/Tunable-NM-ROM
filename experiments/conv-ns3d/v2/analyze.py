"""Case-level fits from reverified production attempts only. See DESIGN.md."""
import json
import math
import numpy as np
import accept as A
from pathlib import Path
import sys

P = A.P
B, SEED = 2000, 20261211


def slope(x, y):
    """Least-squares slope of log y on log x; NaN unless >= 2 distinct x and every value finite and > 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(np.unique(x)) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all() and (x > 0).all() and (y > 0).all()):
        return float('nan')
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def pairwise(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return [float(np.log(y[i + 1] / y[i]) / np.log(x[i + 1] / x[i])) if y[i] > 0 and y[i + 1] > 0 else float('nan')
            for i in range(len(x) - 1)]


def med(a, axis=0):
    return np.median(np.asarray(a, float), axis=axis)


def clean(o):
    if isinstance(o,np.ndarray):return clean(o.tolist())
    """Strict JSON: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def sample(n):
    return np.random.default_rng(SEED).integers(0,n,(B,n))


def quant(v):
    if not len(v):
        return [None,None]
    return np.percentile(v,[2.5,97.5],axis=0).tolist()


def summary(values):
    x = np.asarray(values,float)
    if x.shape[0]==0:
        return dict(n=0,median=None,worst=None,ci=[None,None])
    return dict(n=len(x),median=med(x),worst=x.max(axis=0),ci=quant(med(x[sample(len(x))],1)))


def fit(x, values, contamination=None):
    """One set of paired case indices for all abscissae, endpoints and levels."""
    x = np.array(x,float)
    y = np.asarray(values,float).reshape(-1,len(x))
    n = len(y)
    out = dict(n=n,x=x.tolist(),slope=None,ci=[None,None],median=[],worst=[],pair=[],ok=[],short=1.)
    if not n:
        return out
    assert np.all(np.isfinite(y)) and (y>=0).all()
    idx = sample(n)
    m = np.vstack((med(y),med(y[idx],1)))
    ok = m>0
    if contamination is not None:
        s = np.asarray(contamination,float)
        assert s.shape==(n,len(x)+1) and np.isfinite(s).all() and np.min(s)>=0
        c = np.vstack((med(s),med(s[idx],1)))
        threshold = 10*np.maximum(c[:,:-1],c[:,1:])
        ok &= m>=threshold
        out.update(contamination=c[0].tolist(),threshold=threshold[0].tolist())
    # Vectorized least squares with the qualified mask recomputed on every draw.
    lx = np.log(x)
    xc = lx-(ok@lx/np.maximum(1,ok.sum(1)))[:,None]
    xc *= ok
    den = (xc**2).sum(1)
    valid = (ok.sum(1)>=2)&(den>0)&(n>=2)
    beta = (xc*np.log(np.where(ok,m,1.))).sum(1)/np.where(valid,den,1.)
    bv = beta[1:][valid[1:]]
    if valid[0]:
        out.update(slope=slope(x[ok[0]],m[0,ok[0]]),ci=quant(bv))
        assert abs(beta[0]-out["slope"])<1e-9
    out.update(median=m[0].tolist(),worst=y.max(0).tolist(),ok=ok[0].tolist(),
               pair=pairwise(x,m[0]),short=1-len(bv)/B)
    return out



def bootstrap(row,ix):
    cases=np.array([x["e"] for x in row["scores"]])
    runtime=np.array([row["timed"][str(c)]["ms"] for c in range(0,16,2)])
    resampled=cases[ix]
    return np.median(resampled,1),resampled.max(1),np.median(runtime[ix[:,:8]//2],axis=(1,2))

def paired(panel,refs):
    rows=panel["rows"]
    rng=np.random.default_rng(SEED)
    t=rng.integers(0,8,(B,8))*2
    o=rng.integers(0,8,(B,8))*2+1
    ix=np.vstack((np.r_[0:16:2,1:16:2],np.hstack([t,o])))
    eligible=[]; bad={}
    def key(x):
        s,m,k=x.split("|")
        return s,int(m),int(k)
    for k,row in rows.items():
        if k.startswith(("r64_","r96_","r128_","r192_")):continue
        failures=sum(bool(a.get("failed") or a["e"]>1) for a in row["scores"])
        if failures:bad[k]=failures
        else:eligible.append(k)
    eligible.sort(key=key)
    assert eligible
    vals=np.stack([bootstrap(rows[k],ix) for k in eligible])
    fd=np.array([k.startswith("fd|") for k in eligible])
    out=[]
    checks=np.array([max(x["half"],x["tail"]) for x in refs])
    sentinel=all(x["ok"] for x in panel["stability"].values())
    for arm in sorted(panel["settings"],key=lambda a:(panel["settings"][a]["rank"],a)):
        v=bootstrap(rows[arm],ix)
        head=np.array([s["e"] for s in rows[arm]["scores"]])
        assert np.all(np.isfinite(head))
        refbad=int(np.sum(checks>=np.minimum(1e-5,.01*head)))
        for idx,stat in enumerate(["median","worst"]):
            match=vals[:,idx]<=v[idx][None,:]
            def choose(test):
                masked=np.where(test,vals[:,2],np.inf)
                best=np.argmin(masked,axis=0)
                result=masked.min(axis=0)/v[2]
                valid=np.isfinite(result)
                z=best[0]
                return dict(solver=eligible[z] if valid[0] else None,ratio=result[0],ci=quant(result[1:][valid[1:]]),
                            lost=int((~valid[1:]).sum()),eligible=int(test[:,0].sum()),
                            error=vals[z,idx,0] if valid[0] else None,ms=vals[z,2,0] if valid[0] else None)
            original=choose(match&~fd[:,None])
            extra=choose(match)
            out.append(dict(arm=arm,stat=stat,target=v[idx][0],ms=v[2][0],e1=original,aug=extra,
                            refbad=refbad,qualified=sentinel and refbad==0))
    times=np.array([x["ms"] for row in rows.values() for x in row["timed"].values()])
    return dict(rows=out,stability=panel["stability"],stable=len(eligible),rejected=bad,stablefd=int(fd.sum()),
                slow=int((times>2*np.median(times,1)[:,None]).sum()),calls=times.size,
                tail=max(v["tail"] for v in refs),half=max(v["half"] for v in refs))

def development(r):
    D=r["dev"]
    numeric=lambda a:not a.get("failed") and a.get("valid",True) and a.get("e") is not None
    def ladder(x,labels,get):
        data=[[get(d,k) for k in labels] for d in D]
        ok=[v for v in data if all(numeric(a) for a in v)]
        return fit(x,[[a["e"] for a in v] for v in ok])
    full=lambda d,k:d["full"][k]
    def timefit(s):
        seq=P["steps"] if s=="cn" else P["steps"][:-1]
        key="cnerr" if s=="cn" else "fd_2560"
        def valid(d,t):
            x,y=full(d,f"{s}_{t}"),full(d,key)
            return numeric(x) and numeric(y) and y["e"]<.01*x["e"] and (s=="cn" or full(d,"fdref")["ok"])
        ok=[t for t in seq if all(valid(d,t) for d in D)]
        errors=[summary([a["e"] for d in D if numeric(a:=full(d,f"{s}_{t}"))]) for t in seq]
        return dict(steps=seq,errors=errors,used=ok,fit=ladder([.2/t for t in ok],[f"{s}_{t}" for t in ok],full) if ok else None,
                    check=max(full(d,key)["e"] for d in D))
    finer=r["kind"]=="fine"
    if not finer:
        space={n:summary([full(d,f"sp_{n}")["e"] for d in D]) for n in P["space"]}
        coarse={k:summary([a["e"] for d in D if numeric(a:=full(d,k))]) for k in D[0]["full"] if k.startswith(("cnab2","rk4","fdsp"))}
        fdN=[32,48,64,96]
        fd=ladder([1/n for n in fdN],[f"fdsp_{n}" for n in fdN],full)
    checks=lambda d:max(d["ref"]["tail"],d["ref"]["half"])
    ref=dict(half=max(d["ref"]["half"] for d in D),tail=max(d["ref"]["tail"] for d in D))
    def resolved(d,v):return checks(d)<min(.01*v["e"],1e-5)
    mesh=ladder([1/n for n in P["outputs"]],P["outputs"],lambda d,k:d["mesh"][str(k)])
    mesh["refbad"]=sum(any(not resolved(d,a) for a in d["mesh"].values()) for d in D)
    mesh["flat"]=mesh["ci"][0]>=-.1 and mesh["ci"][1]<=.1
    q3={}; steps=P["steps"]
    for width in P["R"]:
        for level,next_level in [("prod","tight"),("tight","check")]:
            tag=f"{width}_{level}"
            valid=[d for d in D if all(numeric(d["rows"][f"{width}_{l}_{t}"]) for l in [level,next_level] for t in steps)]
            y=[[d["dist"][f"{tag}_{t}"] for t in steps[1:]] for d in valid]
            s=[[d["dist"][f"{width}_{next_level}_{t}_cont"] for t in steps] for d in valid]
            q3[tag]=fit([.2/t for t in steps[:-1]],y,s)
    common=[d for d in D if all(numeric(d["rows"][f"{w}_{l}_{t}"]) for w in P["R"] for l in ("tight","check","prod") for t in steps[-2:])]
    q4={}
    for level in ["prod","tight"]:
        data=[[d["rows"][f"{w}_{level}_320"]["e"] for w in P["R"]] for d in common]
        q4[level]=fit(P["R"],data)
    if common:
        medians=np.asarray(q4["tight"]["median"])
        prev=med([[d["rows"][f"{w}_tight_160"]["e"] for w in P["R"]] for d in common])
        shifts=med([[d["dist"][f"{w}_check_320_cont"] for w in P["R"]] for d in common])
        change=np.abs(medians/prev-1); share=shifts/medians
        q4.update(change=change.tolist(),share=share.tolist(),
                  refbad=sum(not all(resolved(d,d["rows"][f"{w}_tight_320"]) for w in P["R"]) for d in common),
                  converged=bool(np.all((change<.01)&(share<.01))))
    else:q4.update(converged=False,change=[],share=[],refbad=len(D))
    q5={}
    for mode in ([] if finer else ["n","steps"]):
        for method in ["head","cn"]:
            sizes=P["outputs"] if mode=="n" else [64]*4
            ks=[40 if method=="head" else 160]*4 if mode=="n" else steps[:-1]
            rows=[[d["cost"][str(n)][f"{method}_{t}"] for n,t in zip(sizes,ks)] for d in D]
            for part in (["query","input","evolve","decode"] if method=="head" else ["query"]):
                cost=np.array([[[z[part]*1e3 for z in trials] for trials in row] for row in rows])
                per=med(cost,2)
                result=fit([n**3 for n in sizes] if mode=="n" else ks,per)
                rat=med(cost[:,:,0])/med(cost[:,:,-1])
                result.update(drift=float(np.maximum(rat,1/rat).max()),slow=int((cost>2*per[:,:,None]).sum()),
                              refbad=sum(any(not numeric(v[0]) or not resolved(d,v[0]) for v in row) for d,row in zip(D,rows)))
                q5[f"{mode}_{method}_{part}"]=result
    q6=fit([p**3 for p in P["quad"][:-1]],[[d["quad"][str(p)] for p in P["quad"][:-1]] for d in D if all(numeric(d["rows"][f"q{p}"]) for p in P["quad"])])
    q1={} if finer else dict(space=space,coarse=coarse,fd=fd,cn=timefit("cn"),fdtime=timefit("fd"),sensitivity=ladder([.2/k for k in [80,160,320]],["cn_80","cn_160","cn_320"],full))
    return dict(q1=q1,q2=mesh,q3=q3,q4=q4,q5=q5,q6=q6,
                tensor=r["tensor"],kmax=r["kmax"],ref=ref,invalid=sum(not v["valid"] for d in D for v in d["rows"].values()))

def main():
    name=sys.argv[1]
    r,a=A.verify(name)
    if r["kind"] in ("fine","verify"):
        result=development(r) if r["kind"]=="fine" else {}
        result["verification"]=[dict(half=y["check"]["half"],tail=y["check"]["tail"],space=y["check"]["space"],project=y["check"]["project"],old=y["original"]["e"],new=y["finer"]["e"]) for y in r["refined"]]
        result["repairs"]=sum(x["repairs"] for d in r["dev"] for x in d["rows"].values())
    elif r["kind"]=="dev":result=development(r)
    elif r["kind"]=="replay":result=dict(rows=r["control"],stability={l:y["stability"] for l,y in r["panels"].items()})
    else:result={k:paired(v,r["refs"]) for k,v in r["panels"].items()}
    path=A.HERE/"checks"/(r["kind"]+".json")
    path.parent.mkdir(exist_ok=True)
    body=json.dumps(clean(dict(audit=a,result=result)),indent=1,allow_nan=False)+"\n"
    if "--check" in sys.argv:assert path.read_text()==body
    else:path.write_text(body)
    print(a)
if __name__=="__main__":main()
