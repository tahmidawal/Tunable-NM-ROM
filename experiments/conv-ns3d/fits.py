"""Case-level fits from reverified production attempts only. See DESIGN.md."""
import json
import math
import numpy as np
import accept as A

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


def q1(core, mesh):
    spatial = []
    for n in P["space"]:
        e = summary([c["space"][str(n)]["e"] for c in mesh])
        spatial.append(dict(N=n,cutoff=math.ceil(n/3)-1,**e))
    time = []
    for k in P["steps"]:
        obs = [c["time"][str(k)] for c in core]
        time.append(dict(k=k,fail=sum(not o["reference_ok"] for o in obs),**summary([o["e"] for o in obs])))
    keep = [v["k"] for v in time if not v["fail"]]
    q = fit([P["T"]/k for k in keep],[[c["time"][str(k)]["e"] for k in keep] for c in core]) if keep else None
    last = keep[-3:]
    sensitivity = fit([P["T"]/k for k in last],[[c["time"][str(k)]["e"] for k in last] for c in core]) if len(last)==3 else None
    candidates = []
    for s in ("cnab2","rk4"):
        for n in P["comparators"]:
            for k in P[s]:
                obs = [c["classical"][f"{s}_{n}_{k}"] for c in core]
                valid = [x["e"] for x in obs if x["reference_ok"]]
                candidates.append(dict(method=s,N=n,k=k,fail=len(obs)-len(valid),above_one=sum(e>1 for e in valid),
                                       nonfinite=sum(x.get("failed")=="nonfinite" for x in obs),rejected=sum(x.get("failed")=="score" for x in obs),**summary(valid)))
    return dict(space=spatial,time=time,fit=q,steps=keep,comparators=candidates,sensitivity=sensitivity,
                refmax=max(c["reference"]["e"] for c in core))


def q2(mesh):
    rows = []
    for n in P["meshes"]:
        vals = [c["mesh"][str(n)] for c in mesh]
        rows.append(dict(N=n,tail=max(max(v["tail"]) for v in vals),
                         gap=max(v["reference"]["e"] for v in vals),
                         initial=med([v["model"]["errors"][0] for v in vals]),
                         **summary([v["model"]["e"] for v in vals])))
    good = [c for c in mesh if all(v["model"]["valid"] and v["model"]["reference_ok"] for v in c["mesh"].values())]
    f = fit([1/n for n in P["meshes"]],[[c["mesh"][str(n)]["model"]["e"] for n in P["meshes"]] for c in good])
    sizes = P["meshes"][1:]
    sensitivity = fit([1/n for n in sizes],[[c["mesh"][str(n)]["model"]["e"] for n in sizes] for c in good])
    f["flat"] = f["ci"][0] is not None and -.1<=f["ci"][0]<=f["ci"][1]<=.1
    return dict(mesh=rows,fit=f,sensitivity=sensitivity,tail_pass=all(x["tail"]<1e-5 for x in rows if x["N"]>=128))


def q3(core):
    rows = []
    steps = P["steps"]
    for r in P["widths"]:
        for lev,ctrl in (("prod","tight"),("tight","control")):
            good = [c for c in core if all(c["runs"][f"{r}_{k}_{l}"]["valid"] for k in steps for l in (lev,ctrl))]
            d = [[c["differences"][f"{r}_{k}_{lev}"] for k in steps[1:]] for c in good]
            s = [[c["runs"][f"{r}_{k}_{lev}"]["contamination"] for k in steps] for c in good]
            f = fit([P["T"]/k for k in steps[:-1]],d,s)
            if good:
                arr = np.asarray(d)
                f["pair"] = [float(np.median(np.log2(a/b))) if np.all((a>0)&(b>0)) else None
                             for a,b in zip(arr.T[:-1],arr.T[1:])]
            rows.append(dict(r=r,level=lev,**f))
    return rows


def q4(core):
    a,b = P["steps"][-2:]
    good = [c for c in core if all(c["runs"][f"{r}_{k}_{l}"]["valid"] and c["runs"][f"{r}_{k}_{l}"]["reference_ok"]
                                  for r in P["widths"] for k,l in ((a,"tight"),(b,"tight"),(b,"control")))]
    rows,errors = [],[]
    for r in P["widths"]:
        for l in ("prod","tight"):
            for k in P["steps"]:
                v = [c["runs"][f"{r}_{k}_{l}"] for c in core]
                errors.append(dict(r=r,k=k,level=l,**summary([x["e"] for x in v if x["valid"] and x["reference_ok"]])))
        if good:
            m = med([c["runs"][f"{r}_{b}_tight"]["e"] for c in good])
            prior = med([c["runs"][f"{r}_{a}_tight"]["e"] for c in good])
            shift = med([c["differences"][f"{r}_{b}_tight"] for c in good])
            s = med([c["runs"][f"{r}_{b}_tight"]["contamination"] for c in good])
            rows.append(dict(r=r,e=m,change=abs(m-prior)/m,distance=shift,solver=s/m,ok=abs(m-prior)<.01*m and s<.01*m))
    f = fit(P["widths"],[[c["runs"][f"{r}_{b}_tight"]["e"] for r in P["widths"]] for c in good])
    return dict(anchors=rows,total=errors,fit=f,converged=len(good)>=2 and all(x["ok"] for x in rows))


def q5(mesh):
    rows = []
    for axis in ("n","steps"):
        for method in ("fom","model"):
            k = 20 if method=="model" else 160
            pts = [(n,k) for n in P["meshes"]] if axis=="n" else [(64,t) for t in P["cost_steps"]]
            x = [n**3 if axis=="n" else t for n,t in pts]
            def obs(c,n,t):
                return [o[f"{method}_{t}"] for o in c["mesh"][str(n)]["timing"]]
            good = [c for c in mesh if all(o.get("valid",True) for n,t in pts for o in obs(c,n,t))]
            if not good:
                rows.append(dict(axis=axis,method=method,n=0))
                continue
            panel = [[obs(c,n,t) for n,t in pts] for c in good]
            def data(key):
                return np.asarray([[[o[key] for o in block] for block in case] for case in panel])
            times = data("query")
            drift = np.max(med(times)[:,[0,-1]],axis=1)/np.min(med(times)[:,[0,-1]],axis=1)
            fails = int(np.sum(~data("reference_ok").astype(bool)))
            for stage in (["query"] if method=="fom" else ["input","evolve","decode","query"]):
                arr = data(stage)
                m = med(arr,2)
                f = fit(x,m)
                rows.append(dict(axis=axis,method=method,stage=stage,drift=drift.tolist(),ref_fail=fails,
                                 descriptive=bool(fails or np.max(drift)>1.1),outliers=int(np.sum(arr>2*m[:,:,None])),
                                 calls=arr.size,errors=med(med(data("e"),2)).tolist(),**f))
    return rows


def q6(core):
    grid = P["quad"][:-1]
    good = [c for c in core if all(c["runs"][key]["valid"] for key in ["64_20_tight"]+[f"q{p}" for p in grid])]
    f = fit([p**3 for p in grid],[[c["quad"][str(p)]["finest"] for p in grid] for c in good])
    return dict(fit=f,adjacent=[summary([c["quad"][str(p)]["next"] for c in good]) for p in grid])


def main():
    inventory, data = {},{}
    for a in A.PROD:
        rec,res = A.verify(a)
        assert rec==A.load(A.record(a))
        def model_scores(c):
            if "runs" in c:
                return list(c["runs"].values())
            return ([v["model"] for v in c["mesh"].values()]+
                    [item for v in c["mesh"].values() for row in v["timing"]
                     for name,item in row.items() if name.startswith("model")])
        checks = [v for c in res["cases"] for v in model_scores(c)]
        assert len(checks)==rec["rollouts"]
        inventory[a] = dict(**rec,setup=res["setup"],model_gap=max(x["replay"] for x in checks))
        data[a] = res["cases"]
        inventory[a]["reference_steps"] = res["config"][res["kind"]]["ref"]
    core,mesh,repeat = data["core2"],data["mesh1"],data["mesh2"]
    for c,m,r in zip(core,mesh,repeat):
        assert c["params"]==m["params"]==r["params"]
    change = max(abs(m["mesh"][str(n)]["model"]["e"]-r["mesh"][str(n)]["model"]["e"])
                 for m,r in zip(mesh,repeat) for n in P["meshes"])
    charges = [p.read_text().strip().split("|") for p in sorted((A.HERE/"runs").glob("*/accounting.txt"))]
    assert len({x[0] for x in charges})==len(charges)
    assert {x[1] for x in charges}=={"n3_"+a for a in A.PROD+["core1"]}
    attempts = []
    for job,name,state,seconds,code,tres,folder in charges:
        run = A.HERE/"runs"/name.removeprefix("n3_")
        assert "gres/gpu=1" in tres and folder==A.NS+"/"+run.name
        if run.name in inventory:
            continue
        d = run/"archive"
        assert state=="FAILED" and (run/"removed.txt").read_text().split()==[folder,job,A.sha(d/"ARCHIVE.sha256")]
        for path,h in A.manifest(d,"ARCHIVE.sha256").items():
            assert A.sha(d/path)==h
        err = (d/f"logs/{job}.err").read_text()
        assert "classical" in err and "full_score" in err
        attempts.append(dict(job=job,attempt=run.name,seconds=int(seconds),gap=float(err.split("AssertionError:")[-1])))
    total = sum(int(x[3]) for x in charges)
    assert total <= 40*3600
    report = dict(inventory=inventory,charges=charges,failed=attempts,seconds=total,plan=P,bootstrap=B,seed=SEED,
                  q1=q1(core,mesh),q2=q2(mesh),q3=q3(core),q4=q4(core),q5=q5(mesh),q6=q6(core),
                  confirmation=dict(cost=q5(repeat),mesh=q2(repeat),model_error_change=change))
    (A.HERE/"checks/fits.json").write_text(json.dumps(clean(report),sort_keys=True,allow_nan=False,indent=1)+"\n")
    print("Fitted",list(inventory),total,"GPU-seconds")


if __name__=="__main__":
    main()
