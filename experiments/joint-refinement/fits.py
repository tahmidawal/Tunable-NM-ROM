"""Paired finite-menu cost laws. Everything here uses only case records."""
import numpy as np


def band(values):
    # Row zero always contains the original cohort.
    points = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                ci=np.percentile(points,[2.5,97.5]).tolist() if len(points) else None,
                missing=len(values)-1-len(points))


def rate(x,y,keep):
    # Negative slope of log y versus log x, per bootstrap draw.
    n = np.maximum(1,keep.sum(axis=1,keepdims=True))
    a = np.log(np.where(keep,x,1.))
    b = np.log(np.where(keep,y,1.))
    dx = (a-a.sum(axis=1,keepdims=True)/n)*keep
    dy = (b-b.sum(axis=1,keepdims=True)/n)*keep
    denom = (dx*dx).sum(axis=1)
    return np.divide(-(dx*dy).sum(axis=1),denom,out=np.full(len(dx),np.nan),where=denom>1e-25)


def front(errors,cost,valid,uncertainty=None):
    """Input columns sorted by identifier. Sort first by cost, break ties by error."""
    active = valid[None,:] & np.isfinite(cost) & (cost>0) & np.isfinite(errors) & (errors>0)
    e = np.where(active,errors,np.inf)
    index = np.lexsort((e,np.where(active,cost,np.inf)),axis=1)
    ordered = np.take_along_axis(e,index,axis=1)
    best_before = np.minimum.accumulate(np.pad(ordered,((0,0),(1,0)),constant_values=np.inf),axis=1)[:,:-1]
    take = ordered < best_before
    if uncertainty is not None:
        # A1 sensitivity. Only an accepted point resets the comparison.
        best = ordered[:,0].copy()
        for i in range(1,ordered.shape[1]):
            now = ordered[:,i]
            take[:,i] = np.isfinite(now) & (now < .99*best) & (now < best-2*uncertainty)
            best = np.where(take[:,i],now,best)
    keep = np.zeros_like(take)
    np.put_along_axis(keep,index,take,axis=1)
    slope = rate(errors,cost,keep)
    hi = np.max(np.where(keep,errors,0),axis=1)
    lo = np.min(np.where(keep,errors,np.inf),axis=1)
    with np.errstate(over="ignore"):
        multiplier = np.where(hi>=2*lo,np.exp2(slope),np.nan)
    summary = dict(indices=index[0,take[0]].tolist(),slope=band(slope),factor=band(multiplier))
    return summary,(hi,lo,errors,cost,keep)


def common(m,f,tight=False):
    high = np.minimum(m[0],f[0])
    low = np.maximum(m[1],f[1])
    eligible = high >= 2*low
    start = 2*low if tight else high
    def empirical(panel):
        _,_,e,t,mask = panel
        def price(limit):
            return np.min(np.where(mask & (e<=limit[:,None]),t,np.inf),axis=1)
        before, after = price(start), price(start/2)
        with np.errstate(invalid="ignore"):
            ratio = np.where(eligible,after/before,np.nan)
        return dict(**band(ratio),seconds=[float(before[0]),float(after[0])] if eligible[0] else [])
    return dict(start=float(start[0]) if eligible[0] else None,model=empirical(m),full=empirical(f))


def summarize(r, plan):
    cases, menu = r["held"],r["menu"]
    N = len(cases)
    samples = np.vstack((np.arange(N),np.random.default_rng(plan["seed"]).integers(N,size=(plan["bootstrap"],N))))
    errors_ref = np.array([c["truth"]["eps"] for c in cases])
    ref_failed = sum(not c["truth"]["ok"] for c in cases)
    out = dict(reference=dict(failed=ref_failed,max=float(errors_ref.max()),median=float(np.median(errors_ref))),
               groups={},decision=r["decision"],audit={k:v for k,v in r["audit"].items() if k!="controls"})
    out["audit"].update(rejected=0,nonfinite=0,largest_relative=0.)
    out["audit"]["held_controls"] = {}
    for model in (True,False):
        controls = [v for k,v in r["audit"]["controls"].items()
                    if k.startswith("held1_rows_") and k.startswith("held1_rows_R")==model]
        out["audit"]["held_controls"]["model" if model else "full"] = dict(
            count=len(controls), rejected=sum(min(v)>1e-8 for v in controls),
            swap=min(v[0] for v in controls),shift=min(v[1] for v in controls))
    out["reference"]["diagnostics"] = {k:[float(min(c["truth"][k] for c in cases)),float(max(c["truth"][k] for c in cases))]
          for k in ("space","time","tail","velocity","order") if k in cases[0]["truth"]}
    comparisons = []
    for group in ["model","full"]:
        names = sorted(k for k,s in menu.items() if s["kind"]==group)
        valid,rows,errors,times,iters,steps = [],{},{},{},{},{}
        for key in names:
            spec = menu[key]
            arr = [c["rows"][key] for c in cases]
            e = np.array([a["e"] for a in arr],dtype=float)
            t = np.array([a["times"] for a in arr])
            it = np.array([a["iterations"] for a in arr])
            tmed = np.median(t,axis=1)
            fail = sum(not a["valid"] for a in arr)
            divergent = [b for a in arr for b in a.get("rejected",[])]
            nonfinite = sum(a["errors"].count(None) for a in arr)-len(divergent)
            out["audit"]["rejected"] += len(divergent)
            out["audit"]["nonfinite"] += nonfinite
            for b in divergent:
                rel = np.max(np.abs(np.subtract(b["primary"],b["second"])))/max(b["primary"])
                out["audit"]["largest_relative"] = max(out["audit"]["largest_relative"],float(rel))
            ok = fail==0
            valid.append(ok)
            timed = np.median(tmed)
            middle = np.median(e)
            eps = int(np.sum(e<=10*errors_ref))
            row = dict(**spec,key=key,error=float(middle) if np.isfinite(middle) else None,
                       worst=float(e.max()) if np.isfinite(e).all() else None, seconds=float(timed),
                       iterations=float(np.median(np.median(it,axis=1))),failed=fail,
                       rejected=len(divergent),nonfinite=nonfinite,
                       flagged=sum(x!=0 for a in arr for x in a["failures"]),
                       over=sum(max(x)>1 for a in arr for x in a["errors"] if x is not None),
                       timing_outliers=int((t>2*tmed[:,None]).sum()),outliers=int((e>3*middle).sum()),
                       ref_close=eps,provisional=bool(eps or ref_failed))
            if group=="model":
                row.update(r["tables"][f"{spec['width']}_{spec['rule']}"])
            rows[key] = row
            errors[key] = e
            times[key] = tmed
            iters[key] = np.median(it,axis=1)
            steps[key] = np.full(N,spec["steps"])
        valid = np.asarray(valid)
        def resample(values):
            return np.median(np.stack(list(values.values()),axis=1)[samples],axis=1)
        E = resample(errors)
        result = dict(rows=rows)
        for label, values in (("time",times),("steps",steps),("iterations",iters)):
            summary, detail = front(E,resample(values),valid)
            summary["keys"] = [names[i] for i in summary.pop("indices")]
            summary["provisional"] = any(rows[key]["provisional"] for key in summary["keys"])
            result[label] = summary
            if label=="time":
                comparisons.append(detail)
                alt,_ = front(E,resample(values),valid, np.median(errors_ref[samples],axis=1))
                alt["keys"] = [names[i] for i in alt.pop("indices")]
                alt["provisional"] = any(rows[key]["provisional"] for key in alt["keys"])
                result["sensitivity"] = alt
        if group=="model":
            widths = np.asarray([menu[key]["width"] for key in names])
            keep = valid[None,:] & np.isfinite(E) & (E>0)
            result["width"] = band(rate(widths,E,keep))
            result["provisional"] = any(rows[key]["provisional"] for key in names if not rows[key]["failed"])
            order = result["order"] = [names[i] for i in np.argsort(widths)]
            for a,b in zip(order,order[1:]):
                if rows[a]["failed"] or rows[b]["failed"]:
                    continue
                rows[b]["ratio"] = rows[b]["error"]/rows[a]["error"]
                rows[b]["time_ratio"] = rows[b]["seconds"]/rows[a]["seconds"]
                rows[b]["adjacent_p"] = -np.log(rows[b]["ratio"])/np.log(rows[b]["width"]/rows[a]["width"])
                if rows[b]["ratio"]>.95:
                    rows[b]["worse"] = int((errors[b]>errors[a]).sum())
            last = order[-1]
            for key in ("double","finer"):
                a = [c["rows"][key] for c in cases]
                fail = sum(not v["valid"] for v in a)
                data = result[key] = dict(failed=fail,rule=menu[key]["rule"],steps=menu[key]["steps"])
                if not fail and not rows[last]["failed"]:
                    data.update(gap=float(np.median(np.array([v["gap"] for v in a])/errors[last])),
                                error=float(np.median([v["e"] for v in a])),
                                provisional=bool(rows[last]["provisional"] or
                                                 np.any([v["e"] for v in a]<=10*errors_ref)))
        out["groups"][group] = result
    out["common"] = common(*comparisons)
    out["tight"] = common(*comparisons,tight=True)
    return out
