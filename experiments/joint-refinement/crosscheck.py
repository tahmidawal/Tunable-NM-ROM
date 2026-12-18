"""Independent check of the headline estimates from per-invocation arrays.

Use elementary sorted lists and least squares, without the vectorized front,
rate, quantile or overlap routines in fits.py. No extra physical solves.
"""
import json
import math
from pathlib import Path
from statistics import median

import numpy as np


def slope(xs,ys):
    if len(xs)<2:
        return None
    design = np.column_stack((np.ones(len(xs)),np.log(xs)))
    return -np.linalg.lstsq(design,np.log(ys),rcond=None)[0][1]


def confirm(expected,values):
    if expected["point"] is None:
        assert values[0] is None
    else:
        assert math.isclose(expected["point"],values[0],rel_tol=1e-9,abs_tol=1e-11)
    present = sorted(v for v in values[1:] if v is not None)
    assert expected["missing"]==len(values)-1-len(present)
    if not present:
        assert expected["ci"] is None
        return
    for frac,bound in zip((.025,.975),expected["ci"]):
        t = frac*(len(present)-1)
        i = math.floor(t)
        q = present[i]+(t-i)*(present[math.ceil(t)]-present[i])
        assert math.isclose(q,bound,rel_tol=1e-9,abs_tol=1e-11),(q,bound)


def check(r,est,plan):
    n = len(r["held"])
    rng = np.random.default_rng(plan["seed"])
    draws = [range(n),*rng.choice(n,size=(plan["bootstrap"],n),replace=True).tolist()]
    menus = []
    for group in ("model","full"):
        paired = []
        costs,errors,widths = {},{},{}
        for key,spec in r["menu"].items():
            if spec["kind"]!=group:
                continue
            rows = [c["rows"][key] for c in r["held"]]
            if any(any(a["failures"]) or any(not z or max(z)>1 for z in a["errors"]) for a in rows):
                continue
            errors[key] = [median(max(z) for z in a["errors"]) for a in rows]
            costs[key] = [median(a["times"]) for a in rows]
            widths[key] = spec.get("width")
        orders,rates,factors = [],[],[]
        for i,ids in enumerate(draws):
            points = sorted((median(costs[k][j] for j in ids),median(errors[k][j] for j in ids),k) for k in costs)
            if group=="model":
                orders.append(slope([widths[k] for _,_,k in points],[e for _,e,_ in points]))
            kept = []
            for pt in points:
                if not kept or pt[1]<kept[-1][1]:
                    kept.append(pt)
            if i==0:
                assert [k for _,_,k in kept]==est["groups"][group]["time"]["keys"]
            paired.append((kept,points))
            s = slope([e for _,e,_ in kept],[t for t,_,_ in kept])
            rates.append(s)
            factors.append(2**s if s is not None and kept[0][1]>=2*kept[-1][1] else None)
        if group=="model":
            confirm(est["groups"][group]["width"],orders)
        confirm(est["groups"][group]["time"]["slope"],rates)
        confirm(est["groups"][group]["time"]["factor"],factors)
        menus.append(paired)
    for rule in ("common","tight"):
        ratios = {"model":[],"full":[]}
        for i,((m,mm),(f,ff)) in enumerate(zip(*menus)):
            low = max(m[-1][1],f[-1][1])
            high = min(m[0][1],f[0][1])
            start = (high if rule=="common" else low*2) if high>=low*2 else None
            if i==0:
                assert start==est[rule]["start"]
            for name,points in (("model",mm),("full",ff)):
                if start is None:
                    ratios[name].append(None)
                    continue
                # Look up both prices over all valid configurations, including
                # dominated ones. Front restriction should give the same result.
                prices = [min(t for t,e,k in points if e<=lim) for lim in (start,start/2)]
                if i==0:
                    assert prices==est[rule][name]["seconds"]
                ratios[name].append(prices[1]/prices[0])
        for name,series in ratios.items():
            confirm(est[rule][name],series)


if __name__=="__main__":
    report = json.loads(Path("checks/fits.json").read_text())
    for key,est in report["panels"].items():
        run = Path("runs")/est["job"]["attempt"]
        check(json.loads((run/"archive/output/result.json").read_text()),est,report["plan"])
        print("Independent width, time and shared-target estimates agree",key,flush=True)
    from accept import corrected_result
    r = json.loads(Path("runs/b3_2/archive/output/result.json").read_text())
    check(r,report["dual"]["original"],report["plan"])
    check(corrected_result(r),report["dual"]["corrected"],report["plan"])
    print("Both A5 fits agree")
