import json, sys, math
import numpy as np
root = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-18-joint-refinement/experiments/joint-refinement/runs/"
def load(att):
    r = json.load(open(root+att+"/archive/output/result.json"))
    held = r["held"]; menu = r["menu"]
    out = {}
    for key, spec in menu.items():
        if spec["kind"] not in ("model","full"): continue
        es, ts, ok = [], [], True
        for c in held:
            row = c["rows"][key]
            # own peak: max over frames per rep, median over reps
            peaks = [max(x) if x is not None else math.inf for x in row["errors"]]
            if any(p is None or not np.isfinite(p) for p in peaks) or not row["valid"]:
                ok = False
            es.append(sorted(peaks)[1] if len(peaks)==3 else np.median(peaks))
            ts.append(sorted(row["times"])[1])
        out[key] = dict(kind=spec["kind"], ok=ok, e=float(np.median(es)) if ok else None, t=float(np.median(ts)))
    return out, r
def pareto(cfgs):
    pts = sorted([(v["t"], v["e"], k) for k,v in cfgs.items() if v["ok"]], key=lambda x:(x[0],x[1],x[2]))
    fr, best = [], math.inf
    for t,e,k in pts:
        if e < best: fr.append((t,e,k)); best = e
    return fr
def fit(fr):
    x = np.log([e for _,e,_ in fr]); y = np.log([t for t,_,_ in fr])
    A = np.vstack([np.ones_like(x), x]).T
    b, a = np.linalg.lstsq(A, y, rcond=None)[0]
    s = -a
    es = [e for _,e,_ in fr]
    return s, 2**s, max(es)/min(es)
def price(fr, target):
    c = [t for t,e,_ in fr if e <= target]
    return min(c) if c else None
for att in sys.argv[1:]:
    cfg, r = load(att)
    print("=====", att, r["gpu"], r["decision"])
    fronts = {}
    for kind in ("model","full"):
        sub = {k:v for k,v in cfg.items() if v["kind"]==kind}
        fr = pareto(sub); fronts[kind]=fr
        s, mult, rng = fit(fr) if len(fr)>=2 else (None,None,None)
        print(kind, "front:", [(k, round(t*1e3,2), f"{e*100:.4g}%") for t,e,k in fr])
        print(f"  s={s:.4g} multiplier={mult:.4g} error-range={rng:.3g} ({'supported' if rng and rng>=2 else 'UNSUPPORTED'})" if s is not None else "  no fit")
        nbad = sum(1 for v in sub.values() if not v["ok"]); print("  excluded configs:", nbad, "of", len(sub))
    m, f = fronts["model"], fronts["full"]
    hi = min(max(e for _,e,_ in m), max(e for _,e,_ in f)); lo = max(min(e for _,e,_ in m), min(e for _,e,_ in f))
    for name, start in (("loose", hi), ("tight(A2)", 2*lo)):
        if hi >= 2*lo:
            pm = (price(m,start), price(m,start/2)); pf = (price(f,start), price(f,start/2))
            print(f"  shared {name}: {start*100:.4g}% -> {start*50:.4g}%  model {pm[0]*1e3:.4g}->{pm[1]*1e3:.4g} ms ratio {pm[1]/pm[0]:.3g} | full {pf[0]*1e3:.4g}->{pf[1]*1e3:.4g} ms ratio {pf[1]/pf[0]:.3g} | full faster at tight: {pf[1]<pm[1]}")
        else: print("  no shared halving")
