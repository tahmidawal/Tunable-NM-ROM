"""Independent re-implementation of the DESIGN-v2 matching rule from raw result.json files."""
import json, math, sys
import numpy as np

LANE = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns3d/experiments/conv-ns3d/v2"
STRICT = "--strict" in sys.argv  # also exclude 'score'-flagged / failed cases (lane behaviour)
BOOT = "--boot" in sys.argv
ROW = {"cnab2": 0, "rk4": 1, "fd": 2}


def key(k):
    s, n, st = k.split("|")
    return (s, int(n), int(st))


def tstat(row, cases):
    return float(np.median(np.concatenate([np.asarray(row["timed"][str(c)]["ms"], float) for c in cases])))


out = []
for N in (64, 96, 128):
    d = json.load(open(f"{LANE}/runs/pair{N}_1/archive/output/result.json"))
    assert d["backend"] == "gpu" and d["precision"] == "highest"
    for pk, p in d["panels"].items():
        rows = p["rows"]
        heads = [k for k in rows if k in p["settings"]]
        cands = [k for k in rows if k not in p["settings"]]
        stable = []
        flagged_only = []
        for k in cands:
            es = []
            for s in rows[k]["scores"]:
                ev = s.get("errors")
                e = max(ev[1:]) if ev and all(math.isfinite(x) for x in ev) else float("nan")
                es.append(e)
            ok_reg = all(math.isfinite(e) and e <= 1 for e in es)
            if k.startswith("fd"):
                ok_reg = ok_reg and not any(s.get("failed") == "CG" for s in rows[k]["scores"])
            ok_lane = ok_reg and not any(s.get("failed") for s in rows[k]["scores"])
            if ok_reg and not ok_lane:
                flagged_only.append(k)
            if (ok_lane if STRICT else ok_reg):
                stable.append(k)
        stable.sort(key=key)
        E = {k: np.array([max(s["errors"][1:]) for s in rows[k]["scores"]]) for k in stable}
        T = {k: tstat(rows[k], range(0, 16, 2)) for k in stable}
        for h in sorted(heads, key=lambda a: (p["settings"][a]["rank"], a)):
            he = np.array([s["e"] for s in rows[h]["scores"]])
            assert np.allclose(he, [max(s["errors"][1:]) for s in rows[h]["scores"]])
            ht = tstat(rows[h], range(0, 16, 2))
            for stat, f in (("median", np.median), ("worst", np.max)):
                tgt = f(he)
                res = {}
                for menu in ("E1", "A1"):
                    best = None
                    for k in stable:
                        if menu == "E1" and k.startswith("fd"):
                            continue
                        if f(E[k]) <= tgt and (best is None or T[k] < T[best]):
                            best = k
                    res[menu] = (best, f(E[best]) if best else None, T[best] if best else None,
                                 T[best] / ht if best else None)
                rec = dict(grid=N, panel=pk, arm=h, steps=p["settings"][h]["steps"], stat=stat, head_e=tgt,
                           head_ms=ht, e1=res["E1"], a1=res["A1"])
                if BOOT:
                    rng = np.random.default_rng(20261211)
                    B = 2000
                    t = rng.integers(0, 8, (B, 8)) * 2
                    o = rng.integers(0, 8, (B, 8)) * 2 + 1
                    ix = np.hstack([t, o])
                    hE = he[ix]; hs = f(hE, axis=1)
                    hT = np.array([float(np.median(np.concatenate([rows[h]["timed"][str(c)]["ms"] for c in tt]))) for tt in t])
                    ratios = []
                    lost = 0
                    keys = [k for k in stable if not k.startswith("fd")]
                    cs = np.stack([f(E[k][ix], axis=1) for k in keys])
                    ct = np.stack([[float(np.median(np.concatenate([rows[k]["timed"][str(c)]["ms"] for c in tt]))) for tt in t] for k in keys])
                    for b in range(B):
                        m = cs[:, b] <= hs[b]
                        if not m.any():
                            lost += 1; continue
                        ratios.append(ct[m, b].min() / hT[b])
                    rec["ci"] = (np.percentile(ratios, 2.5), np.percentile(ratios, 97.5), lost)
                out.append(rec)
        if flagged_only:
            print(f"# {N} {pk}: stable-by-registered-rule but 'failed'-flagged: {flagged_only}", file=sys.stderr)

for r in out:
    b, be, bt, ratio = r["e1"]
    a = r["a1"]
    ci = f" ci=[{r['ci'][0]:.3f},{r['ci'][1]:.3f}] lost={r['ci'][2]}" if "ci" in r else ""
    print(f"{r['grid']:4d} {r['panel']:6s} {r['arm']:18s} {r['steps']:3d} {r['stat']:6s} head={r['head_e']:.3g} "
          f"{r['head_ms']:.3f}ms | E1 {b} {be:.3g} {bt:.3f}ms x{ratio:.3f} | A1 {a[0]} x{a[3]:.3f}{ci}")
json.dump(out, open("/tmp/claude-1002/-home-tahmid-Dev-Tunable-NM-ROM-Claude--claude-worktrees-bridge-cse-01QMvC1UsjZUiJvf3fLU3YPC/51c340ae-8fd4-5028-91a3-0f3086bf4525/scratchpad/verify-ns3d/mine%s.json" % ("_strict" if STRICT else ""), "w"), default=str)
