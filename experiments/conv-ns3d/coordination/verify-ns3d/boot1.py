import json, math, numpy as np
LANE = "/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns3d/experiments/conv-ns3d/v2"
cache = {}


def run(N, pk, arm, stat):
    if N not in cache:
        cache[N] = json.load(open(f"{LANE}/runs/pair{N}_1/archive/output/result.json"))
    p = cache[N]["panels"][pk]; rows = p["rows"]; S = p["settings"]
    stable = [k for k in rows if k not in S and not k.startswith("fd") and all(
        s.get("errors") and all(math.isfinite(x) for x in s["errors"]) and max(s["errors"][1:]) <= 1
        for s in rows[k]["scores"])]
    f = np.median if stat == "median" else np.max
    E = np.array([[max(s["errors"][1:]) for s in rows[k]["scores"]] for k in stable])
    Tm = np.array([[rows[k]["timed"][str(c)]["ms"] for c in range(0, 16, 2)] for k in stable])
    he = np.array([max(s["errors"][1:]) for s in rows[arm]["scores"]])
    hT = np.array([rows[arm]["timed"][str(c)]["ms"] for c in range(0, 16, 2)])
    rng = np.random.default_rng(20261211); B = 2000
    t = rng.integers(0, 8, (B, 8)); o = rng.integers(0, 8, (B, 8)) * 2 + 1
    ix = np.hstack([t * 2, o])
    cs = f(E[:, ix], axis=2)
    ct = np.median(Tm[:, t, :].reshape(len(stable), B, -1), axis=2)
    hs = f(he[ix], axis=1); ht = np.median(hT[t].reshape(B, -1), axis=1)
    m = cs <= hs[None]; best = np.where(m, ct, np.inf).min(0); r = best / ht; ok = np.isfinite(r)
    print(N, pk, arm, stat, "ci=[%.3f, %.3f]" % tuple(np.percentile(r[ok], [2.5, 97.5])), "lost", int((~ok).sum()))


for a in [(128, "128_20", "r128_head", "median"), (128, "128_20", "r128_head", "worst"),
          (96, "96_5", "r192_head", "worst"), (64, "64_5", "r64_head", "median"), (128, "128_5", "r128_head", "median")]:
    run(*a)
