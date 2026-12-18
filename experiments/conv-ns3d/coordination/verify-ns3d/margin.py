import json, math, numpy as np
LANE="/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns3d/experiments/conv-ns3d/v2"
delta={64:1.05e-6,96:1.08e-6,128:1.08e-6}
worst=[]
for N in (64,96,128):
    d=json.load(open(f"{LANE}/runs/pair{N}_1/archive/output/result.json"))
    for pk,p in d["panels"].items():
        rows=p["rows"]; S=p["settings"]
        stable=[k for k in rows if k not in S and all(s.get("errors") and all(math.isfinite(x) for x in s["errors"]) and max(s["errors"][1:])<=1 and s.get("failed") is None for s in rows[k]["scores"])]
        E={k:np.array([max(s["errors"][1:]) for s in rows[k]["scores"]]) for k in stable}
        T={k:float(np.median(np.concatenate([rows[k]["timed"][str(c)]["ms"] for c in range(0,16,2)]))) for k in stable}
        for h in S:
            he=np.array([max(s["errors"][1:]) for s in rows[h]["scores"]])
            for f in (np.median,np.max):
                tgt=f(he)
                el=[k for k in stable if f(E[k])<=tgt]; win=min(el,key=lambda k:T[k])
                m_win=(tgt-f(E[win]))/delta[N]
                cheaper=[k for k in stable if T[k]<T[win]]
                m_ch=min(((f(E[k])-tgt)/delta[N] for k in cheaper),default=float('inf'))
                worst.append((min(m_win,m_ch),N,pk,h,f.__name__,m_win,m_ch))
worst.sort()
for w in worst[:6]: print(w)
