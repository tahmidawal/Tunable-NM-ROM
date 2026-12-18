import json,numpy as np,sys
d=json.load(open(sys.argv[1]))
rows=d['rows']
keys=list(rows[0]['results'].keys())
tab={}
for k in keys:
    T=[];E=[];Eo=[];S=[]
    for r in rows:
        x=r['results'][k]
        t=np.array(x['times']); T.append(np.median(t,axis=0))
        s=np.array(x['scores'][0]); E.append(s.max()); Eo.append(max(s[3],s[7]))
        assert all(np.array_equal(np.array(x['scores'][0]),np.array(q)) for q in x['scores'])
    T=np.array(T);E=np.array(E);Eo=np.array(Eo)
    tab[k]=(np.median(T,axis=0),E,Eo,T[:,0])
for k,(t,E,Eo,_) in sorted(tab.items(),key=lambda kv:kv[1][0][0]):
    print(f"{k:22s} tot={t[0]*1e3:9.2f} enc={t[1]*1e3:7.2f} sol={t[2]*1e3:8.2f} dec={t[3]*1e3:7.2f}  med={np.median(E)*100:.4f}% worst={E.max()*100:.4f}%  out med={np.median(Eo)*100:.4f} worst={Eo.max()*100:.4f}")
import pickle;pickle.dump(tab,open('tab.pkl','wb'))
