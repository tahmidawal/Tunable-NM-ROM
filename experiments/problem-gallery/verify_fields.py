"""Offline checks on all phase-space illustrations, independent of the JAX decoder."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from audit import background, load, plan
from signal_check import factors, velocity

D=Path(__file__).resolve().parent

def verify(tag,panel):
    c=plan[tag]
    source=D/panel['folder']
    res=load(source/'result.json')
    vp=D.parent/'vlasov4d/runs'
    if tag=='beam':
        n,m=c['ref']
        paths=[D/'beam/weights.npz']
    else:
        n=m=c['side']
        paths=[vp/c['ck']/'weights.npz',vp/c['acc']/'output/weights.npz']
    banks=[]
    for path,digest in zip(paths,c['hashes'],strict=True):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with np.load(path) as w:
            banks.append(factors(w,tag,n,m,c['width']))
    bg=background(tag,m)
    maxima={'slice':0.,'density':0.}
    counts={'slice':0,'density':0}
    def compare(key,calc,saved):
        np.testing.assert_allclose(calc,saved,atol=1e-10,rtol=0)
        maxima[key]=max(maxima[key],float(np.max(np.abs(calc-saved))))
        counts[key]+=1
    for i in range(len(res['rows'])):
        with np.load(source/f'case{i}.npz') as z:
            ii=int(z['slice_index'])
            for arm,bank,*_ in res['arms']:
                X,V,core=banks[bank]
                with np.load(source/f'{arm}{i}.npz') as checkpoint:
                    W=checkpoint['W']
                cut=z[arm]
                density=z[arm+'_rho']
                dense=z[arm+'_dense'] if tag!='beam' else density
                step=len(W)//len(cut)
                assert len(W)==len(dense)==step*len(cut)
                for j,w in enumerate(W):
                    Y=velocity(V,core,w)
                    rho=((X@Y.sum(axis=1)).reshape(n,n)+bg.sum())*(12/m)**2
                    compare('density',rho,dense[j])
                    if (j+1)%step==0:
                        q=j//step
                        np.testing.assert_allclose(rho,density[q],atol=1e-10,rtol=0)
                        compare('slice',X[::n]@Y[:,ii::m]+bg[:,ii],cut[q])
    return dict(frames=counts,maximum_absolute_gap=maxima)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    panels=load(D/'checks/audit.json')['panels']
    data={t:verify(t,panels[t]) for t in ['landau','stream','beam']}
    text=json.dumps(data,indent=2,allow_nan=False)+'\n'
    print(text,end='')
    path=D/'checks/fields.json'
    if args.check:assert path.read_text()==text
    else:path.write_text(text)
