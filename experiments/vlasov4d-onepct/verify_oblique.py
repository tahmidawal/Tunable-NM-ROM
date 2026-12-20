"""Replay coupled waves with NumPy, without loading any JAX simulation modules."""
import re
from pathlib import Path
import numpy as np
from audit import axis,interp,sha,background
from verify_model import block_score
from verify_dim import sample,relative,modes
from matched import panel


def xy(d,n):
    r=np.ones((d,d))
    for i in range(1,d): r[i,i]=-1
    z=np.indices((n,)*d).reshape(d,-1).T@r.T*(2*np.pi/n)
    return np.column_stack((np.cos(z),np.sin(z)))


def values(bank,d,n):
    V=interp(bank['V'],n)
    labels='ijk'[:d]
    targets='abc'[:d]
    expr='wx'+labels+','+','.join(a+b for a,b in zip(targets,labels))+'->wx'+targets
    return np.einsum(expr,bank['core'],*([V]*d),optimize=True).reshape(len(bank['core']),-1)


def parameters(r,d,group):
    seed=r['seeds'][str(d)][group]
    assert seed==2026122100+d+10*['train','dev','test'].index(group)
    z=np.random.default_rng(seed).random((16 if group=='train' else 4,2*d+1))
    return np.c_[.48+.04*z[:,0],(.0008+.0004*z[:,1:d+1])/np.sqrt(d),2*np.pi*z[:,d+1:]]


def training(out,r,gate):
    result={}
    for row in r['rows']:
        d=row['d']
        params=parameters(r,d,'dev')
        gate.compare(row['params'],params)
        gate.compare(row['meta']['train'],parameters(r,d,'train'))
        bank=dict(np.load(out/f'bank{d}.npz'))
        fit=dict(np.load(out/f'fit{d}.npz'))
        V=axis(bank,24,'v')/np.sqrt(24)
        gate.compare(V,bank['V'])
        gate.compare(V.T@V,np.eye(12))
        gate.compare(np.linalg.eigvalsh(V.T@fit['cov']@V),np.linalg.eigvalsh(fit['cov'])[-12:])
        B=bank['core'].reshape(len(bank['core']),-1)
        gate.compare(B@B.T,np.eye(len(B)))
        codes=fit['codes']
        gate.compare((codes@B.T).T@(codes@B.T),np.diag(fit['spectrum'][:len(B)]**2))
        assert codes.size==row['meta']['codes']
        assert row['meta']['values']==len(codes)*np.prod(r['training'][:2])**d
        sweep=dict(np.load(out/f'sweep{d}.npz'))
        assert set(sweep)=={k for k,v in row['trials'].items() if v}
        stats={tag:[] for tag in sweep}
        minima={}
        for n in r['mesh']:
            z=dict(np.load(out/f'd{d}n{n}.npz'))
            Y=z['h'].reshape(4,4,-1)
            amp=z['amp']
            gate.compare(np.sum(Y*Y,-1)+z['rem'],amp)
            P=values(bank,d,n)
            G=P@P.T
            dot=Y@P.T
            choices=[]
            for tag,C in sweep.items():
                w,b=map(int,re.fullmatch('w([0-9]+)b([0-9]+)',tag).groups())
                assert C.shape==(4,4,w)
                def score(A):
                    sq=np.sum((A@G[:w,:w]-2*dot[:,:,:w])*A,-1)
                    return np.sqrt(np.maximum(0.,1+sq/amp))
                e=score(C)
                gate.compare(e,row['trials'][tag][str(n)])
                gate.compare(score(np.roll(C,1,0)),e,'swap')
                gate.compare(score(np.roll(C,1,1)),e,'shift')
                if e.max()<=.01: choices.append([w,b])
                stats[tag].append(e.max())
            if choices: minima[str(n)]=min(choices)
        assert row['minima']==minima
        choices=sorted([list(map(int,re.findall('[0-9]+',k))) for k,v in stats.items() if max(v)<=.01])
        selected=choices[0] if choices else None
        assert row['choice']==selected
        if selected:
            w,b=selected
            assert w==bank['width'] and b==bank['rule']
            key=f'w{w}b{b}'
            C=sweep[key]
            gate.compare(C,np.load(out/f'coef{d}.npz')['C'])
            for i,param in enumerate(params):
                a,phi=np.split(param[1:],2)
                c=bank['A']@np.r_[a*np.cos(phi),-a*np.sin(phi)]
                k=param[0]/np.sqrt(d)
                M=(k*bank['L']+bank['J']/k)*r['T']/(2*r['steps'])
                E=np.eye(w)
                block=np.linalg.matrix_power(np.linalg.solve(E-M,E+M),32)
                for x in C[i]:
                    c=block@c
                    gate.compare(c,x)
        result[2*d]=dict(choice=selected,by_side=minima,
                         errors={k:max(v) for k,v in stats.items()},
                         rejected=len(row['trials'])-len(sweep),meta=row['meta'],seconds=row['seconds'])
        print('development',d,selected,minima)
    return result
