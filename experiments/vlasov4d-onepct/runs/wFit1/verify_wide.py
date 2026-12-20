"""Recompute wide-family scores without JAX."""
import numpy as np


def norm(b):
    a=b.sum(-1)
    return np.sqrt(a[:,0]/a[:,1])


def diagnostic(z,row,d,gate):
    B=z['B']
    E=(z['A']-2*B[:,:2*d].sum(1)-B[:,2*d])/z['A']
    gate.compare(E,row['outside'])
    return E


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        data=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,z in enumerate(data):
            row=r['rows'][2*d+i-2]
            info=dict(outside=diagnostic(z,row,d,gate))
            for name in ('space','half','lin'):
                e=norm(z[name+'b'])
                gate.compare(e,row[name])
                info[name]=max(e)
            gate.compare(z['raw'],data[1-i]['raw'],'swap')
            gate.compare(np.roll(z['raw'],1,axis=0),z['raw'],'shift')
            entries.append(info)
        summary[d]=entries
    return summary

