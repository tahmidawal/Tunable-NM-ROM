"""Independent CPU reductions and decoding of the nonlinear study."""
import numpy as np
from verify_model import block_score


def energies(y,row,d,gate):
    A,B=y['total'],y['harm']
    outside=(A-2*B[:,:2*d].sum(1))/A
    mean=B[:,2*d]/A
    for key,values in zip(['outside','mean','harmonic','mixed'],[outside,mean,2*B[:,-2]/A,2*B[:,-1]/A]):
        gate.compare(values,row[key])
    return [outside[-1],mean[-1],outside[-1]-mean[-1],row['mixed'][-1]]


def pilot(out,r,gate):
    summary={}
    for d in (1,2,3):
        ds=[dict(np.load(out/f'd{d}c{i}.npz')) for i in range(2)]
        entries=[]
        for i,y in enumerate(ds):
            row=r['rows'][2*d-2+i]
            assert row['d']==d and row['i']==i
            energy=energies(y,row,d,gate)
            gaps={}
            for tag in ['coarse','velocity','fine','half']:
                e=block_score(y[tag+'blocks'])
                gate.compare(e,row[tag])
                gaps[tag]=max(e[:,0])
                v=y[tag+'wave']
                gate.compare(ds[1-i][tag+'wave'],v,'swap')
                gate.compare(np.roll(v,1),v,'shift')
            entries.append(dict(energy=energy,gaps=gaps))
        summary[2*d]=entries
    return summary
