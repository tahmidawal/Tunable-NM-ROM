"""Independent CPU replay using NumPy, SciPy and immutable evidence only."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from scipy.signal import resample
from audit import Gate, verify, sha, rescore, CHECK

WEIGHTS = Path('runs/v2t/output/weights.npz')


def write(tag, obj):
    CHECK.mkdir(exist_ok=True)
    path = CHECK/(tag+'.json')
    path.write_text(json.dumps(obj, indent=1, allow_nan=False, default=lambda a: a.tolist())+'\n')


def population(seed, n):
    return np.random.default_rng(seed).uniform([.030,.49],[.034,.51], (n, 2))


def network(w,t,n):
    angles = np.outer(2*np.pi*np.arange(n)/n,np.arange(1,n//2+1))
    z = np.column_stack([np.cos(angles),np.sin(angles[:,:-1])])
    for i in range(3):
        z = z@w[t+'w'+str(i)]+w[t+'b'+str(i)]
        if i<2:
            z *= expit(z)
    return z


def factors(w,n,m):
    U = resample(network(w,'x',112),n,axis=0)
    V = resample(network(w,'v',128),m,axis=0)
    X = np.einsum('ia,jb,abd->ijd',U,U,w['spatial'],optimize=True)
    return X.reshape(n*n,-1),V


def training():
    out,r,job = verify('v2t')
    assert r['train'] == population(2026121851,8).tolist()
    assert r['mesh'] == [112,128] and r['width'] == 24 and r['train_frames'] == 9
    assert r['iterations'] == 4000 and r['architecture'] == [[111,192,192,48],[127,192,192,32]]
    w = dict(np.load(WEIGHTS))
    assert all(np.isfinite(v).all() for v in w.values())
    gate = Gate()
    X,V = factors(w,112,128)
    gate.compare(X.T@X/len(X),np.eye(96))
    gate.compare(V.T@V/len(V),np.eye(32))
    for tag in ['x','v']:
        gate.compare(w[tag+'loss'][[0,-1]],r['objectives'][tag])
    C = np.load(out/'codes.npz')['C']
    basis = w['core'].reshape(24,-1)
    gate.compare(basis@basis.T,np.eye(24))
    gate.compare(C.T@C,np.diag(w['spectrum'][:24]**2))
    codes = C.reshape(8,9,24)
    for i in range(8):
        data = np.load(out/f'target{i}.npz')['data']
        gate.compare(data@basis.T,codes[i])
        residual = np.maximum(0,1-np.sum(data*data,axis=1))
        gate.compare(residual,np.array(r['outside'][i*9:i*9+9])**2)
        for tag,c in [('real',codes[i]),('swap',codes[(i+1)%8]),('shift',np.roll(codes[i],1,0))]:
            e = np.linalg.norm(c@basis-data,axis=1)
            gate.compare(e,r['readout'][i*9:i*9+9],tag)
            gate.compare(np.hypot(e,np.sqrt(residual)),r['relative'][i*9:i*9+9],tag)
    rep = dict(job=job,sha=sha(WEIGHTS),objectives=r['objectives'],checks=gate.finish(),
               max_readout=max(r['readout']),max_error=max(r['relative']))
    write('train',rep)
    print(rep)


if __name__ == '__main__' and sys.argv[1]=='train':
    training()
