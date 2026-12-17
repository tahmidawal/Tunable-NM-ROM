"""Exercise actual on-disk format and independent decode at tiny scale."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import bank, run, audit, reduced, flow
from plan import expected
with TemporaryDirectory(dir='.') as d:
    run.out = Path(d)
    p = flow.draw(71,2)[0]
    u,_ = flow.initial(24,p)
    ref = np.asarray(flow.spectral(24,40)(u,p[-1]))
    k = bank.waves(3)
    net = bank.train(bank.j.asarray(np.random.default_rng(73).normal(size=(48,10))),
                     16,bank.j.asarray(k),[12,12],4,2)
    audit.C['train_grid']=16
    assert audit.network(net)<1e-10
    G = net['G']
    ops = reduced.operators(G,k,24)
    rec = run.Recorder()
    for method in ['GAL','LSPG']:
        st = reduced.evolve(method,20)(*bank.project(u,k,G),p[-1],ops,1e-7)
        v = bank.decode_fn(24)(*st[:2],k,G)
        rec.add(method,0,v,ref,st)
    rec.close()
    with np.load(run.out/'W.npz') as states, np.load(run.out/'fields.npz') as fields:
        for key,row in rec.rows.items():
            y = audit.decode(states[key],G,k,24)
            b = np.fft.irfft2(fields[row['ref']],norm='forward')
            e = audit.errors(y,b)
            assert np.max(abs(e-row['scores']))<1e-12
            print(key,row['valid'],np.max(abs(e-row['scores'])))
print('Production inventory',len(expected('classical')),len(expected('span')))
