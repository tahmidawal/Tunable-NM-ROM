"""Independent NumPy re-decode from disk. No imports from training, rollout or FFT solver."""
from pathlib import Path
from functools import lru_cache
import json
import hashlib
import numpy as np
from plan import C, expected
out = Path('output')


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def network(net,n=C["train_grid"]):
    # Differentiate the feature and SiLU formulas explicitly, then form the learned curl.
    x = np.indices((n,n)).reshape(2,-1).T/n
    phase = 2*np.pi*x@net['B'].T
    h = np.c_[np.sin(phase),np.cos(phase)]
    d = np.c_[np.cos(phase),-np.sin(phase)][:,:,None]*np.tile(net['B'],(2,1))*2*np.pi
    d = d.transpose(2,0,1)
    for i in range(len(C['hidden'])):
        w = net[f'w{i}']
        z = h@w+net[f'b{i}']
        b = 1/(1+np.exp(-z))
        d = (d@w)*(b+z*b*(1-b))
        h = z*b
    vel = (np.stack([d[1],-d[0]])@net['W']@net['T']).reshape(2,n,n,-1)
    k = net['k']
    e = k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
    F = np.fft.fft2(vel,axes=(1,2),norm='forward')[:,k[:,0],k[:,1],:]
    z = np.einsum('dkr,kd->kr',F,e)*np.sqrt(2.)
    G = np.stack([z.real,-z.imag],axis=1).reshape(net['G'].shape)
    return float(abs(G-net['G']).max())


def decode(state,G,k,n):
    # Direct Fourier synthesis from ordered columns, coefficients and physical shifts.
    r = state.shape[1]-2
    z = state[:,:r]@(G[0::2,:r]+1j*G[1::2,:r]).T
    z *= np.exp(2j*np.pi*state[:,r:]@k.T)/np.sqrt(2.)
    unit = k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
    u = np.zeros((len(z),2,n,n),complex)
    u[:,:,-k[:,0],-k[:,1]] = z[:,None,:]*unit.T
    return 2*np.fft.ifft2(u,norm='forward').real


def errors(a,b):
    den = np.linalg.norm(b[0].ravel())
    return np.linalg.norm((a-b).reshape(len(b),-1),axis=1)/den


def audit():
    result = json.loads((out/'result.json').read_text())
    task,rows = result['task'],result['rows']
    frames = 21 if task=="match" else 6
    assert result['config']==C and set(rows)==expected(task)
    archive = np.load(out/'fields.npz')
    W = np.load(out/'W.npz')
    names = {k for k,row in rows.items() if 'field' not in row}
    assert set(W.files)==names|{'step/'+key for key in names}
    assert set(archive.files)=={r[t] for r in rows.values() for t in ('field','ref') if t in r}
    gap = None
    if task!="classical":
        net = dict(np.load("frozen.npz" if task.startswith("flor") or task in ("scale","match") else out/"bank.npz"))
        gap = network(net)
        assert gap<1e-9,gap
        G,k = net['G'],net['k']
        for r in C['widths'] if task=='span' else []:
            M = result['meta']['bank'][str(r)]['M']
            assert M==next(n for n in range(4,len(G)+1,4) if (G[:n,:r]**2).sum(0).min()>=C['energy'])
    @lru_cache(10)
    def read(h):
        return np.fft.irfft2(archive[h],norm='forward')
    def field(key):
        row = rows[key]
        if key in names:
            st,info = W[key],W['step/'+key]
            assert st.shape==(frames,row['width']+2) and info.shape[1]==3
            parts = key.split('/')
            lev = parts[4] if parts[0]=='run' else 'tight' if parts[0]=='quad' else 'prod'
            steps = 1 if task=='train' else int(parts[3]) if parts[0] in ('run','cost') else C['quad_steps' if parts[0]=='quad' else 'mesh_steps']
            assert len(info)==steps and np.isfinite(info).all()
            assert np.all(info[:,0]<=C['maxiter'])
            assert row['valid']==bool(np.all((info[:,1]==1)&(info[:,2]<=C[lev])))
            return decode(st,G,k,row['mesh'])
        return read(row['field'])
    worst,count = 0.,0
    # Group rows by reference to amortize large inverse transforms.
    for key,row in sorted(rows.items(),key=lambda item:item[1]['ref']):
        if row.get("nonfinite"):
            assert not row["valid"] and not row["scores"] and task=="match"
            check = archive[row["field"]]
            assert not np.isfinite(check).all() or np.max(abs(check))>1e130
            continue
        u,b = field(key),read(row['ref'])
        assert u.shape==b.shape==(frames,2,row['mesh'],row['mesh'])
        e = errors(u,b)
        if "tail" in row:
            # Physical score was evaluated at full resolution. The stored
            # PS coefficients below Nyquist and discarded norm are sufficient.
            if key in names: assert max(row["tail"])<1e-20
            else: e = np.sqrt(e**2+np.array(row["tail"]))
        dif = abs(e-np.array(row['scores']))
        assert np.all(dif<=C['gate_atol']+C['gate_rtol']*abs(e)),(key,dif)
        count += len(e)
        worst = max(worst,float(dif.max()))
    tests = ['coarse','fdSpace/128'] if task=='classical' else ['projection'] if task=='train' else ['run/32/LSPG/40/prod','run/32/GAL/40/tight','mesh/128/LSPG/128','quad/64/32']
    if task.startswith("flor"):
        r = C["widths"]["abcd".index(task[-1])]
        tests = [f"run/{r}/{m}/1280/tight" for m in C["methods"]]
    if task=="match": tests = ["cost/PS/32/160/0","cost/model/64/40/0","cost/FD/64/40/0"]
    if task=="scale": tests = ["cost/PS/4096/640/0","cost/model/4096/40/0"]
    controls = {}
    for key in tests:
        first = key+'/0'
        row = rows[first]
        u,b = field(first),read(row['ref'])
        other = field(key+'/1')
        scores = np.asarray(row['scores'])
        controls[key] = [float(abs(errors(v,b)[1:]-scores[1:]).max())
                         for v in [other,np.roll(u,1,axis=0)]]
        assert min(controls[key])>C['control'],controls
    assert count==sum(len(r["scores"]) for r in rows.values())
    gate = dict(compared=count,worst=worst,controls=controls,bank_gap=gap,status='pass',
                hashes={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.json','.npz') and p.name!='gate.json'})
    (out/'gate.json').write_text(json.dumps(gate,sort_keys=True,allow_nan=False)+'\n')
    (out/'COMPLETE').write_text(result['job_id']+'\n')
    print('independent gate',json.dumps(gate),flush=True)

if __name__=='__main__':
    audit()
