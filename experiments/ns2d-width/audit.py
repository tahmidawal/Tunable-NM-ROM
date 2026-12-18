"""Separate post-run NumPy reconstruction solely from saved coefficients."""
import hashlib,json
from pathlib import Path
import numpy as np
from plan import C,expected
out=Path('output')

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def compare(row,scores):
    diff=abs(np.array(row['scores'])-scores)
    assert np.all(diff<=C['gate_atol']+C['gate_rtol']*abs(scores)),diff
    return float(diff.max())

def uv(w):
    h=w.shape[-2]//2
    x=8*np.arange(-h,h+1)[:,None]
    y=np.arange(w.shape[-1])[None,:]
    psi=w/np.maximum(x*x+y*y,1)/(2*np.pi)
    return 1j*np.stack([psi*y,-psi*x],axis=1)

def norm(u):
    return np.sqrt(np.sum(abs(u)**2,axis=(1,2,3))+np.sum(abs(u[...,1:])**2,axis=(1,2,3)))

def distance(a,b):
    def pad(u):
        gap=abs(a.shape[2]-b.shape[2])//2 if u.shape[2]<max(a.shape[2],b.shape[2]) else 0
        return np.pad(u,((0,0),(0,0),(gap,gap),(0,max(a.shape[3],b.shape[3])-u.shape[3])))
    return norm(pad(a)-pad(b))/norm(b)[0]

def errors(v,b):
    return np.linalg.norm((v-b).reshape(len(v),-1),axis=1)/np.linalg.norm(b[0])

def network(net):
    k=net['k']
    nx,ny=net['grid']
    h=net['pool'].shape[1]
    K=2*np.pi*np.linalg.norm(k,axis=1)
    F=np.zeros((h,nx,ny),complex)
    F[:,k[:,0]//8,k[:,1]]=-net['pool'].T/(np.sqrt(2)*K)
    F[:,-k[:,0]//8,-k[:,1]]=-net['pool'].T/(np.sqrt(2)*K)
    a=np.fft.ifft2(F,norm='forward').real.reshape(h,-1).T*5
    for i in range(C['layers']):
        u=a@net[f'w{i}']+net[f'b{i}']
        a=u/(1+np.exp(-u))
    phi=(a@net['W']@net['T']).reshape(nx,ny,-1)
    f=np.fft.fftn(phi,axes=(0,1),norm='forward')[k[:,0]//8,k[:,1]]
    curl=2j*np.pi*f[:,None,:]*(k[:,::-1]*[1.,-1.])[:,:,None]
    e=k[:,::-1]*[1.,-1.]/np.linalg.norm(k,axis=1)[:,None]
    G=-np.sqrt(2)*np.einsum('kdr,kd->kr',curl.imag,e)
    return float(np.max(abs(G-net['G'])))

def reference_parts(packed,k,n):
    # Remove represented waves before measuring the omitted norm, avoiding cancellation.
    h=packed.shape[1]//2
    x=np.arange(-h,h+1)[:,None]*8
    y=np.arange(packed.shape[2])[None,:]
    K=2*np.pi*np.sqrt(np.maximum(x*x+y*y,1))
    b=packed/K*(np.maximum(abs(x),abs(y))<n//2)
    den=norm(b[:,None])[0]
    idx=np.where(k[:,1]<0,-1,1)
    a=(k[:,0]//8)*idx+h
    d=k[:,1]*idx
    v=b[:,a,d]
    v=-np.sqrt(2)*np.where(idx<0,v.conj(),v)
    b[:,a,d]=0
    on=k[:,1]==0
    b[:,2*h-a[on],0]=0
    rem=norm(b[:,None])
    return v,rem,den

def model_audit(res,z,W,tests):
    net=dict(np.load(out/'bank.npz' if res['task']=='refit' else 'frozen.npz'))
    k=net['k']
    G=net['G']
    gap=network(net)
    print('network gap',gap,flush=True)
    assert gap<1e-9 and np.max(abs(G.T@G-np.eye(G.shape[1])))<1.e-10
    rows=res['rows']
    names={key for key in rows if 'width' in rows[key]}
    assert set(W.files)==names|{'step/'+key for key in names if rows[key]['steps']}
    def decode(key):
        st=W[key]
        r=rows[key]['width']
        v=st[:,:r]@G[:,:r].T
        return v*np.exp(-2j*np.pi*(st[:,r:]@k.T))*(np.max(abs(k),axis=1)<rows[key]['mesh']//2)
    def metric(v,parts):
        b,rem,den=parts
        return np.hypot(np.linalg.norm(v-b,axis=1),rem)/den
    worst=0.
    cached={}
    last=None
    for key in sorted(names,key=lambda s:int(s.split('/')[-1])):
        row=rows[key]
        i=int(key.split('/')[-1])
        if i!=last:
            ref=z[f'ref/{i}']
            cached={}
            last=i
        n=row['mesh']
        if n not in cached: cached[n]=reference_parts(ref,k,n)
        if row['steps']:
            info=W['step/'+key]
            assert info.shape==(row['steps'],3) and np.max(info[:,0])<=C['maxiter']
            assert row['valid']==bool(np.all((info[:,1]==1)&(info[:,2]<=C[row['level']])))
        worst=max(worst,compare(row,metric(decode(key),cached[n])))
    ctrl={}
    for key in tests:
        first=key+'/0'
        parts=reference_parts(z['ref/0'],k,rows[first]['mesh'])
        ctrl[key]=[float(np.max(abs(metric(a,parts)-rows[first]['scores'])[1:]))
                   for a in [decode(key+'/1'),np.roll(decode(first),1,axis=0)]]
    return worst,ctrl
def bench(res,z,W):
    match=res['task']=='match'
    ctrlmodel='cost/model/64/80/0' if match else 'cost/model/512/80/0'
    worst,ctrl=model_audit(res,z,W,[ctrlmodel])
    den={}
    for tag,row in res['rows'].items():
        if 'width' in row: continue
        i=int(tag.split('/')[-1])
        n=row['mesh']
        if (i,n) not in den:
            ref=uv(z[f'ref/{i}'][:1])
            h=ref.shape[2]//2
            num=min((n-1)//16,h)
            den[i,n]=norm(ref[:,:,h-num:h+num+1,:n//2])[0]
        power=z[tag]
        if not row['valid']:
            assert not np.isfinite(power).all()
            continue
        e=np.sqrt(power.sum((1,2)))/den[i,n]
        worst=max(worst,compare(row,e))
    ref=uv(z['ref/0'])
    h=ref.shape[2]//2
    for kind in ['PS','strip','FD'] if match else ['PS']:
        key=f'cost/{kind}/512/{320 if match else C["cost_fixed"]}/0'
        n=res['rows'][key+'/0']['mesh']
        cap=min((n-1)//16,h)
        b=ref[:,:,h-cap:h+cap+1,:n//2]
        def read(i):return np.fft.fftshift(z[f'ctrl/{key}/{i}'][...,:-1],axes=2)[:,:,1:]
        orig=res['rows'][key+'/0']['scores']
        ctrl[key]=[float(np.max(abs(distance(a,b)-orig)[1:])) for a in (read(1),np.roll(read(0),1,axis=0))]
    return worst,ctrl

def decomposition(res,W,z):
    net=dict(np.load(out/'bank.npz' if res['task']=='refit' else 'frozen.npz'))
    G,k=net['G'],net['k']
    rows=res['rows']
    worst=0.
    for i,den in enumerate(res['meta']['norms']):
        v,rem,norm0=reference_parts(z[f'ref/{i}'],k,C['output'])
        assert abs(den-norm0)<1.e-12
        for r in C['widths']:
            key=f'best/{r}/{i}'
            a=W[key]
            b=np.array(rows[key]['scores'])
            centered=v*np.exp(2j*np.pi*(a[:,-2:]@k.T))
            assert np.max(abs(centered.real@G[:,:r]-a[:,:r]))<1.e-11
            if f'omit/{r}/{i}' in rows:
                assert max(rows[f'omit/{r}/{i}']['scores'][1:])>max(b[1:])
            for name,row in rows.items():
                if row['width']!=r or not name.endswith(f'/{i}'): continue
                x=W[name]
                assert np.array_equal(x[:,-2:],a[:,-2:])
                d=np.linalg.norm(a[:,:r]-x[:,:r],axis=1)/den
                worst=max(worst,float(np.max(abs(np.square(row['scores'])-b**2-d**2))))
    assert worst<1.e-10
    return worst

def main():
    res=json.loads((out/'result.json').read_text())
    task=res['task']
    assert set(res['rows'])==expected(task) and res['config']==C
    extra={}
    with np.load(out/'fields.npz') as z,np.load(out/'W.npz') as W:
        if task=='match':
            worst,ctrl=bench(res,z,W)
        else:
            # Test every distinct replay, including restart, tolerance and omitted-column controls.
            tests=sorted(k[:-2] for k in res['rows'] if k.endswith('/0'))
            worst,ctrl=model_audit(res,z,W,tests)
            extra['pythagorean']=decomposition(res,W,z)
    assert min(min(v) for v in ctrl.values())>C['control']
    gate=dict(status='pass',compared=sum(len(r['scores']) for r in res['rows'].values()),worst=worst,controls=ctrl,
              hashes={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.json','.npz') and p.name!='gate.json'},**extra)
    (out/'gate.json').write_text(json.dumps(gate,sort_keys=True,allow_nan=False)+'\n')
    (out/'COMPLETE').write_text(res['job_id']+'\n')
    print('independent gate',json.dumps(gate),flush=True)
if __name__=='__main__': main()
