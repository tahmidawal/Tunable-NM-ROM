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

def pilot(res,z):
    rows=res['rows']
    worst=0.
    for i in range(C['pilot_cases']):
        ref=uv(z[f'ref/{i}'])
        for tag,row in rows.items():
            if not tag.endswith('/'+str(i)): continue
            if tag.startswith('full'):
                V=uv(z[f'space/512/{i}'])
                h=V.shape[2]//2
                a=np.zeros((len(V),2,512,257),complex)
                a[:,:,8*np.arange(-h,h+1),:V.shape[3]]=V
                e=errors(np.fft.irfft2(z[tag],norm='forward'),np.fft.irfft2(a,norm='forward'))
            elif tag.startswith('tail'):
                cut=ref.copy()
                h=cut.shape[2]//2
                cut[:,:,h-21:h+22,:171]=0
                e=norm(cut)/norm(ref)[0]
            else:
                e=distance(uv(z[tag]),ref)
            worst=max(worst,compare(row,e))
    ctrl={}
    ref=uv(z['ref/0'])
    for side in (128,512):
        key=f'space/{side}'
        orig=np.array(rows[key+'/0']['scores'])
        ctrl[key]=[float(np.max(abs(distance(a,ref)-orig)[1:])) for a in
                   (uv(z[key+'/1']),np.roll(uv(z[key+'/0']),1,axis=0))]
    return worst,ctrl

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

def train(res,z,W):
    net=dict(np.load(out/'bank.npz'))
    gap=network(net)
    print('curl discrepancy',gap,flush=True)
    assert gap<1e-9
    def decode(i): return W[f'projection/{i}']@net['G'].T
    worst=0.
    for i in range(2):
        key=f'projection/{i}'
        worst=max(worst,compare(res['rows'][key],errors(decode(i),z[key])))
    orig=res['rows']['projection/0']['scores']
    ctrl=[float(max(abs(errors(a,z['projection/0'])-orig)[1:])) for a in (decode(1),np.roll(decode(0),1,axis=0))]
    return worst,{'projection':ctrl}
def classical(res,z):
    rows=res['rows']
    worst=0.
    def fdcoeff(key):
        # Remove the empty Nyquist row and center the signed x modes.
        a=z[key]
        return np.fft.fftshift(a,axes=2)[:,:,1:]
    for i in range(C['cases']):
        ref=uv(z[f'ref/{i}'])
        for tag,row in rows.items():
            if not tag.endswith('/'+str(i)): continue
            key=tag.split('/')[0]
            s=row['steps']
            if key=='time':
                e=distance(uv(z[f'ps/{s}/{i}']),uv(z[f'ps/{s*2}/{i}']))
            elif key=='fdTime':
                other=f'fdTime/{2*s}/{i}' if 2*s<C['fd_time'][-1] else f'fdFine/{i}'
                e=distance(fdcoeff(tag),fdcoeff(other))
            elif key in ('fdSpace','newton'): e=distance(fdcoeff(tag),ref)
            else: e=distance(uv(z[tag]),ref)
            worst=max(worst,compare(row,e))
    ctrl={}
    ref=uv(z['ref/0'])
    for key,load in [('space/512',lambda k:uv(z[k])),('fdSpace/512',fdcoeff),('newton',fdcoeff)]:
        orig=rows[key+'/0']['scores']
        ctrl[key]=[float(np.max(abs(distance(a,ref)-orig)[1:])) for a in
                   (load(key+'/1'),np.roll(load(key+'/0'),1,axis=0))]
    return worst,ctrl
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
    net=dict(np.load('frozen.npz'))
    k=net['k']
    G=net['G']
    assert network(net)<1e-9
    rows=res['rows']
    names={key for key in rows if 'width' in rows[key]}
    assert set(W.files)==names|{'step/'+key for key in names}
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
    if res['task']=='span':
        for r in C['widths']:
            M=res['meta']['bank'][str(r)]['M']
            cap=np.cumsum(G[:,:r]**2,axis=0).min(1)
            assert M==2*next(m for m in range(2,len(G)+1,2) if cap[m-1]>=C['energy'])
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
def main():
    res=json.loads((out/'result.json').read_text())
    task=res['task']
    assert set(res['rows'])==expected(task) and res['config']==C
    with np.load(out/'fields.npz') as z,np.load(out/'W.npz') as W:
        if task in ('pilot','refine'):
            worst,ctrl=pilot(res,z)
        elif task=="train": worst,ctrl=train(res,z,W)
        elif task=="classical": worst,ctrl=classical(res,z)
        elif task in ("match","scale"): worst,ctrl=bench(res,z,W)
        elif task=="floor": worst,ctrl=model_audit(res,z,W,["run/32/LSPG/1280/tight","run/128/LSPG/2560/tight"])
        elif task=="span": worst,ctrl=model_audit(res,z,W,["run/32/GAL/80/prod","run/128/LSPG/80/tight","quad/64/512","mesh/96/GAL/4096"])
        else: raise ValueError(task)
    assert min(min(v) for v in ctrl.values())>C['control']
    gate=dict(status='pass',compared=sum(len(r['scores']) for r in res['rows'].values()),worst=worst,controls=ctrl,
              hashes={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.json','.npz') and p.name!='gate.json'})
    (out/'gate.json').write_text(json.dumps(gate,sort_keys=True,allow_nan=False)+'\n')
    (out/'COMPLETE').write_text(res['job_id']+'\n')
    print('independent gate',json.dumps(gate),flush=True)
if __name__=='__main__': main()
