"""Offline checks on all phase-space illustrations, independent of the JAX decoder."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from audit import background, load, plan
from signal_check import factors, velocity

D=Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restrict(matrix,n,q):
    return matrix.reshape(n,n,-1)[::q,::q].reshape((n//q)**2,-1)


def initial_score(X,Y,wave,bg):
    # Frobenius norm of X @ Y - wave @ bg, without forming a 4D beam array.
    # QR of the spatial factors is norm preserving and avoids subtracting squared norms.
    basis=np.column_stack([X,wave.ravel()])
    coefficients=np.vstack([Y,-bg.ravel()])
    residual=np.linalg.qr(basis,mode="r")@coefficients
    return np.linalg.norm(residual)/(np.linalg.norm(wave)*np.linalg.norm(bg))


def upstream_check(tag,c,vp,paths):
    source=vp/('r2l' if tag=='landau' else 'r2t')/'output'
    r=load(source/'result.json')
    assert r['reference']==c['ref'] and r['seeds']['test']==c['seed'] and r['T']==c['T']
    assert (r['jax_backend'],r['precision'],r['dtype'])==('gpu','highest','float64')
    with np.load(paths[0]) as f,np.load(paths[1]) as g:
        assert set(f.files)==set(g.files)
        gap=max(float(np.max(abs(f[k]-g[k]))) for k in f.files)
    record={k:r[k] for k in ('job_id','gpu','jax_backend','precision','dtype','commit','seeds','reference')}
    record.update(path=str(source.relative_to(D.parent)),files={'result.json':digest(source/'result.json')},
                  max_sample_gap=0.,scores=[],checkpoint_max_gap=gap,
                  byte_identical=paths[0].read_bytes()==paths[1].read_bytes())
    return source,record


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
    for path,expected in zip(paths,c['hashes'],strict=True):
        assert digest(path)==expected
        with np.load(path) as w:
            banks.append(factors(w,tag,n,m,c['width']))
    bg=background(tag,m)
    weak=tag!='beam'
    q=n//c['score'] if weak else 1
    if weak:
        upstream,record=upstream_check(tag,c,vp,paths)
        modes=[(1,0),(0,1)]
    else:
        modes=load(D/'checks/context.json')['config']['beam']['modes']
    phase=np.arange(n)*(2*np.pi/n)
    wave=sum(np.cos(h*phase[:,None]+k*phase) for h,k in modes)
    initial=[]
    maxima={'slice':0.,'density':0.}
    counts={'slice':0,'density':0}
    def compare(key,calc,saved):
        np.testing.assert_allclose(calc,saved,atol=1e-10,rtol=0)
        maxima[key]=max(maxima[key],float(np.max(np.abs(calc-saved))))
        counts[key]+=1
    for i in range(len(res['rows'])):
        with np.load(source/f'case{i}.npz') as z:
            ii=int(z['slice_index'])
            ripple=res['parameters'][i][0]*wave
            np.testing.assert_allclose((1+ripple[:,0,None])*bg[:,ii],z['ref'][0],rtol=0,atol=1e-12)
            if weak:
                name=f'case{i}.npz'
                record['files'][name]=digest(upstream/name)
                with np.load(upstream/name) as data:
                    np.testing.assert_array_equal(data['params'],res['parameters'][i])
                    ref=data['ref']
                assert ref.shape==(len(z['ref'])-1,)+(c['score'],)*4
                ref=(ref-bg[::q,::q]).reshape(len(ref),c['score']**2,-1)
                record['scores'].append({})
            for arm,bank,*_ in res['arms']:
                X,V,core=banks[bank]
                with np.load(source/f'{arm}{i}.npz') as checkpoint:
                    W=checkpoint['W']
                    if arm==('timed' if weak else 'accuracy'):
                        Y0=velocity(V,core,checkpoint['start'])
                        initial.append(initial_score(restrict(X,n,q),restrict(Y0.T,m,q).T,
                                                     ripple[::q,::q],bg[::q,::q]))
                samples=[]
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
                        if weak:
                            pred=restrict(X,n,q)@restrict(Y.T,m,q).T
                            ref_row=ref[j//step]
                            samples.append(float(np.linalg.norm(pred-ref_row)/np.linalg.norm(ref_row)))
                        t=j//step
                        np.testing.assert_allclose(rho,density[t],atol=1e-10,rtol=0)
                        compare('slice',X[::n]@Y[:,ii::m]+bg[:,ii],cut[t])
                if weak:
                    archived=res['rows'][i]['arms'][arm]['sample']
                    np.testing.assert_allclose(samples,archived,rtol=0,atol=1e-8)
                    record['max_sample_gap']=max(record['max_sample_gap'],float(np.max(abs(np.subtract(samples,archived)))))
                    record['scores'][i][arm]=samples
    assert len(initial)==len(panel['items'])
    inclusive=np.median([max(ic,max(o['saved'])) for ic,o in zip(initial,panel['items'])][:len(c['target'])])
    out=dict(frames=counts,maximum_absolute_gap=maxima,initial=initial,inclusive=float(inclusive))
    if weak:
        for arm, *_ in res['arms']:
            median=np.median([max(case[arm][1::2]) for case in record['scores'][:len(c['target'])]])
            np.testing.assert_allclose(median,panel['ablations'][arm][0],atol=1e-8,rtol=0)
        out['upstream']=record
    return out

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
