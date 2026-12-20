"""Matched timing and finite-difference convergence panels."""
import numpy as np
import jax
import physics as p
import study as s
import schemes as g


def menu(kind,n):
    counts={'L':[48,64],'T':[72,88],'N':[8,16]}[kind]
    grids=[(56,112),(64,120),(64,128),(80,128)] if kind=='N' else [(4,32),(6,40),(8,48)]
    fd=[(80,128),(96,144),(112,160)] if kind=='N' else [(10,32),(12,48),(16,64)]
    cells=[('Bank',n,n,s.plan(kind)['steps'])]
    cells.extend((arm,n,n,i) for arm in ('FFT','Delta','FD8') for i in counts)
    cells.extend((arm,x,v,i) for arm in ('FFT','Delta') for x,v in grids
                 for i in ([8] if kind=='N' else counts))
    cells.extend(('FD8',x,v,i) for x,v in fd for i in ([8] if kind=='N' else [counts[-1],112]))
    if kind!='N':
        for arm,steps in [('Lin2',[48,88]),('Lin4',[12,24])]:
            cells.extend((arm,0,v,i) for v in [n,32,48] for i in steps)
    return list(dict.fromkeys(cells))


def key(spec):
    return '_'.join(map(str,spec))


def order(r):
    params=p.cases('L',True)[:2]
    r.update(family='L',params=params,seeds={'test':2026121802},T=2.,frames=4,
             mesh=[32,64,128],width=None,steps=[16,32,64],reference=[16,96,2048])
    r['symbols']=[[float(x[1]) for x in g.symbols(n,True)] for n in (8,16,32)]
    for i,(a,k) in enumerate(params):
        # With k fixed, change only dt via the generic transport path.
        seed,ops=g.encode('L','FFT',16,96,a,k,2.,2048,p.eq('L',96))
        truth=g.solve('L',False,4,seed,ops,512)
        row=[]
        d={}
        for n,steps in zip(r['mesh'],r['steps']):
            # No timing contribution from the convergence panel.
            seed,ops=g.encode('L','FD8',n,n,a,k,2.,steps,p.eq('L',n))
            y=g.solve('L',False,4,seed,ops,steps//4)
            stats=[]
            for t in range(4):
                f=y[t]
                ref=s.lift('L',truth[t],n,n)
                e,b=s.scores(f,ref,p.eq('L',n))
                vals,rho=s.moments(f,k,'L')
                stats.append(jax.device_get((e,b,vals,rho)))
            errors,d[f'b{n}'],moment,d[f'r{n}']=map(np.stack,zip(*stats))
            row.append(dict(errors=errors,moment=moment))
            print(i,n,np.max(errors,0),flush=True)
            del f,y
        r['rows'].append(row)
        np.savez_compressed(p.OUT/f'case{i}.npz',**d)


def compact(d,kind,k):
    # Independently transform the measured density to scalar Fourier powers.
    # Store a field signature and the independent sums for every query.
    rho=d['rho']
    n=rho.shape[-1]
    h=np.fft.fftfreq(n)*n
    den=np.add.outer(h**2,h**2)
    den[0,0]=1.
    h[n//2]=0
    c=np.fft.fft2(rho,norm='forward')
    q=(12,1) if kind=='N' else (1,0)
    power=abs(c)**2*np.add.outer(h**2,h**2)/(den*(k/13 if kind=='N' else k))**2
    ans=dict(power=power.sum(1),wave=2*c[:,q[0],q[1]].real,blocks=d['blocks'],
             sample=d['slice'][:,:,::2,::3,::3])
    if 'C' in d: ans.update(C=d['C'])
    return ans


def match(r,w):
    kind=r['panel'][-1]
    r.update(family=kind,**s.plan(kind))
    ops=s.prepare(r,w)
    r['params']=s.cohort(r)
    r['menu']={str(n):menu(kind,n) for n in r['mesh']}
    r['seeds']['shuffle']=2026121974
    rng=np.random.default_rng(r['seeds']['shuffle'])
    for i,(a,k) in enumerate(r['params']):
        y=s.ref(kind,*r['reference'],a,k,r['frames'])
        if kind=="N": y=np.asarray(y)
        row={}
        for n in r['mesh']:
            start,rho=jax.device_get(s.moments(s.seed_field(kind,n,n,a),k,kind))
            cells=r['menu'][str(n)]
            entry={}
            evidence=dict(init=start,rho0=rho)
            for j0 in rng.permutation(len(cells)):
                spec=cells[j0]
                tag=key(spec)
                if spec[0]=='Bank':
                    invoke,_=s.model(kind,w,ops,n,r,a,k)
                else:
                    invoke=g.query(spec,kind,n,r,a,k)
                d={}
                cell=s.time_query(invoke,kind,y,n,k,d)
                cell['init']=start
                if 'rr' not in evidence: evidence['rr']=d['rr']
                for field,x in compact(d,kind,k).items(): evidence[tag+'_'+field]=x
                entry[tag]=cell
                print(i,n,tag,np.max(cell['error'][:,0]),np.median(cell['times'],0)[0],flush=True)
                del d,invoke
            row[str(n)]=entry
            np.savez_compressed(p.OUT/f'c{i}n{n}.npz',**evidence)
        r['rows'].append(row)
        del y


def run(r,w):
    if r['panel']=='orderL': order(r)
    else: match(r,w)
