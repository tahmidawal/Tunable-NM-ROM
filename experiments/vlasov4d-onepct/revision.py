"""Common source menu and real-space solver calibration."""
from functools import partial
from time import perf_counter
import jax
import jax.numpy as j
import numpy as np
import beams
import cold
import compare
import physics as p
import real
import schemes as g
import study as s

ARMS=('FFT','Delta','FD8','Real')
COLD=[(28,112),(32,112),(40,112),(48,112),(52,112),(56,80),(56,96),(56,104),
      (56,108),(56,112),(56,116),(64,120),(64,128),(72,112),(80,112),(80,120),
      (80,128),(96,144),(112,160)]
SHORT=[(48,112),(56,104),(56,112),(64,120),(80,128)]
SPLITS={'L':[s.SIDES[:7],s.SIDES[7:]],'T':[s.SIDES[:7],s.SIDES[7:]],
        'N':[s.SIDES[:5],s.SIDES[5:7],s.SIDES[7:8],s.SIDES[8:]]}


def menu(kind,n):
    counts={'L':[48,64],'T':[72,88],'N':[4,8,16]}[kind]
    grid=[(n,n,t) for t in counts]
    linear=[]
    if kind=='N':
        grid+=[(*z,8) for z in COLD]+[(*z,t) for z in SHORT for t in (1,2,4)]
    else:
        grid+=[(x,v,t) for x,v in [(4,32),(6,40),(8,48),(10,32),(12,48),(16,64)]
               for t in counts+[112]]
        linear=[(a,0,v,t) for a in ('Lin2','Lin4') for v in (32,40,48,64,n)
                for t in (24,48,64,72,88,112)]
    return list(dict.fromkeys([('Bank',n,n,s.plan(kind)['steps'])]+
                [(a,*q) for a in ARMS for q in grid]+linear))


@partial(jax.jit,static_argnames=('frames',))
def dense(y,f,frames):
    stride=frames//len(y)
    def one(i):
        left=jax.lax.cond(i//stride==0,lambda:f,lambda:y[i//stride-1])
        return left+((i%stride+1)/stride)*(y[i//stride]-left)
    return jax.lax.map(one,j.arange(frames))


def query(spec,kind,n,r,a,k):
    arm,x,v,t=spec
    if kind=='N' and x==v==n:
        import framewise
        return framewise.query(spec,kind,n,r,a,k)
    frames=r['frames']
    if arm!='Real' and t>=frames: return g.query(spec,kind,n,r,a,k)
    steps=min(t,frames)
    delta=arm=='Delta'
    resize=(x,v)!=(n,n)
    F=s.eq(kind,v).block_until_ready()
    P,Q,B=jax.block_until_ready((j.asarray(cold.cardinal(x,n)[0]),j.asarray(cold.cardinal(v,n)[0]),
                                   s.eq(kind,n) if delta else j.array(0.)))
    def invoke():
        start=perf_counter()
        if arm=='Real':
            init=s.seed_field(kind,x,v,a)
            z,op=jax.block_until_ready(real.init(init,k/(13 if kind=='N' else 1),r['T']/t))
        else:
            init=s.seed_field(kind,x,v,a)
            z,op=jax.block_until_ready(g.encode(kind,arm,x,v,a,k,r['T'],t,F))
        u=perf_counter()
        y=(real.solve(steps,z,op,t//steps) if arm=='Real' else
           g.solve(kind,delta,steps,z,op,t//steps,F if delta and not resize else 0.))
        if steps<frames:
            y=dense(y,init-F if delta and resize else init,frames)
        y.block_until_ready()
        w=perf_counter()
        if resize: y=g.transfer(y,P,Q,B).block_until_ready()
        end=perf_counter()
        return [end-start,u-start,w-u,end-w],y,None,None
    return invoke


@jax.jit
def repeat(f):
    stride=len(f)//8
    return j.sum(f*f,axis=(1,2,3)),f[::2*stride,::2*stride,::stride,::stride]


def measure(invoke,kind,y,n,k,d,archive):
    invoke()
    per=[]
    F=s.eq(kind,n)
    for rep in range(3):
        s.burn()
        times,f,C,info=invoke()
        assert f[0].dtype==j.float64
        per.append(times)
        obs=[]
        for ti in range(len(f)):
            z=f[ti]
            slab,raw=jax.device_get(repeat(z))
            if rep:
                np.testing.assert_allclose(slab,d['slab'][ti],atol=1e-13,rtol=1e-12)
                np.testing.assert_allclose(raw,d['raw'][ti],atol=1e-13,rtol=1e-12)
                continue
            truth=s.lift(kind,y[ti],n,n)
            e,blocks=s.scores(z,truth,F)
            stats,rho=s.moments(z,k,kind)
            rs,rr=s.moments(truth,k,kind)
            sample=z[::n//4,::n//4,::n//16,::n//16]
            if 'truth' not in archive:
                archive.setdefault('parts',[]).append(np.asarray(repeat(truth)[1]))
            obs.append(jax.device_get((e,blocks,stats,rs,rho,rr,sample,slab,raw)))
            del truth
        del z,f
        if rep==0:
            d.update(dict(zip(('e','blocks','moment','reference','rho','rr','slice','slab','raw'),
                              map(np.stack,zip(*obs)))))
            if C is not None: d['C']=np.asarray(C)
            if 'truth' not in archive: archive['truth']=np.stack(archive.pop('parts'))
        elif C is not None:
            np.testing.assert_allclose(d['C'],np.asarray(C),atol=1e-12,rtol=1e-12)
    j0=j.asarray(archive['truth'])
    def norm(x): return j.linalg.norm(x.reshape(len(x),-1),axis=1)
    sample_score=norm(d['raw']-j0)/norm(j0-F[::n//8,::n//8])
    return dict(times=per,error=d['e'],moment=d['moment'],reference=d['reference'],
                info=info,sample_score=np.asarray(sample_score))


def common(r,w):
    kind=r['panel'][-2]
    r.update(family=kind,**s.plan(kind))
    r['mesh']=SPLITS[kind][int(r['panel'][-1])]
    refine=r['panel'].startswith('focus')
    if refine:
        import focus
        r['mesh']=focus.SPLITS[int(r['panel'][-1])]
        r['screen']={}
    ops=s.prepare(r,w)
    r['params']=s.cohort(r)
    r['menu']={str(n):menu(kind,n) for n in r['mesh']}
    if refine:
        r['candidates']={str(n):focus.options(n,menu(kind,n),ARMS) for n in r['mesh']}
        r['menu']={str(n):[] for n in r['mesh']}
    r['seeds']['shuffle']=2026122070
    rng=np.random.default_rng(r['seeds']['shuffle'])
    for i,(a,k) in enumerate(r['params']):
        y=s.ref(kind,*r['reference'],a,k,r['frames'])
        if kind=='N': y=np.asarray(y)
        row={}
        for n in r['mesh']:
            start,rho=jax.device_get(s.moments(s.seed_field(kind,n,n,a),k,kind))
            cells=r['menu'][str(n)]
            screens={}
            if refine and not i:
                cells=r['candidates'][str(n)]
                r['screen'][str(n)]={}
            entry={}
            evidence=dict(init=start,rho0=rho)
            for j0 in rng.permutation(len(cells)):
                spec=cells[j0]
                tag=compare.key(spec)
                invoke=s.model(kind,w,ops,n,r,a,k)[0] if spec[0]=='Bank' else query(spec,kind,n,r,a,k)
                if refine and not i:
                    reject=focus.screen(invoke,y,n,evidence)
                    if reject is not None:
                        record,screens[tag+'_raw'],screens[tag+'_blocks']=reject
                        r['screen'][str(n)][tag]=record
                        print('screen',n,tag,max(record['error'][:,0]),flush=True)
                        del invoke
                        continue
                    r['menu'][str(n)].append(spec)
                d={}
                cell=measure(invoke,kind,y,n,k,d,evidence)
                cell['init']=start
                if 'rr' not in evidence: evidence['rr']=d['rr']
                for field,x in dict(compare.compact(d,kind,k),raw=d['raw']).items():
                    evidence[tag+'_'+field]=x
                entry[tag]=cell
                print(i,n,tag,np.max(cell['error'][:,0]),np.median(cell['times'],0)[0],flush=True)
                del d,invoke
            if refine and not i:
                for batch in range(0,len(screens),300):
                    keys=list(screens)[batch:batch+300]
                    np.savez_compressed(p.OUT/f'rejected{n}part{batch}.npz',**{z:screens[z] for z in keys})
            row[str(n)]=entry
            np.savez_compressed(p.OUT/f'c{i}n{n}.npz',**evidence)
        r['rows'].append(row)
        del y


@partial(jax.jit,static_argnames=('arm',))
def advect(f,c,arm):
    n=len(f)
    h=g.symbols(n,True)[0]
    phase=j.exp(2j*j.pi*c/n*(h[:,None]-h))
    def step(_,x):
        if arm=='FD8': return j.fft.ifft2(j.fft.fft2(x)*phase).real
        return real.transport(real.transport(x,c,0),-c,1)
    return jax.lax.fori_loop(0,n,step,f)


def wave(z,a):
    return j.cos(2*z[:,None]-z+a)+.35*j.sin(z[:,None]+3*z-a)


def fields(r):
    r.update(family='L',params=p.cases('L',True)[:2],seeds=dict(test=2026121802),T=2.,frames=4,
             mesh=[16,32,64,128],width=None,steps=[8,16,32,64],reference=[32,64,1024],
             cfl=.4,phases=[.25,1.25])
    for i,(a,k) in enumerate(r['params']):
        row={}
        archive={}
        for arm in ('Real','FD8'):
            space=[]
            for n in r['mesh']:
                z=beams.axes(n)[0]
                phase=r['phases'][i]
                y=advect(wave(z,phase),r['cfl'],arm)
                l=2*j.pi*r['cfl']
                exact=j.cos(2*z[:,None]-z+3*l+phase)+.35*j.sin(z[:,None]+3*z-2*l-phase)
                space.append(float(j.linalg.norm(y-exact)/j.linalg.norm(exact)))
                archive[f'{arm}{n}']=np.asarray(y)
            x,v,steps=r['reference']
            def compute(t):
                f=p.initial('L',x,v,a)
                if arm=='Real': return real.solve(4,*real.init(f,k,2./t),t//4)
                return g.solve('L',False,4,*g.encode('L',arm,x,v,a,k,2.,t,p.eq('L',v)),t//4)
            truth=compute(steps)
            archive[arm+'ref']=np.asarray(truth[:,::4,::4,::4,::4])
            time=[]
            for t in r['steps']:
                f=compute(t)
                e,b=map(np.stack,zip(*[jax.device_get(s.scores(u,z,p.eq('L',v))) for u,z in zip(f,truth)]))
                time.append(e)
                archive[f'{arm}t{t}']=np.asarray(f[:,::4,::4,::4,::4])
                archive[f'{arm}b{t}']=b
            row[arm]=dict(space=space,time=time)
            print(i,arm,space,np.max(time,axis=1)[:,0],flush=True)
        r['rows'].append(row)
        np.savez_compressed(p.OUT/f'case{i}.npz',**archive)


def run(r,w):
    if r['panel']=='fieldsL': fields(r)
    else: common(r,w)
