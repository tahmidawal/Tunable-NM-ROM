"""Dense NS2D neural bank. All decisions use training snapshots only."""
import numpy as np
import optax
from scipy.optimize import minimize
from jax.flatten_util import ravel_pytree
import bank
from flow import cfg as C, jax, j, draw, initial, spectral, tau

def initialize(B, h, d):
    """Form separable ridge features, then a basis of Fourier products.

    SiLU(x)-SiLU(-x)=x and SiLU(x+y)-SiLU(x)-SiLU(y)=xy/2+O((|x|+|y|)^4).
    A linear combination of shifted periodic bumps gives each 1D Fourier
    factor. This is an initialization only. Every weight is subsequently free.
    """
    rng = np.random.default_rng(C['net_seed'])
    widths = [len(B)*2,h,h,h,h]
    p = [(np.zeros((m,h)),np.zeros(h)) for m in widths[:-1]]
    L = h//2
    eps = .015
    for ax in range(2):
        phi = tau*(np.arange(L)+rng.uniform())/L
        idx = slice(ax*L,(ax+1)*L)
        z = np.arange(L)/L*tau
        u = np.zeros((L,L))
        for k in range(1,C['feature_band']+1):
            row = np.flatnonzero((B[:,ax]==k)&(B[:,1-ax]==0))[0]
            p[0][0][row,idx] = np.sin(phi*k)
            p[0][0][row+len(B),idx] = np.cos(phi*k)
            u += np.cos(k*(z[:,None]-phi[None,:]))
        p[1][0][idx,idx] = np.eye(L)
        silu = lambda y:y/(1+np.exp(-y))
        # Least squares in Fourier space for the first d harmonics.
        U = np.fft.fft(silu(silu(u)),axis=0)/L
        a = np.arange(1,d+1)
        target = eps/2 * np.eye(d)
        w = (target.repeat(2,axis=1)*np.tile([1.,-1j],d))/U[a,0,None]
        mat = 2*(np.exp(1j*z[:,None]*a)@w).real/L
        col = 4*d*ax
        p[2][0][idx,col:col+4*d] = np.c_[mat,-mat]
    W = p[3][0]
    def place(l,i,mult):
        W[l,i] = mult
        W[l+2*d,i] = -mult
    # First 8d columns are the single-argument terms in both signs.
    for ax in range(2):
        for b in range(2*d):
            l = b+ax*4*d
            place(l,l,1.)
            place(l,l+2*d,-1.)
    T = np.zeros((h,4*d+4*d*d))
    for l in range(4*d):
        col = l+(l//(2*d))*2*d
        T[col,l],T[col+2*d,l] = 1/eps,-1/eps
    for x in range(2*d):
        for y in range(2*d):
            b = x*2*d+y
            col = 8*d+b
            place(x,col,1.)
            place(4*d+y,col,1.)
            T[[col,x,4*d+y],4*d+b] = np.array([2,-2,-2])/eps**2
    if col+1<h:
        W[:,col+1:] = rng.normal(size=(h,h-col-1))*.1
    return jax.tree.map(j.asarray,p),j.asarray(T)


def fit(Y,n,k,h,d,rank,adam,limits):
    x = j.asarray(np.indices((n,n)).reshape(2,-1).T/n)
    B = bank.waves(C['feature_band'])
    p,T = initialize(B,h,d)
    B = j.asarray(B)
    ev,V = j.linalg.eigh(Y@Y.T)
    vals = j.maximum(ev[::-1],0.)
    Z = V[:,::-1][:,:C['components']]*j.sqrt(vals[:C['components']])
    pod = [float(j.sqrt(vals[r:].sum()/vals.sum())) for r in C['widths']]
    D = bank.dictionary(p,x,B,k)
    W = T@bank.solve_last_layer(D@T,Z,rank)
    mask = j.repeat(j.max(abs(k),axis=1)>C['tail'],2)
    def terms(params,x,B,k,Z,mask):
        p,w = params
        G = bank.dictionary(p,x,B,k)@w
        gram = G.T@G
        approx = G@j.linalg.solve(gram,G.T@Z)
        fit = j.sum((Z-approx)**2)/j.sum(Z**2)
        band = j.sum(mask[:,None]*G**2)/j.sum(G**2)
        orth = j.sum((gram-j.eye(rank))**2)
        return j.stack([fit,band,orth])
    def loss(params,wt,*data):
        return j.array([1.,1.,wt])@terms(params,*data)
    data = (x,B,k,Z,mask)
    opt = optax.adam(C['lr'])
    @jax.jit
    def update(params,state,*data):
        v,g = jax.value_and_grad(loss)(params,0.,*data)
        step,state = opt.update(g,state,params)
        return optax.apply_updates(params,step),state,v
    params = (p,W)
    state = opt.init(params)
    log = []
    def record(label):
        t = np.array(terms(params,*data))
        print(label,t,flush=True)
        log.append(dict(stage=label,terms=t.tolist()))
    record('initial')
    curve = []
    best = (np.inf,params)
    for i in range(adam):
        nxt,state,v = update(params,state,*data)
        curve.append(float(v))
        if curve[-1]<best[0]:
            best = (curve[-1],params)
        params = nxt
        if i%200==0: print('Adam',i,curve[-1],flush=True)
    params = best[1]
    record('Adam')
    _,unpack = ravel_pytree(params)
    @jax.jit
    def fg(flat,weight,*data):
        return jax.value_and_grad(lambda y:loss(unpack(y),weight,*data))(flat)
    for stage,count in enumerate(limits):
        if stage:
            p,w = params
            Q,R = j.linalg.qr(bank.dictionary(p,x,B,k)@w,mode='reduced')
            params = (p,w@j.linalg.inv(R))
            record('QR')
        def fun(y):
            val,g = fg(j.asarray(y),stage*C['orth'],*data)
            curve.append(float(val))
            return float(val),np.asarray(g)
        result = minimize(fun,np.array(ravel_pytree(params)[0]),jac=True,method='L-BFGS-B',
                          options=dict(maxiter=count,ftol=1e-15,gtol=1e-13,maxls=40,maxcor=8))
        params = unpack(j.asarray(result.x))
        record('LBFGS-'+str(stage))
        log[-1].update(iterations=int(result.nit),termination=str(result.message))
    p,w = params
    G = bank.dictionary(p,x,B,k)@w
    Q,R = j.linalg.qr(G,mode='reduced')
    proj = Y.T@Q
    _,s,v = j.linalg.svd(proj/j.linalg.norm(proj,axis=1)[:,None],full_matrices=False)
    H = v.T*j.sign(v[j.arange(rank),j.argmax(abs(v),axis=1)])
    O = j.linalg.solve(R,H)
    G = Q@H
    assert float(j.max(abs(G.T@G-j.eye(rank))))<1e-11
    assert np.isfinite(curve).all()
    net = dict(B=B,k=k,W=w,T=O,G=G,singular=s,loss=curve)
    for i,(w,b) in enumerate(p):
        net[f'w{i}'],net[f'b{i}'] = w,b
    diagnostics = [float(j.linalg.norm(Y-G[:,:r]@(G[:,:r].T@Y))/j.linalg.norm(Y)) for r in C['widths']]
    return {a:np.asarray(b) for a,b in net.items()},dict(stages=log,pod=pod,learned=diagnostics)


def train(rec,cases):
    from run import out
    n = C['simulation_grid']
    k = j.asarray(bank.waves(C['band']))
    params = draw(C['train_seed'],C['train_count'])
    assert not np.any(np.all(params[:,None].round(12)==cases[None].round(12),axis=2))
    Y,examples = [],[]
    solve = spectral(n,C['train_steps'],outputs=C['train_outputs'])
    for i,p in enumerate(params):
        u = solve(initial(n,p)[0],p[-1])
        Y.append(bank.center(u,k)/(j.linalg.norm(u[0])/n))
        if i<2: examples.append(u[::4])
        if i%100==0: print('trajectory',i,flush=True)
    Y = j.concatenate(Y).T
    net,meta = fit(Y,C['train_grid'],k,C['hidden'][0],C['tail'],max(C['widths']),C['adam'],C['lbfgs'])
    np.savez(out/'bank.npz',**net)
    for i,u in enumerate(examples):
        G = net['G']
        a,c = bank.project(u,k,G)
        rec.add('projection',i,bank.decode_fn(n)(a,c,k,G),u,(a,c,np.array([[0.,1.,0.]])))
    return dict(training=params.tolist(),**meta)

if __name__=='__main__':
    from audit import network
    k = j.asarray(bank.waves(3))
    Y = j.asarray(np.random.default_rng(15).normal(size=(len(k)*2,10)))
    net,meta = fit(Y,16,k,64,2,4,3,[2,2])
    gap = network(net,n=16)
    assert gap<1e-9 and jax.default_backend()=='gpu'
    print('independent curl gap',gap,flush=True)
