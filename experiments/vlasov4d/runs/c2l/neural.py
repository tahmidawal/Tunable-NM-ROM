"""Shared SiLU velocity factors, four-coordinate reconstruction and weak tensors.

Fourier inputs and He initialization follow unified-head-span/ns/vendor/coordnet.
The trained trunk is shared across velocity axes. The output is a dense map
of the two trunk evaluations and the spatial harmonic product layer.
"""
import numpy as np
import scipy.linalg as la
from scipy.signal import resample
import physics as p
import bank
import jax
import jax.numpy as j
import optax


def features(v):
    z = j.pi*j.arange(1,15)[None,:]*v[:,None]/6
    return j.concatenate((j.cos(z),j.sin(z)),1)


def mlp(layers,inputs):
    z = inputs
    for a,b in layers[:-1]:
        z = jax.nn.silu(z@a+b)
    return z@layers[-1][0]+layers[-1][1]


def optimize(layers,iterations,lr,objective,*args):
    tx = optax.adam(optax.cosine_decay_schedule(lr,iterations,alpha=.0001))

    # scan must see training data as arguments, never as embedded constants.
    def iterate(theta,opt,*inputs):
        def update(state,_):
            theta,opt = state
            loss,grad = jax.value_and_grad(objective)(theta,*inputs)
            updates,opt = tx.update(grad,opt,theta)
            return (optax.apply_updates(theta,updates),opt),loss
        return jax.lax.scan(update,(theta,opt),None,length=iterations)
    (trained,_),trace = jax.jit(iterate)(layers,tx.init(layers),*args)
    return trained,np.asarray(trace)


def init(seed):
    sizes = [28,128,128,40]
    return [(jax.random.normal(key,(i,o),dtype=j.float64)*np.sqrt(2/i),j.zeros(o))
            for key,i,o in zip(jax.random.split(jax.random.key(seed),3),sizes,sizes[1:])]


def trunk_loss(params,x,directions):
    z = mlp(params,x)
    return j.mean((z-directions)**2)+.01*j.mean((z.T@z/len(z)-j.eye(z.shape[1]))**2)


def joint_loss(params,x,core,targets,sig):
    # Exact sum of 4D reconstruction losses with frozen left snapshot codes,
    # up to the constant residual orthogonal to those codes. X.T X / n^2 = I.
    z = mlp(params,x)
    diff = z@core@z.T-targets
    return j.sum(diff**2*sig[:,None,None,None]**2)/j.sum(sig**2)


def order(physical, z):
    # Full product QR factors into shared 1D QRs. SVD in that span orders
    # the learned output map by relative energy of complete training fields.
    Q,R = la.qr(z,mode='economic')
    proj = Q.T@physical@Q
    u,s,vt = la.svd(proj.reshape(len(proj),-1),full_matrices=False)
    inv = la.inv(R)
    core = inv@vt[:40].reshape(40,13,40,40)@inv.T
    return core,u[:,:40],s


def train(kind,quick=False):
    n,m = 16,64
    X,V = bank.tables(n,m)
    qv,rv = la.qr(V,mode='economic')
    data,old = [],[]
    for a,k in p.cases(kind,False)[:1 if quick else 10]:
        u = p.solve(kind,n,m,a,k,8 if quick else 512,frames=4 if quick else 32)
        u = j.concatenate([p.initial(kind,n,m,a)[None],u])
        modes = np.asarray(
            j.asarray(X.T/n**2)@u.reshape(len(u),n*n,m*m))
        old.append(modes@qv)
        perturb = modes.copy()
        perturb[:,0] -= np.asarray(p.eq(kind,m)).reshape(-1)
        scale = np.asarray(p.norms(u-p.eq(kind,m)))/n
        data.append((perturb/scale[:,None,None]).reshape(len(u),13,m,m))
    oldB,_ = bank.learn(np.concatenate(old*4 if quick else old),np.eye(13),rv,16)
    data = np.concatenate(data)
    if quick:
        data = np.tile(data,(9,1,1,1)) + np.random.default_rng(6).normal(size=(45,13,64,64))*1e-7
    unfolded = data.reshape(-1,m,m)
    cov = np.einsum('bij,bkj->ik',unfolded,unfolded,optimize=True)
    cov += np.einsum('bji,bjk->ik',unfolded,unfolded,optimize=True)
    # Fourier interpolation supplies a continuous training target between
    # velocity nodes. No test solution or analytic velocity modes are fitted.
    directions = la.eigh(cov)[1][:,::-1][:,:40]*np.sqrt(m)
    x = features(j.arange(128)*12/128-6)
    layers,loss = optimize(init(20261218),8 if quick else 8000,.003,trunk_loss,
                           x,j.asarray(resample(directions,128,axis=0)))
    core,U,s = order(data,np.asarray(mlp(layers,x[::2])))
    targets = (U.T@data.reshape(len(data),-1)).reshape(core.shape[:2]+(64,64))/s[:40,None,None,None]
    layers,refine = optimize(layers,3 if quick else 512,1e-5,joint_loss,x[::2],
                             j.asarray(core),j.asarray(targets),j.asarray(s[:40]))
    core,_,s = order(data,np.asarray(mlp(layers,x[::2])))
    weights = dict(core=core,old=oldB,spectrum=s,loss=loss,refine=refine)
    for i,(w,bias) in enumerate(layers):
        weights['w'+str(i)],weights['b'+str(i)] = np.asarray(w),np.asarray(bias)
    assert all(np.isfinite(v).all() for v in weights.values())
    return weights


def velocity(weights,v,r):
    layers = [(j.asarray(weights['w'+str(i)]),j.asarray(weights['b'+str(i)])) for i in range(3)]
    z = np.asarray(mlp(layers,features(j.asarray(v))))
    # sqrt(m*m) converts orthonormal Euclidean columns to unit RMS.
    B = (z@weights['core'][:r]@z.T)*64
    return B.reshape(r,13,-1).transpose(2,1,0)


def fourier(v,d=64):
    # Normalized real modes. At training nodes the last cosine is Nyquist.
    h = np.arange(1,d//2+1)*np.pi/6
    a = v[:,None]*h
    c,s = np.cos(a)*np.sqrt(2),np.sin(a)*np.sqrt(2)
    c[:,-1] /= np.sqrt(2)
    return (np.column_stack([np.ones(len(v)),c,s[:,:-1]]),
            np.column_stack([np.zeros(len(v)),-s*h,(c*h)[:,:-1]]))


def select(weights,r):
    v = np.arange(64)*12/64-6
    A = fourier(v)[0]/64
    V = velocity(weights,v,r).transpose(1,2,0).reshape(13,r,64,64)
    rows = (A.T@V@A).transpose(0,2,3,1).reshape(-1,r)
    energy = rows**2
    total = energy.sum(0)
    np.testing.assert_allclose(total,1.,atol=1e-8)
    order = np.argsort(-energy.sum(1),kind='stable')
    coverage = np.cumsum(energy[order],axis=0)/total
    M = max(4*r,4*((np.flatnonzero(coverage.min(1)>=.98)[0]+4)//4))
    return order[:M],float(coverage[M-1].min())


def operators(weights,kind,r,b,selection):
    """Galerkin QR and tensor quadrature. Here g=f-F, so E acts on both g and F."""
    idx,seen = selection
    v = (np.arange(b)+.375)*12/b-6
    V = velocity(weights,v,r)
    G,D = fourier(v)
    X,dX = bank.space(7,.375)
    h = p.maxwell(kind,v,np)
    F = np.outer(h,h).reshape(-1)
    coeff = (G.T@V.transpose(1,2,0).reshape(13,r,b,b)@G/b**2)
    A = coeff.transpose(0,2,3,1).reshape(-1,r)[idx]
    Q,R = la.qr(A,mode='economic')
    left = la.solve_triangular(R,Q.T)
    mix = np.zeros((13*64*64,r))
    mix[idx] = left.T
    mix = mix.reshape(13,64,64,r).transpose(0,3,1,2)
    def effective(U,W):
        return (U@mix@W.T).reshape(13,r,b*b).transpose(2,0,1)
    L = np.zeros((r,r))
    J = np.zeros_like(L)
    H = np.zeros((r,r,r))
    P = effective(G,G)
    cold = np.zeros((r,2))
    cold[:,1] = np.einsum('v,vxr->r',F,P[:,1:3])/np.sqrt(2)/b**2
    wave = np.r_[1,np.tile((bank.WAVE**2).sum(1),2)]
    rho = 144*V.mean(0)
    # Rows of P are the M weak tests after multiplication by R^-1 Q^T.
    for d,vel in enumerate((np.repeat(v,b),np.tile(v,b))):
        E = dX[d]@(rho/wave[:,None])
        dv = effective(D,G) if d==0 else effective(G,D)
        drift = (dX[d].T@X)/len(X)
        L += np.einsum('vxt,xy,vyr,v->tr',P,drift,V,vel,optimize=True)/b**2
        force = X.T@E/len(X)
        J -= (F@dv.reshape(b*b,-1)).reshape(13,r).T@force/b**2
        electric = np.einsum('ax,ay,ap->xyp',X,X,E,optimize=True)/len(X)
        pair = dv.reshape(b*b,-1).T@V.reshape(b*b,-1)/b**2
        H -= np.einsum('xtyr,xyp->trp',pair.reshape(13,r,13,r),electric,optimize=True)
    return (cold,L,J,H),dict(M=len(idx),seen=seen,condition=float(np.linalg.cond(R)),m=49*b*b)


def baseline(weights):
    (start,L,H),meta = bank.operators(weights['old'],36)
    return (start,L,np.zeros_like(L),H),meta


@jax.jit
def evolve(ops,a,k,steps,tol):
    cold,L,J,H = ops
    h = .5*p.T/steps
    B = h*(k*L+J/k)
    A = j.eye(len(B))-B
    inv = j.linalg.inv(A)
    quad = h*H/k
    def nonlinear(c):
        return (quad@c)@c
    def step(_,state):
        c,worst,iters = state
        base = c+B@c+nonlinear(c)
        scale = j.linalg.norm(c)
        def residual(x):
            return base+nonlinear(x)-A@x
        def update(state):
            x,res,it = state
            y = x+inv@res
            return y,residual(y),it+1
        def more(state):
            x,res,it = state
            return (j.linalg.norm(res)>tol*scale)&(it<60)
        x,res,it = jax.lax.while_loop(more,update,(c,residual(c),0))
        return x,j.maximum(worst,j.linalg.norm(res)/scale),iters+it
    def block(state,_):
        state = jax.lax.fori_loop(0,steps//4,step,state)
        return state,state[0]
    (_,err,it),W = jax.lax.scan(block,(cold[:,0]+a*cold[:,1],0.,0),None,length=4)
    return W,err,it


def decode_data(weights,kind,n,r):
    X, _ = bank.space(n)
    v = np.arange(n)*12/n-6
    if r:
        V = velocity(weights,v,r)
        offset = p.eq(kind,n).reshape(-1)
    else:
        V = np.einsum('vi,xir->vxr',bank.velocity(v)[0],weights['old'],optimize=True)
        offset = np.zeros(n*n)
    return jax.device_put((X,V,offset))


@jax.jit
def decode(data,w):
    X,V,offset = data
    return X@(V@w).T+offset


if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    W = train('L',True)
    sel = select(W,8)
    ops,meta = operators(W,'L',8,24,sel)
    assert meta['seen']>=.98
    one = (np.array([[1.,0.]]),np.array([[-.1]]),np.zeros((1,1)),np.zeros((1,1,1)))
    C,err,_ = evolve(one,.1,.5,64,1e-13)
    np.testing.assert_allclose(C[-1,0],((1-.00625)/(1+.00625))**64,atol=1e-12)
    print('MLP training, projection, visibility, weak operators and CN passed',meta)
