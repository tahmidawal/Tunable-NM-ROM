"""Data-trained coordinate factors, ordered readout and off-node VP tensors."""
import numpy as np
import scipy.linalg as la
import physics as p
import jax
import jax.numpy as j
import optax

WIDTHS = (8, 12, 16, 24)
RX, RV, D = 48, 32, 96
ITER = 4000


def features(n):
    z = (2*j.pi/n)*j.arange(n)[:,None]*j.arange(1,n//2+1)
    return j.concatenate([j.cos(z),j.sin(z[:,:-1])],1)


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


def init(seed,n,r):
    sizes = [n-1,192,192,r]
    return [(jax.random.normal(key,(i,o),dtype=j.float64)*np.sqrt(2/i),j.zeros(o))
            for key,i,o in zip(jax.random.split(jax.random.key(seed),3),sizes,sizes[1:])]


def trunk_loss(params,x,directions):
    z = mlp(params,x)
    return j.mean((z-directions)**2)+.01*j.mean((z.T@z/len(z)-j.eye(z.shape[1]))**2)


def fit_axis(cov, r, seed, tag, weights, epochs=ITER):
    n = len(cov)
    goals = la.eigh(cov)[1][:,::-1][:,:r]*np.sqrt(n)
    x = features(n)
    layers, loss = optimize(init(seed,n,r),epochs,.003,trunk_loss,x,j.asarray(goals))
    # Finish the supervised fit by an exact least-squares readout, then QR.
    h = x
    for i,(weight,bias) in enumerate(layers[:-1]):
        weights[tag+'w'+str(i)] = np.asarray(weight)
        weights[tag+'b'+str(i)] = np.asarray(bias)
        h = jax.nn.silu(h@weight+bias)
    A = np.column_stack([h,np.ones(n)])
    raw = la.lstsq(A,goals)[0]
    R = la.qr(A@raw,mode='economic')[1]
    beta = raw@la.inv(R)*np.sqrt(n)
    weights[tag+'w2'],weights[tag+'b2'] = beta[:-1],beta[-1]
    weights[tag+'loss'] = loss
    Z = axis(weights,tag)
    np.testing.assert_allclose(Z.T@Z/n,np.eye(r),atol=1e-10)
    return j.asarray(Z/np.sqrt(n))


def axis(w,tag):
    layers = [(j.asarray(w[tag+'w'+str(i)]),j.asarray(w[tag+'b'+str(i)])) for i in range(3)]
    return np.asarray(mlp(layers,features(len(layers[0][0])+1)))


@jax.jit
def moments(f):
    n,m = len(f),f.shape[-1]
    g = f-p.eq(m)
    # Exchange symmetry makes the two spatial and both velocity unfoldings equivalent.
    x,v = g.reshape(n,-1),g.reshape(-1,m)
    s = j.sum(g*g)
    return x@x.T/s,v.T@v/s


@jax.jit
def reduce(f,U,V):
    g = f-p.eq(f.shape[-1])
    g = g/j.linalg.norm(g)
    for P in (U,U,V,V):
        g = j.tensordot(g,P,axes=(0,0))
    return g


def snapshots(params):
    for i,(a,k) in enumerate(params):
        yield p.initial(*p.REF,a)
        for part in p.stream(p.REF,a,k,p.STEPS):
            yield part[0]
        print('snapshots',i,flush=True)


@jax.jit
def project_spatial(data,S):
    return j.einsum('fdij,dk->fkij',data,S)


def train(r):
    params = p.cases('train')
    w = {}
    Cx = Cv = 0.
    for f in snapshots(params):
        x,v = jax.device_get(moments(f))
        Cx += x
        Cv += v
    del f
    U = fit_axis(Cx,RX,p.SEEDS['net'],'x',w)
    V = fit_axis(Cv,RV,p.SEEDS['net']+1,'v',w)
    print('axis networks fitted',flush=True)
    data = j.stack([reduce(f,U,V) for f in snapshots(params)]).reshape(-1,RX*RX,RV,RV)
    cov = j.einsum('fdij,feij->de',data,data)
    spectrum,dirs = la.eigh(np.asarray(cov))
    S = dirs[:,::-1][:,:D]
    w.update(spatial=S.reshape(RX,RX,D),spatial_spectrum=spectrum[::-1])
    proj = np.asarray(project_spatial(data,j.asarray(S))).reshape(len(data),-1)
    del data
    _,s,vt = la.svd(proj,full_matrices=False)
    width = max(WIDTHS)
    basis = vt[:width]
    codes = proj@basis.T
    w.update(core=basis.reshape(width,D,RV,RV),spectrum=s)
    readout = np.linalg.norm(proj-codes@basis,axis=1)
    outside = np.sqrt(np.maximum(0.,1.-np.sum(proj*proj,axis=1)))
    r.update(train=params,mesh=p.REF,train_frames=p.FRAMES+1,width=width,iterations=ITER,
             architecture=[[n-1,192,192,q] for n,q in zip(p.REF,(RX,RV))],spatial=D,
             objectives={t:w[t+'loss'][[0,-1]] for t in ['x','v']},rate=.003,
             readout=readout,outside=outside,relative=np.hypot(readout,outside))
    assert all(np.isfinite(v).all() for v in w.values())
    np.savez(p.OUT/'weights.npz',**w)
    np.savez(p.OUT/'codes.npz',C=codes)
    for i,target in enumerate(np.split(proj,len(params))):
        np.savez(p.OUT/f'target{i}.npz',data=target)
    print('training readout',max(readout),max(r['relative']),flush=True)


def smoke():
    assert jax.default_backend() == 'gpu'
    w = {}
    U,V = [fit_axis(np.eye(n),r,7,t,w,3) for n,r,t in [(16,8,'x'),(24,6,'v')]]
    f = p.initial(16,24,.031)
    x,v = moments(f)
    for M in [x,v]:
        np.testing.assert_allclose(j.trace(M),1.,atol=1e-12)
    z = reduce(f,U,V)
    assert z.shape == (8,8,6,6)
    assert project_spatial(z.reshape(1,64,6,6),j.eye(64)).shape == (1,64,6,6)
    print('GPU smoke passed, synthetic subspace readout and product projection')


if __name__ == '__main__':
    smoke()
