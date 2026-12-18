"""Shared SiLU velocity factors, four-coordinate reconstruction and weak tensors.

Fourier inputs and He initialization follow unified-head-span/ns/vendor/coordnet.
The trained trunk is shared across velocity axes. The output is a dense map
of the two trunk evaluations and the spatial harmonic product layer.
"""
import numpy as np
import scipy.linalg as la
from scipy.signal import resample
import physics as p
import jax
import jax.numpy as j
import optax


def features(v):
    z = j.pi*j.arange(1,37)[None,:]*v[:,None]/6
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
    sizes = [72,192,192,64]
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
    core = inv@vt[:64].reshape(64,13,64,64)@inv.T
    return core,u[:,:64],s


# Additional modes retain a quadratic beat on each axis along with the mean.
WAVE = np.vstack([p.Q, p.Q[0]-p.Q[2], p.Q[1]-p.Q[3]])
WIDTHS = (32, 48, 64)
MESH = (80, 96)
NTRAIN = 48


def space(n, shift=0.):
    z = (np.arange(n)+shift)*2*np.pi/n
    Z = np.stack(np.meshgrid(z, z, indexing='ij'), -1).reshape(-1, 2)
    phase = Z @ WAVE.T
    X = np.column_stack([np.ones(n*n), np.sqrt(2)*np.cos(phase), np.sqrt(2)*np.sin(phase)])
    dX = np.stack([np.column_stack([np.zeros(n*n), -X[:, 7:]*w, X[:, 1:7]*w]) for w in WAVE.T])
    return X, dX


@jax.jit
def compress(f, X):
    n, m = len(f), f.shape[-1]
    g = (f-p.eq(m)).reshape(n*n, m*m)
    return (X.T@g/(n*j.linalg.norm(g))).reshape(13, m, m)


def fit(data, quick=False):
    m = data.shape[-1]
    unfolded = data.reshape(-1, m, m)
    cov = np.einsum('bij,bkj->ik', unfolded, unfolded, optimize=True)
    cov += np.einsum('bji,bjk->ik', unfolded, unfolded, optimize=True)
    directions = la.eigh(cov)[1][:, ::-1][:, :64]*np.sqrt(m)
    x = features(j.arange(2*m)*6/m-6)
    layers, loss = optimize(init(p.SEEDS['net']), 3 if quick else 8000, .003, trunk_loss,
                            x, j.asarray(resample(directions, 2*m, axis=0)))
    core, U, s = order(data, np.asarray(mlp(layers, x[::2])))
    targets = (U.T@data.reshape(len(data), -1)).reshape(64, 13, m, m)/s[:64, None, None, None]
    layers, refine = optimize(layers, 2 if quick else 512, 1e-5, joint_loss, x[::2],
                              j.asarray(core), j.asarray(targets), j.asarray(s[:64]))
    core, _, s = order(data, np.asarray(mlp(layers, x[::2])))
    weights = dict(core=core, spectrum=s, loss=loss, refine=refine)
    for i, (w, bias) in enumerate(layers):
        weights['w'+str(i)], weights['b'+str(i)] = np.asarray(w), np.asarray(bias)
    assert all(np.isfinite(v).all() for v in weights.values())
    return weights


def train(r):
    X = j.asarray(space(MESH[0])[0])
    data = []
    params = p.cases('train')
    for i, (a, k) in enumerate(params):
        data.append(np.asarray(compress(p.initial(*MESH, a), X)))
        for piece in p.stream(MESH, a, k, p.STEPS, NTRAIN):
            data.append(np.asarray(compress(piece[0], X)))
        print('training snapshots', i, len(data), flush=True)
    data = np.stack(data)
    weights = fit(data)
    r.update(mesh=MESH, train=params, train_frames=NTRAIN+1, width=64,
             layers=[72, 192, 192, 64], iterations=[8000, 512], rates=[.003, 1e-5],
             objectives={k: weights[k][[0,-1]] for k in ['loss', 'refine']})
    print(r['objectives'], flush=True)
    np.savez(p.OUT/'weights.npz', **weights)
    # Training-only reference for independent verification of the final readout.
    basis = velocity(weights, np.arange(96)*12/96-6, 64).transpose(2, 1, 0).reshape(64, -1)/96
    targets = data.reshape(len(data), -1)
    C = targets@basis.T
    r['readout'] = [np.linalg.norm(targets[i:i+8]-C[i:i+8]@basis, axis=1)
                    for i in range(0, len(data), 8)]
    np.savez(p.OUT/'codes.npz', C=C)
    for i in range(0, len(data), 40):
        np.savez(p.OUT/f'target{i}.npz', data=data[i:i+40])


def velocity(weights,v,r):
    layers = [(j.asarray(weights['w'+str(i)]),j.asarray(weights['b'+str(i)])) for i in range(3)]
    z = np.asarray(mlp(layers,features(j.asarray(v))))
    # sqrt(m*m) converts orthonormal Euclidean columns to unit RMS.
    B = (z@weights['core'][:r]@z.T)*96
    return B.reshape(r,13,-1).transpose(2,1,0)


def fourier(v,d=96):
    # Normalized real modes. At training nodes the last cosine is Nyquist.
    h = np.arange(1,d//2+1)*np.pi/6
    a = v[:,None]*h
    c,s = np.cos(a)*np.sqrt(2),np.sin(a)*np.sqrt(2)
    c[:,-1] /= np.sqrt(2)
    return (np.column_stack([np.ones(len(v)),c,s[:,:-1]]),
            np.column_stack([np.zeros(len(v)),-s*h,(c*h)[:,:-1]]))


def select(weights,r):
    v = np.arange(96)*12/96-6
    A = fourier(v)[0]/96
    V = velocity(weights,v,r).transpose(1,2,0).reshape(13,r,96,96)
    rows = (A.T@V@A).transpose(0,2,3,1).reshape(-1,r)
    energy = rows**2
    total = energy.sum(0)
    np.testing.assert_allclose(total,1.,atol=1e-8)
    order = np.argsort(-energy.sum(1),kind='stable')
    coverage = np.cumsum(energy[order],axis=0)/total
    M = max(4*r,4*((np.flatnonzero(coverage.min(1)>=.98)[0]+4)//4))
    return order[:M],float(coverage[M-1].min())


def operators(weights,r,b,selection):
    """Galerkin QR and tensor quadrature. Here g=f-F, so E acts on both g and F."""
    idx,seen = selection
    v = (np.arange(b)+.375)*12/b-6
    V = velocity(weights,v,r)
    G,D = fourier(v)
    X,dX = space(101,.375)
    h = np.exp(-.5*v*v)/np.sqrt(2*np.pi)
    F = np.outer(h,h).reshape(-1)
    coeff = (G.T@V.transpose(1,2,0).reshape(13,r,b,b)@G/b**2)
    A = coeff.transpose(0,2,3,1).reshape(-1,r)[idx]
    Q,R = la.qr(A,mode='economic')
    left = la.solve_triangular(R,Q.T)
    mix = np.zeros((13*96*96,r))
    mix[idx] = left.T
    mix = mix.reshape(13,96,96,r).transpose(0,3,1,2)
    def effective(U,W):
        return (U@mix@W.T).reshape(13,r,b*b).transpose(2,0,1)
    L = np.zeros((r,r))
    J = np.zeros_like(L)
    H = np.zeros((r,r,r))
    P = effective(G,G)
    cold = np.zeros((r,2))
    cold[:,1] = np.einsum('v,vxr->r',F,P[:,1:5])/np.sqrt(2)/b**2
    wave = np.r_[1,np.tile((WAVE**2).sum(1),2)]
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
    return (cold,L,J,H),dict(M=len(idx),seen=seen,condition=float(np.linalg.cond(R)),m=101**2*b*b)


@jax.jit
def encode(cold, a):
    return cold[:, 0]+a*cold[:, 1]


@jax.jit
def evolve(ops,c0,k,steps,tol):
    L,J,H = ops
    k = k/p.K0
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
        state = jax.lax.fori_loop(0,steps//p.FRAMES,step,state)
        return state,state[0]
    (_,err,it),W = jax.lax.scan(block,(c0,0.,0),None,length=p.FRAMES)
    return W,err,it


def decode_data(weights, n, m, r):
    X = space(n)[0]
    V = velocity(weights, np.arange(m)*12/m-6, r)
    return jax.device_put((X, V, p.eq(m).reshape(-1)))


@jax.jit
def decode(data, w):
    X, V, offset = data
    return X@(V@w).T+offset


def smoke():
    assert jax.default_backend() == 'gpu'
    # Only synthetic columns. Exercise the optimizer and QR on a small grid.
    rng = np.random.default_rng(37)
    X, _ = space(64)
    np.testing.assert_allclose(X.T@X/len(X), np.eye(13), atol=1e-12)
    v = np.arange(96)/8-6
    x = features(j.asarray(v))
    layers, trace = optimize(init(8), 3, .003, trunk_loss, x, j.asarray(rng.normal(size=(96, 64))))
    assert trace[-1] < trace[0]
    z = np.asarray(mlp(layers, x))
    raw = rng.normal(size=(4, 13, 64, 64))
    basis = la.qr(raw.reshape(4, -1).T, mode='economic')[0].T.reshape(raw.shape)
    inv = la.inv(la.qr(z, mode='economic')[1])
    weights = dict(core=inv@basis@inv.T)
    for i, (w, bias) in enumerate(layers):
        weights['w'+str(i)], weights['b'+str(i)] = np.asarray(w), np.asarray(bias)
    sel = select(weights, 4)
    ops, meta = operators(weights, 4, 24, sel)
    assert meta['seen'] >= .98
    one = (np.array([[-.1*p.K0/.5]]), np.zeros((1, 1)), np.zeros((1, 1, 1)))
    C, err, _ = evolve(one, encode(j.array([[0., 1.]]), .1), .5, 96, 1e-12)
    d = .05*p.T/96
    np.testing.assert_allclose(C[-1, 0], .1*((1-d)/(1+d))**96, atol=1e-13)
    assert float(err) < 1e-12
    table = decode_data(weights, 8, 12, 4)
    np.testing.assert_allclose(decode(table, j.zeros(4))[0], p.eq(12).ravel())
    assert all(np.isfinite(u).all() for u in ops)
    print('Synthetic neural and CN checks passed', meta)


if __name__ == '__main__':
    smoke()
