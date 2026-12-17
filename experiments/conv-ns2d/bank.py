"""2D port of ns3d-coordnet/coordnet.py, with a scalar potential and analytic readout.

Real modal rows are interleaved cos,sin times sqrt(2) times unit transverse vector.
"""
import numpy as np
import optax
from flow import jax, j, cfg, tau, fft, ifft, freq, initial, spectral, draw


def waves(k):
    v = [(x,y) for x in range(k+1) for y in range(-k,k+1) if x>0 or y>0]
    return np.asarray(sorted(v,key=lambda p:(p[0]**2+p[1]**2,p)),int)


def polar(k):
    return j.stack([k[:,1],-k[:,0]],1)/j.linalg.norm(k.astype(j.float64),axis=1)[:,None]


def modal(field,k):
    f = fft(field)[...,k[:,0],k[:,1]]
    z = j.einsum('...dk,kd->...k',f,polar(k))
    return np.sqrt(2.)*j.stack((z.real,-z.imag),-1).reshape((*z.shape[:-1],-1))


def centroid(u):
    n = u.shape[-1]
    mass = j.sum(u**2,axis=-3)
    phase = j.exp(1j*tau*j.arange(n)/n)
    return j.angle(j.stack([mass.sum(-1)@phase,mass.sum(-2)@phase],-1))/tau


def rotate(a,c,k):
    z = (a[...,::2]-1j*a[...,1::2])*j.exp(-1j*tau*(c@k.T))
    return j.stack([z.real,-z.imag],-1).reshape(a.shape)


@jax.jit
def center(u,k):
    return rotate(modal(u,k),-centroid(u),k)


@jax.jit
def project(u,k,G):
    c = centroid(u)
    return center(u,k)@G,c


def decode_fn(n):
    @jax.jit
    def decode(a,c,k,G):
        b = rotate(a@G.T,c,k)
        z = (b[...,::2]-1j*b[...,1::2])/np.sqrt(2.)
        v = z[:,None,:]*polar(k).T
        F = j.zeros((a.shape[0],2,n,n),j.complex128)
        F = F.at[:,:,k[:,0],k[:,1]].set(v)
        return ifft(F.at[:,:,-k[:,0],-k[:,1]].set(v.conj()))
    return decode


def trunk(p,x,B):
    angle = tau*(x@B.T)
    h = j.concatenate((j.sin(angle),j.cos(angle)),axis=1)
    for w,b in p:
        h = jax.nn.silu(h@w+b)
    return h


def curls(p,x,B):
    fn = lambda y:trunk(p,y,B)
    dx,dy = [jax.jvp(fn,(x,),(j.broadcast_to(e,x.shape),))[1] for e in j.eye(2)]
    return j.stack([dy,-dx],axis=1)


def dictionary(p,x,B,k):
    n = int(np.sqrt(x.shape[0]))
    V = curls(p,x,B).transpose(2,1,0).reshape(-1,2,n,n)
    return modal(V,k).T


def solve_last_layer(D,Y,rank):
    # Variable projection from the 3D code, using thin QR to avoid squaring conditioning.
    Q,R = j.linalg.qr(D,mode='reduced')
    Z = Q.T@Y
    _,U = j.linalg.eigh(Z@Z.T)
    return jax.scipy.linalg.solve_triangular(R,U[:,::-1][:,:rank],lower=False)


def train(Y,n,k,hidden,rank,updates):
    from jax import random
    x = j.asarray(np.indices((n,n)).reshape(2,-1).T/n)
    B = j.asarray(waves(cfg['feature_band']))
    key = random.PRNGKey(cfg['net_seed'])
    p = []
    d = 2*len(B)
    for h in hidden:
        key,sub = random.split(key)
        p.append((random.normal(sub,(d,h))*np.sqrt(2./d),j.zeros(h)))
        d = h
    opt = optax.adam(cfg['lr'])
    state = opt.init(p)
    def loss(p,x,B,k,Y):
        D = dictionary(p,x,B,k)
        W = jax.lax.stop_gradient(solve_last_layer(D,Y,rank))
        G = D@W
        A = j.linalg.solve(G.T@G,G.T@Y)
        return j.sum((Y-G@A)**2)/j.sum(Y**2)
    @jax.jit
    def update(p,state,x,B,k,Y):
        v,g = jax.value_and_grad(loss)(p,x,B,k,Y)
        step,state = opt.update(g,state,p)
        return optax.apply_updates(p,step),state,v
    history = []
    for i in range(updates):
        p,state,v = update(p,state,x,B,k,Y)
        history.append(float(v))
        if i%100==0:
            print('training',i,history[-1],flush=True)
    D = dictionary(p,x,B,k)
    W = solve_last_layer(D,Y,rank)
    Q,R = j.linalg.qr(D@W,mode='reduced')
    _,S,V = j.linalg.svd(Y.T@Q,full_matrices=False)
    signs = j.sign(V[j.arange(rank),j.argmax(abs(V),axis=1)])
    H = V.T*signs
    T = j.linalg.solve(R,H)
    G = Q@H
    assert j.max(abs(D@W@T-G))<1e-9 and j.max(abs(G.T@G-j.eye(rank)))<1e-11
    assert np.isfinite(history).all() and float(S[-1])>0
    data = dict(k=k,G=G,B=B,W=W,T=T,singular=S,loss=history)
    for i,(w,b) in enumerate(p):
        data[f'w{i}'],data[f'b{i}'] = w,b
    return {name:np.array(v) for name,v in data.items()}


def build_bank(cases):
    n = cfg['train_grid']
    k = j.asarray(waves(cfg['band']))
    params = draw(cfg['train_seed'],cfg['train_count'])
    assert not np.any(np.all(params[:,None].round(12)==cases[None].round(12),axis=2))
    Y = []
    solve = spectral(n,cfg['train_steps'])
    for p in params:
        u = solve(initial(n,p)[0],p[-1])
        Y.append(center(u,k)/(j.linalg.norm(u[0])/n))
    return train(j.concatenate(Y).T,n,k,cfg['hidden'],max(cfg['widths']),cfg['adam'])
