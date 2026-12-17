"""Small analytic tests only. Run locally through jaxrun before any production."""
import json
import numpy as np
import flow as f
import bank as b
import reduced as r
from flow import tau, jax, j, cfg
from pathlib import Path

def main():
    assert jax.default_backend()=='gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision=='highest'
    n,steps,nu = 24,10,0.005
    X,Y = tau*np.array(f.fd.coords(n))
    w,lh,lc = f.fd.taylor_green(n)
    times = np.arange(6)*2
    def factor(lam):
        a = cfg['T']/steps*nu*lam/2
        return ((1.-a)/(1.+a))**times
    checks = {}
    def check(name,x,y,limit=1e-10):
        e = float(np.linalg.norm(np.array(x)-np.array(y))/max(1.,np.linalg.norm(y)))
        print(name,e,flush=True)
        assert e<limit,(name,e)
        checks[name]=e
    u = tau/lc*np.stack([np.sin(X)*np.cos(Y),-np.cos(X)*np.sin(Y)])
    check('CN Taylor Green',f.spectral(n,steps)(u,nu),factor(lc)[:,None,None,None]*u)
    fd,it,res = f.finite_difference(n,steps)(w,nu)
    check('Arakawa Taylor Green',fd,factor(lh)[:,None,None,None]*np.array(fd[0]))
    assert res.max()<=cfg['newton']
    # psi = cos(X)+cos(2Y) gives J(psi,omega)=6 tau^4 sin(X) sin(2Y).
    W = tau**2*(np.cos(X)+4*np.cos(2*Y))
    check('nonlinear sign',f.ifft(f.advect(f.fft(W),f.geometry(n))),6*tau**4*np.sin(X)*np.sin(2*Y))
    k = b.waves(3)
    Ytrain = j.asarray(np.random.default_rng(284).standard_normal((len(k)*2,10)))
    net = b.train(Ytrain,16,j.asarray(k),[12,12],4,2)
    G = net['G']
    check('orthonormal',G.T@G,np.eye(4))
    assert np.all(np.diff(net['singular'])<=0)
    p = [(net[f'w{i}'],net[f'b{i}']) for i in range(2)]
    du = jax.jacfwd(lambda x:b.curls(p,x[None],net['B'])[0])(j.array([.2,.4]))
    check('divergence',du[0,:,0]+du[1,:,1],np.zeros(12))
    M,energy = r.rules(G)
    assert M>=16 and energy>=cfg['energy'] and (M==16 or (G[:M-4]**2).sum(0).min()<cfg['energy'])
    ops = r.operators(G,k,32)
    check('Gauss vs periodic',ops[-1],r.operators(G,k,16,True)[-1])
    a = j.array([.17,.01,-.12,.03])
    x = j.arange(6,dtype=float)*.001
    for fun in [r.residual,r.tangent]:
        v,J = fun(x,a,.01,nu,ops)[:2]
        check(fun.__name__+' derivative',J,jax.jacfwd(lambda y:fun(y,a,.01,nu,ops)[0])(x))
    decode = b.decode_fn(n)
    c = j.array([0.,0.])
    states = decode(j.stack([a,a]),j.stack([c,c+j.array([1/n,0])]),k,G)
    check('frame phase',states[1],np.roll(states[0],1,axis=1))
    check('projected coefficients',b.modal(states[0],k)@G,a)
    check('translation generator',jax.jacfwd(lambda h:b.rotate(G@a,h,k)[:M])(c),-ops[2]@a)
    # Independent advection in velocity form, with the gradient removed by modal testing.
    vx,vy = f.freq(n)
    st = states[0]
    ad = -sum(st[d]*f.ifft(1j*tau*kk*f.fft(st)) for d,kk in enumerate([vx,vy]))
    check('tested advection',(ops[-1]@a)@a,b.modal(ad,k)[:M])
    # Single Taylor-Green streamfunction. Spatial derivatives span both translation directions.
    g = np.array(b.modal(u,k))
    g /= np.linalg.norm(g)
    top = r.operators(g[:,None],k,32)
    for method in cfg['methods']:
        aa,cc,s = r.evolve(method,steps)(j.ones(1),c,nu,top,1e-9)
        check(method+' Taylor Green',aa[:,0],factor(lc),1e-8)
        check(method+' shifts',cc,np.zeros((6,2)),1e-8)
        # A zero-residual exact solution can defeat relative stationarity. Also test a nonlinear step.
        aa,cc,s = r.evolve(method,steps)(a,c,nu,ops,1e-7)
        assert (np.array(s[:,1])==1).all(),s
    print(json.dumps(dict(jax=jax.__version__,gpu=str(jax.devices()),checks=checks),sort_keys=True))

if __name__=='__main__':
    main()
