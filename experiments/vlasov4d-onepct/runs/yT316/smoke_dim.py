"""Tiny nonlinear and marginal tests on open training parameters."""
import sys
import numpy as np
import jax
import dimensions as m
import physics as p
import study as s

assert jax.default_backend()=='gpu'
a,k=p.cases('L',False)[0]
if sys.argv[1]=='grid':
    x,v=6,8
    for d in (1,2,3):
        y=m.truth(d,x,v,32,a,k)
        assert y.shape==(4,)+(x,)*d+(v,)*d
        if d==2: np.testing.assert_allclose(y,p.solve('L',x,v,a,k,32),atol=1e-12)
        dest=m.project(y,*m.transfer(d,x,v,8,8,'ref'))
        pr,amp=jax.device_get(m.project_wave(dest,m.background(d,v),m.H(v)))
        for arm in ['FD8','Lin2','Delta']:
            t,f,C=m.query(d,8,(arm,x,v,32),a,k,None)()
            e,b,w,sm=m.evidence(f,dest,m.background(d,v))
            assert np.isfinite(e).all()
        print(d,dest.shape,pr.shape)
else:
    w=dict(np.load('../vlasov4d/runs/s2l/weights.npz'))
    Z=np.asarray(m.trunk(w,64))
    core=np.random.default_rng(8).normal(size=(24,5,40))
    V,R=np.linalg.qr(Z)
    q=np.linalg.qr(core.reshape(24,-1).T)[0]
    core=q.T.reshape(24,5,40)@np.linalg.inv(R.T)*8
    ops,setting=m.assemble(Z,core,24,96)
    n=12
    d=2
    y=m.truth(d,6,12,32,a,k)
    dest=m.project(y,*m.transfer(d,6,12,n,n,'ref'))
    pr,amp=jax.device_get(m.project_wave(dest,m.background(d,n),m.H(n)))
    C=np.random.default_rng(8).normal(size=(4,24))*1e-5
    f=m.decode(d,C,m.space(np.arange(n)*2*np.pi/n),Z,m.cold.cardinal(64,n)[0],core,m.H(n))
    h=m.space(np.arange(n)*2*np.pi/n)@np.tensordot(C,core[:24],axes=1)@(m.cold.cardinal(64,n)[0]@Z).T
    e=m.residual(h,pr,amp,np.asarray(m.H(n)),d)
    np.testing.assert_allclose(e,m.evidence(f,dest,m.background(d,n))[0][:,0],atol=1e-10)
    print('Marginal readout and score OK',setting)
