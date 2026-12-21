"""Tiny GPU-only wiring tests. Never draw a held-out case here."""
import numpy as np
import jax
import jax.numpy as j
import diagnose as d
import neural as net
import physics as p


def main():
    assert jax.default_backend()=='gpu' and jax.config.jax_enable_x64
    assert jax.config.jax_default_matmul_precision=='highest'
    kind='L'
    f=p.solve(kind,8,16,.001,.5,32)
    assert np.max(abs(np.asarray(f).mean((1,2,3,4))-float(f[0].mean())))<1e-12
    h=d.resample_perturb(f[0],kind,16)
    np.testing.assert_allclose(h[::2,::2],f[0],atol=1e-13)
    w=net.train(kind,quick=True,m=96)
    assert w['native']==96 and w['core'].shape==(40,13,40,40)
    w=dict(np.load('../vlasov4d/runs/s2l/weights.npz'))
    ops,meta=net.operators(w,kind,8,32,net.select(w,8))
    c,err,it=net.evolve(ops,.001,.5,64,1e-10)
    print('residual',err,it,meta)
    assert np.isfinite(c).all()
    for interp in (True,False):
        tab=d.tables(w,kind,16,8,interp)
        y=d.decode(tab,c)
        x,q,a=d.projected(h,tab[0],tab[-1])
        score,sums=d.block(y[0],h.reshape(256,256),tab[-1])
        np.testing.assert_allclose(score,np.sqrt(np.sum(sums[0])/np.sum(sums[1])))
        print('shape',y.shape,x.shape,'score',score)
    print('Smoke passed',jax.devices(),y.dtype)


if __name__=='__main__':
    main()
