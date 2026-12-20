import numpy as np
import oblique as o
for d in (1,2,3):
    n=12
    bank=dict(np.load(f'runs/obfit/output/bank{d}.npz'))
    z=o.cases(d,'dev')[0]
    q=o.query(d,n,('Bank',n,n,128),z,bank,False)
    _,y,C=q()
    expected=np.load(f'runs/obfit/output/coef{d}.npz')['C'][0]
    np.testing.assert_allclose(C,expected,atol=1e-12)
    h=(o.spatial(d,n)@(expected@o.basis(bank,d,n)[:C.shape[1]].reshape(C.shape[1],-1)).reshape(4,2*d,-1))
    np.testing.assert_allclose(y,h.reshape(y.shape)+o.dm.background(d,n),atol=1e-13)
    print(d,y.shape,'ok')
