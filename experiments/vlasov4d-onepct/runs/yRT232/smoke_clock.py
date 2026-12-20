import numpy as np
import race as t
for d,n in [(2,20)]:
    param=(.87,.36)
    bank=dict(np.load(f'runs/sFit{d}/output/bank.npz'))
    proof={}
    ref,row=t.truth(d,n,param,bank,proof)
    print(row['outside'],row['fine'][:,0])
    for m in (*t.RULES,*t.GRID,'RankHi','Lin'):
        spec=(m,12,16,8)
        key='_'.join(map(str,spec))
        c=t.inspect(spec,n,d,param,bank,ref,proof,1)
        print(key,c['error'][:,0])
        np.testing.assert_allclose(c['error'][-1:],c['final_error'],atol=1.e-10)
        if m in t.GRID:
            np.testing.assert_allclose(proof[key+'_sample'],proof[key+'_source'],atol=1e-10)
