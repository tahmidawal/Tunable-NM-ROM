"""Synthetic paired draws with an arbitrary multiplicative case effect."""
import numpy as np
from analyze import fit,window,rescore
from pathlib import Path
from tempfile import TemporaryDirectory
rng = np.random.default_rng(20261211)
draws = rng.integers(0,4,(2000,4))
x = np.array([16,64,256,1024])
for power in (0.,.5,1.1):
    y = x[:,None]**power*np.array([.2,4.,3.,5.])
    np.testing.assert_allclose(fit(x,y,draws),[power]*3,atol=1e-12)
assert window([1,2,3,4],{1:.2,2:.8,3:1,4:.9})==([2,3,4],True)
assert window([1,2,3,4],{1:.7,2:.6,3:1,4:.9})==([2,3,4],False)
print('paired bootstrap and suffix checks passed')

# A changed sample or a mislabeled negative control must stop the report.
with TemporaryDirectory() as tmp:
    path = Path(tmp)
    refs = [np.arange(1,13,dtype=float).reshape(3,2,2)*s for s in (1,2)]
    row = dict(accepted=True,method='Model',side=2,runs=[],audit=dict(controls=[]))
    for i,a in enumerate(refs):
        f = f'Model_2_{i}.npz'
        np.savez(path/f,w=np.ones(1),sample=a)
        row['runs'].append(dict(archive=f,case=i,errors=[0.,0.,0.],part='total',rep=0))
        other = refs[1-i]
        row['audit']['controls'].append([np.linalg.norm(a[-1]-other[-1])/np.linalg.norm(other[0]),
                                        np.linalg.norm(a[-2]-a[-1])/np.linalg.norm(a[0])])
    args = (row,dict(outputs=2,d=2),path,refs,None)
    assert rescore(*args)['worst']==0
    row['audit']['controls'][0][0]=0.
    with np.testing.assert_raises(AssertionError):
        rescore(*args)
    row['accepted']=False
    np.savez(path/'Model_2_0.npz',w=np.ones(1),sample=refs[1])
    with np.testing.assert_raises(AssertionError):
        rescore(*args)
print('archive sample and control corruption detected')

# Selection must use raw errors, minimize over methods and sizes, and reject
# even a much faster cell when it is inadmissible or just misses the target.
from comparisons import compare
def cell(name,L,error,time,ok=True):
    return dict(method=name,side=L,errors=[error]*4,median=error,steps=5,accepted=ok,
                medians={'total' if name=='Model' else name:[time]*4})

fixture = dict(config=dict(sizes=[4,8,16]),job=dict(id='test'),claim=dict(fastest='A'),
               observations=[cell('Model',16,.01,10),cell('A',16,.0001,40),
                             cell('A',8,.01,8),cell('A',4,.01000001,1),cell('B',4,.003,2,False),
                             cell('B',8,.009,9)],
               curves={'total':dict(sides=[16],seconds=[10]),
                       'A':dict(sides=[4,8,16],seconds=[1,8,40]),
                       'B':dict(sides=[8],seconds=[9])})
screen = compare(fixture)
assert screen['error_ratio']==100
assert screen['post_data']['time_multiple']==.8
assert screen['post_data']['selected']['side']==8
assert screen['post_data']['eligible']==3
print('unrounded eligibility, equal-error inclusion and time direction passed')
