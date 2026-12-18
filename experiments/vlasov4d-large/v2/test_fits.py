"""Small deterministic tests and independent scalar winner checks."""
import numpy as np
from fits import bootstrap, exponent, select, scaling

n = np.array([64, 72, 80, 96, 112])**4
np.testing.assert_allclose(exponent(np.stack([2*n**.75, np.ones(5)]), n), [.75, 0], atol=1e-14)
grid = [(96,120),(100,120),(108,128),(120,128),(128,144)]
def cell(x,v):
    t = (x*v)**2
    return dict(times=[[t,.1*t,.8*t,.1*t]]*3,scores=[[.02 if x==108 else .003]*2]*3)

r = dict(rows=[dict(results={f'{k}_{x}_{v}_{s}': cell(x,v)
                 for k,s in [('w16',48),('real',16)] for x,v in grid})]*3,
         stages=['total','encode','solve','decode'])
s = scaling(r)
assert s['accurate'].tolist()==[True,True,False,True,True]
assert s['real']['outliers'].tolist()==[0]*5
assert abs(s['w16']['stages']['decode'][0]-1.)<1e-10
for x,v in grid[:2]:
    r['rows'][0]['results'][f'w16_{x}_{v}_48']['scores'][0][0] = .03
assert scaling(r)['real']['stages']=={}
ids = bootstrap(6)
rng = np.random.default_rng(924)
errors = rng.random((6, 9))
cost = np.round(rng.random((6, 9)), 1)+1.
labels = list('abcdefghi')
med = np.median(cost[ids], 1)
e = {'median': np.median(errors[ids], 1), 'worst': errors[ids].max(1)}
eligible = np.arange(9) < 5
for rule in [['median'], ['worst'], ['median', 'worst']]:
    z = select(labels, med, e, np.arange(len(ids)), 8, eligible, rule)
    winners, ratios = [], []
    for i in range(len(ids)):
        choices = sorted(range(5), key=lambda j: (med[i,j], labels[j]))
        w = next((j for j in choices if all(e[k][i, j] <= e[k][i, 8] for k in rule)), None)
        winners.append(None if w is None else labels[w])
        if i and w is not None:
            ratios.append(med[i,w]/med[i,8])
    assert z['winner'] == winners[0] and z['misses'] == winners[1:].count(None)
    for key in labels:
        assert z['frequencies'].get(key, 0) == winners[1:].count(key)
    if winners[0]:
        np.testing.assert_allclose(z['ratio'][1:], np.quantile(ratios, [.025, .975]))
z = select(labels, med, e, np.arange(len(ids)), 8, np.zeros_like(eligible), ['median'])
assert z['winner'] is None and z['misses'] == 2000 and z['ratio'][0] is None
print('selection with ties and unmatched resamples, exponent and timing shape checks passed')
