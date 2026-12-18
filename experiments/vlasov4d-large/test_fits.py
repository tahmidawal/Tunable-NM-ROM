"""Small deterministic tests and independent scalar winner checks."""
import numpy as np
from fits import bootstrap, exponent, select, scaling

n = np.array([64, 72, 80, 96, 112])**4
np.testing.assert_allclose(exponent(np.stack([2*n**.75, np.ones(5)]), n), [.75, 0], atol=1e-14)
a = dict(times=[[.1, .01, .08, .01]]*3, scores=[[.03]*6]*3)
r = dict(rows=[dict(results={f'{k}_{x}_{x}_192': a
                            for k in ['fft', 'linear', 'w64'] for x in (64, 72, 80, 96, 112)})]*3,
         stages=['total', 'encode', 'solve', 'decode'])
assert scaling(r)["fft"]["outliers"].tolist() == [0]*5
assert abs(scaling(r)['w64']['stages']['decode']['alpha'][0]) < 1e-10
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
