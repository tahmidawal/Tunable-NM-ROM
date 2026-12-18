"""Tiny synthetic cross-check of the independent readout, charge and score paths."""
import numpy as np
import jax
import jax.numpy as j
import neural
import physics as p
import measure
import verify_panels as check

assert jax.default_backend() == 'gpu'
rng = np.random.default_rng(92)
n, m = 64, 8
a, k = 1.5e-5, .5
X = j.asarray(neural.space(n)[0])
truth = j.stack([p.initial(n, m, a), p.initial(n, m, 1.1*a)])
proj, orth, amp = map(np.asarray, measure.compress(truth, X))
d = dict(proj=proj, orth=orth, amp=amp)
g, op = measure.linear_encode(a, k, m, 96, True)
C = measure.linear_solve(g, op, 2, 2, True)
L = X[:, [1,2,3,4,7,8,9,10]]
u = measure.linear_decode(L, p.eq(m).ravel(), C)
gate = check.Gate()
layers = neural.init(17)
weights = dict(core=rng.normal(size=(64,13,64,64))*1e-7)
for i, (w, b) in enumerate(layers):
    weights[f'w{i}'], weights[f'b{i}'] = np.asarray(w), np.asarray(b)
basis = check.decoder(weights, m)
W = rng.normal(size=(2, 3))*1e-7
v = measure.model_decode(neural.decode_data(weights, n, m, 3), W)
for field, width, codes in [(u, None, np.asarray(C)), (v, 3, W)]:
    e, block, stats, rows, ef, mode, sample = jax.device_get(measure.assess(field, truth, k))
    gate.compare(e, check.rescore(block))
    check.check_moments(gate, dict(x_stats=stats, x_rows=rows, x_ef=ef, x_mode=mode), 'x', m)
    h, dist = check.trajectory(gate, d, n, m, basis, width, codes, sample, e)
    gate.compare(dist(2*h), e, 'swap')
print('Synthetic reconstruction checks', gate.finish())
