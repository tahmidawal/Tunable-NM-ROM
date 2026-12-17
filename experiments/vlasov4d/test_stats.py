"""Adversarial test of the Q3 bootstrap against literal resampling."""
import numpy as np
from fits import fit, B, SEED


def test():
    x = np.array([1., .5, .25, .125])
    y = np.array([[.9,.25,.06,.016], [1,.24,.05,.015], [.98,.23,.09,.02]])
    c = np.array([[.2,0,0,0,0], [0,0,.03,0,.02], [0,0,0,0,0]])
    rng = np.random.default_rng(SEED)
    rates = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        d, s = np.median(y[i], 0), np.median(c[i], 0)
        use = [j for j in range(len(x)) if d[j]>=10*s[j] and d[j]>=10*s[j+1]]
        if len(use)>=2:
            rates.append(np.polyfit(np.log(x[use]), np.log(d[use]), 1)[0])
    out = fit(x,y,c)
    assert 0 < out['insufficient'] < 1
    assert out['insufficient'] == 1-len(rates)/B
    np.testing.assert_allclose(out['ci'],np.percentile(rates,[2.5,97.5]),atol=1e-12)
    assert not fit(x,y,np.ones_like(c))['qualified'].any()
    print('Q3 bootstrap verified against independent loop, including insufficient samples')


if __name__ == '__main__':
    test()
