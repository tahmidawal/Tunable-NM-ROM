"""Separate post-data V2-A3 fits. Keep the registered fit archive immutable."""
import numpy as np
from scipy.signal import resample

from audit import verify
from verify_panels import write
from fits import heldout, load, panel, B, SEED, CONFIDENCE, TARGET
import crosscheck


def background(m,dst,sigma,amps):
    """Project only the analytic background, normalized by each actual initial perturbation."""
    def marginal(n):
        v = np.linspace(-6,6,n,endpoint=False)
        return sum(np.exp(-.5*((v-c)/sigma)**2) for c in (-3,3))/(2*sigma*np.sqrt(2*np.pi))
    src = marginal(m)
    h = src if m==dst else resample(src,dst)
    ft = np.fft.rfft(src)/m
    if m<dst:
        ft[-1] *= .5
    np.testing.assert_allclose(h,np.fft.irfft(ft,n=dst)*dst,atol=1e-13)
    F = np.outer(marginal(dst),marginal(dst))
    return np.linalg.norm(np.outer(h,h)-F)/np.linalg.norm(F)/(np.sqrt(2)*amps)


def representation():
    """Exact error of best projection onto the entire learned product space before width truncation."""
    path,r,_ = verify(load('match')['job']['attempt'])
    rows = []
    for row in r['rows']:
        with np.load(path/f"c{row['case']}x{r['reference'][0]}.npz") as d:
            floor = d['orth']/d['amp']
            for key,z in row['results'].items():
                if key.startswith('w'):
                    assert np.all(floor<=np.array(z['scores'][0])+1e-12)
            rows.append(floor)
    return np.array(rows)


def main():
    r,gate = panel('a3')
    orig,_ = panel('match')
    valid,check = panel('validate')
    assert check['qualified'] and 'A100' in r['gpu']
    assert r['weight_sha']==orig['weight_sha']
    for k in ('seeds','frames','T','box','sigma','modes','steps','reference','requested',
              'width','tolerance','rule','finer','reps'):
        assert r[k]==orig[k]
    assert [s for s in r['menu'] if s[0]!='delta']==orig['menu']
    for a,b in zip(orig['rows'],r['rows'],strict=True):
        assert a['params']==b['params']
        for key,d in a['results'].items():
            np.testing.assert_allclose(b['results'][key]['scores'],d['scores'],rtol=0,atol=1e-8)
    crosscheck.replay(r,False)
    comp = heldout(r,gate,load('ref'))
    count = crosscheck.check_match([row['results'] for row in r['rows']],comp)
    amps = np.array([row['params'][0] for row in r['rows']])
    errors = {str(v):background(v,r['reference'][1],r['sigma'],amps)
              for v in sorted({s[2] for s in r['menu'] if s[0]=='delta'})}
    floors = representation()
    result = dict(match=comp,bootstrap=B,seed=SEED,confidence=CONFIDENCE,target=TARGET,
                  replay=count,background=errors,projection=floors,
                  projection_median=np.median(floors.max(1)),projection_worst=floors.max())
    write('a3fits',result)
    print('A3 joint matches',count,'selections checked')
    for window,menus in comp['match'].items():
        for menu,bank in menus.items():
            p = bank['w16_112_128_48']['joint']
            print(window,menu,p['winner'],p['ratio'],p['misses'])


if __name__=='__main__':
    main()
