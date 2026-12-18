"""Fail-closed archive and numerical checks, adapted from conv-complexity/accept.py."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.optimize import curve_fit

CHECK = Path('checks')
NS = '/cluster/tufts/paralab/tawal01/vlasov4d'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def verify(a):
    d = Path('runs') / a
    out = d / 'output'
    r = json.loads((out/'result.json').read_text())
    job, name, state, elapsed, exitcode, cwd = (d/'accounting.txt').read_text().strip().split('|')
    assert (job, name, state, exitcode, cwd) == (r['job_id'], 'v4_'+a, 'COMPLETED', '0:0', NS+'/'+a)
    assert r['complete'] and r['attempt'] == a and r['precision'] == 'highest'
    assert r['jax_backend'] == 'gpu' and r['dtype'] == 'float64'
    assert r['commit'] == (d/'COMMIT.txt').read_text().strip()
    assert f'driver.py {a} '+r['panel']+'\n' in (d/'run.sbatch').read_text()
    for file in list(d.glob('*.py'))+[d/'DESIGN.md']:
        assert file.read_bytes() == subprocess.check_output(
            ['git', 'show', r['commit']+':experiments/vlasov4d/'+file.name])
    for manifest in ('MANIFEST', 'OUTPUTS', 'LOGS'):
        subprocess.run(['sha256sum', '--quiet', '-c', manifest+'.sha256'], cwd=d, check=True)
    assert sorted(line.split()[1] for line in (d/'OUTPUTS.sha256').read_text().splitlines()) == sorted(
        'output/'+p.name for p in out.iterdir())
    assert (out/'COMPLETE').exists()
    log = (d/'logs'/f'{job}.out').read_text()
    assert all(s in log.splitlines() for s in ['jax_backend=gpu', 'x64=True precision=highest', 'ALL-DONE'])
    assert 'source_commit='+r['commit']+' job='+job in log
    assert not re.search(r'out of memory|captured.*constant|no space left|Traceback|\bOOM\b',
                         log+(d/'logs'/f'{job}.err').read_text(), re.I)
    return out, r, dict(attempt=a, job=job, seconds=int(elapsed), panel=r['panel'], gpu=r['gpu'],
                        commit=r['commit'], result_sha256=sha(out/'result.json'),
                        files={f.name: sha(f) for f in d.glob('*.sha256')})


def init(a, nx=8, nv=16):
    z = np.arange(nx)*2*np.pi/nx
    v = np.linspace(-6, 6, nv, endpoint=False)
    return ((1+a*np.add.outer(np.cos(z), np.cos(z)))[:, :, None, None]
            * np.exp(-.5*np.add.outer(v*v, v*v))/(2*np.pi))


def distances(x, y, norm):
    z = np.asarray(x)-np.asarray(y)
    return np.sqrt(np.sum(z.reshape(len(z), -1)**2, axis=1))/norm


class Gate:
    def __init__(self):
        self.values = []
        self.controls = {}

    def compare(self, actual, expected, label=None):
        x, y = np.asarray(actual), np.asarray(expected)
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        diff = abs(x-y).ravel()
        if label is None:
            assert diff.max() <= 1e-10, diff.max()
            self.values.extend(diff.tolist())
        else:
            self.controls.setdefault(label, []).extend(diff.tolist())

    def result(self):
        assert self.controls and self.values
        controls = {}
        for label, diff in self.controls.items():
            failures = int(np.count_nonzero(np.array(diff)>1e-10))
            assert failures, label
            controls[label] = dict(failures=failures, total=len(diff), worst=max(diff))
        return dict(compared=len(self.values), worst=max(self.values), controls=controls)


def validate(out, r, gate):
    assert r['a'] == 1e-4 and r['k'] == .5
    for n in (16, 32, 48, 64):
        g = r['grids'][str(n)]
        assert (g['steps'], g['dt']) == ((640, .025) if n == 48 else (32, .1))
        z = np.load(out/f'history{n}.npz')
        # Parseval field energy from the charge coefficients, independently of JAX.
        h = np.fft.fftfreq(n)*n
        lap = np.add.outer(h*h, h*h)
        lap[0, 0] = 1
        h[n//2] = 0
        v = np.linspace(-6, 6, n, endpoint=False)
        spec = np.fft.fft2(z['rho'], norm='forward')
        field = .5*np.sum(abs(spec)**2*np.add.outer(h*h, h*h)/(.5*lap)**2, axis=(1, 2))
        kinetic = 72*np.mean(z['vel']*np.add.outer(v*v, v*v), axis=(1, 2))
        stats = np.stack([2*spec[:, 1, 0].real, 144*z['vel'].mean((1, 2)), kinetic+field,
                          12*np.sqrt(z['sq'].mean((1, 2)))], axis=1)
        gate.compare(stats, g['stats'])
        gate.compare(abs(stats[:, 1:]/stats[0, 1:]-1).max(0), g['drift'])
        assert g['drift'][0] < 1e-11
        if n == 48:
            gate.compare(np.roll(stats[:, 0], 1), np.asarray(g['stats'])[:, 0], 'shift')
            t = np.arange(len(stats))*g['dt']
            keep = t >= 4
            wave = lambda t, a, b, c, d: c*np.exp(a*t)*np.cos(b*t+d)
            fit = curve_fit(wave, t[keep], stats[keep, 0]/stats[0, 0], p0=(-.2, 1.4, 1., 0.))[0]
            assert np.max(abs(fit[:2]-g['fit'][:2])) < 1e-7
            assert np.max(abs(fit[:2]/np.array(r['target'])-1)) < .01
    u = np.load(out/'halving.npz')
    for s in [16, 32, 64]:
        gate.compare(distances(u[str(s)], u[str(2*s)], np.linalg.norm(init(r['a']))), r['halving'][str(s)])
    orders = -np.diff(np.log2([max(r['halving'][str(s)]) for s in (16, 32, 64)]))
    assert np.max(abs(orders-2)) < .2
    return dict(orders=orders.tolist())


def main(a):
    CHECK.mkdir(exist_ok=True)
    p = CHECK/f'accept-{a}.json'
    p.unlink(missing_ok=True)
    out, r, record = verify(a)
    gate = Gate()
    if r['panel'] == 'validate':
        details = validate(out, r, gate)
    else:
        from score import check
        details = check(out, r, gate)
    record.update(gate.result(), details=details)
    p.write_text(json.dumps(record, indent=1, allow_nan=False)+'\n')
    print('ACCEPTED', a, record['compared'], record['worst'], record['controls'])


if __name__ == '__main__':
    main(sys.argv[1])
