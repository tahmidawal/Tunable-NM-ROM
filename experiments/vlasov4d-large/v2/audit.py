"""Fail-closed archive and numerical checks, adapted from conv-complexity/accept.py."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

CHECK = Path('checks')
NS = '/cluster/tufts/paralab/tawal01/vlasov4d-large'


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
    assert (job, name, state, exitcode, cwd) == (r['job_id'], 'vl_'+a, 'COMPLETED', '0:0', NS+'/'+a)
    assert r['complete'] and r['attempt'] == a and r['precision'] == 'highest'
    assert r['jax_backend'] == 'gpu' and r['dtype'] == 'float64'
    assert r['commit'] == (d/'COMMIT.txt').read_text().strip()
    assert f'driver.py {a} '+r['panel']+'\n' in (d/'run.sbatch').read_text()
    for file in list(d.glob('*.py'))+[d/'DESIGN-v2.md']:
        assert file.read_bytes() == subprocess.check_output(
            ['git', 'show', r['commit']+':experiments/vlasov4d-large/'+('v2/' if file.suffix=='.py' else '')+file.name])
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


class Gate:
    """Count corrupted trajectories rather than counting individual bad frames."""
    def __init__(self):
        self.rows = {}

    def compare(self, actual, expected, kind='real'):
        x, y = map(np.asarray, (actual, expected))
        assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        gap = float(np.max(np.abs(x-y)/np.maximum(1, abs(y))))
        s = self.rows.setdefault(kind, dict(count=0, failed=0, max_gap=0., min_gap=1e300))
        s['count'] += 1
        s['failed'] += int(gap > 1e-8)
        s['max_gap'] = max(gap, s['max_gap'])
        s['min_gap'] = min(gap, s['min_gap'])
        assert (kind == 'real') == (gap <= 1e-8), (kind, gap)

    def finish(self):
        assert set(self.rows) == {'real', 'swap', 'shift'}
        return self.rows


def diagnostics(rho, mean, sq, k):
    n, m = rho.shape[1], mean.shape[1]
    h = np.fft.fftfreq(n)*n
    lap = np.add.outer(h*h, h*h)
    lap[0, 0] = 1
    h[n//2] = 0
    v = np.linspace(-6, 6, m, endpoint=False)
    spec = np.fft.fft2(rho, norm='forward')
    electric = .5*np.sum(abs(spec)**2*np.add.outer(h*h, h*h)
                         /((k/13)*lap)**2, axis=(1, 2))
    kinetic = 72*np.mean(mean*np.add.outer(v*v, v*v), axis=(1, 2))
    return np.stack([2*spec[:, 12, 1].real, 144*mean.mean((1, 2)), kinetic+electric,
                     12*np.sqrt(sq.mean((1, 2))), electric], axis=1)


def rescore(block):
    assert block.ndim == 3 and block.shape[1] == 2
    num, den = block.sum(axis=-1).T
    assert (num >= 0).all() and (den > 0).all()
    return np.sqrt(num/den)


def qualification(names, pilot):
    gate = Gate()
    jobs, cases = [], []
    count, seed = (2, 2026121850) if pilot else (6, 2026121852)
    design = np.random.default_rng(seed).uniform([.030, .49], [.034, .51], (count, 2))
    menu = ['fine', 'half']
    grids = [(40,96), (48,80), (48,96), (64,64), (64,96), (80,112), (96,120), (112,120)]
    linear = [a+str(s) for a in ['linear','fourth'] for s in [8,16,32,48]]
    if pilot:
        menu += [f'g{x}v{m}' for x,m in grids]+linear
    for name in names:
        out, r, job = verify(name)
        assert r['reference'] == [112, 128] and r['fine'] == [128, 144]
        assert r['frames'] == 8 and r['steps'] == 48 and r['T'] == .3 and r['sigma'] == .128
        jobs.append(job)
        for row in r['rows']:
            i = row['case']
            assert r['panel'] == ('pilot' if pilot else f'ref{i}')
            assert i == len(cases) and row['params'] == design[i].tolist()
            assert list(row['scores']) == menu
            cases.append((row, dict(np.load(out/f'case{i}.npz'))))
    assert len(cases) == count
    results = []
    for i, (row, d) in enumerate(cases):
        after = cases[(i+1) % count][1]
        assert np.array_equal(design[i], d['params'])
        a, k = design[i]
        stats = diagnostics(d['rho'], d['mean'], d['sq'], k)
        gate.compare(stats, row['stats'])
        gate.compare(stats[0, 0], a)
        bands = []
        for spec, start in [(d['sx'], 24), (d['sv'], 43)]:
            bands.append(np.sqrt(spec[start:len(spec)-start+1].sum()/spec.sum()))
        gate.compare(bands, row['bands'])
        peaks, outputs = {}, {}
        for label in menu:
            expected = row['scores'][label]
            assert len(expected) == 8
            recovered = rescore(d[label])
            gate.compare(recovered, expected)
            gate.compare(rescore(after[label]), expected, 'swap')
            gate.compare(np.roll(recovered, 1), expected, 'shift')
            peaks[label] = float(max(recovered))
            if label in linear:
                outputs[label] = max(recovered[3::4])
                def decode(c):
                    h, b = c.transpose(1,0,2,3)
                    coeff = np.stack([h,h.transpose(0,2,1),b,b.transpose(0,2,1)],1).reshape(8,4,-1)
                    v = np.concatenate([coeff.real,-coeff.imag],axis=1)/np.sqrt(2)
                    return np.hypot(d['orth'],112*np.linalg.norm(v-d['proj'],axis=(1,2)))/d['amp']
                c = d[label+'_C']
                gate.compare(decode(c), expected)
                gate.compare(decode(after[label+'_C']), expected, 'swap')
                gate.compare(decode(np.roll(c,1,0)), expected, 'shift')
        results.append(dict(params=[a, k], bands=bands, peaks=peaks, output_linear=outputs, time=peaks['half']/3,
                            drift=abs(stats[:, 1:4]/stats[0, 1:4]-1).max(0).tolist()))
    passed = all(z['peaks']['fine'] < .0025 and z['time'] < .001 and
                 min(z['bands']) > .01+z['peaks']['fine']+z['time'] for z in results)
    passing = [g for g in menu[2:10] if all(z['peaks'][g] <= .01 for z in results)]
    if pilot:
        passed &= all(min(z['output_linear'].values()) >= .10 for z in results)
        passed &= all(f'g{x}v{v}' not in passing for x,v in grids if x*v < 64**2)
    return dict(jobs=jobs, checks=gate.finish(), cases=results, passing=passing,
                band_start=[24,43], required_side=64, required_linear_factor=10,
                qualified=bool(passed and (passing or not pilot)))


def evidence(data):
    job = data['jobs'][0]
    rows = data['cases']
    lines = ['## Classical pilot evidence', '',
             f"Job {job['job']} at `{job['commit']}` on {job['gpu']}. "
             f"Qualification **{'passed' if data['qualified'] else 'failed'}**. "
             "Values below are percentages of the perturbation norm.", '',
             '| Diagnostic | Pilot A | Pilot B |', '|---|---:|---:|']
    for name in ['spatial band', 'velocity band', 'time estimate', *rows[0]['peaks'], 'best output linear']:
        def item(z):
            if name == 'best output linear':
                return min(z['output_linear'].values())
            if name == 'time estimate':
                return z['time']
            if name.endswith('band'):
                return z['bands'][int(name == 'velocity band')]
            return z['peaks'][name]
        lines.append('| '+name+' | '+' | '.join(f'{100*item(z):.7g}%' for z in rows)+' |')
    lines += ['', 'Grids passing on both cases include '+', '.join(data['passing'])+'.'
              if data['passing'] else 'No sampled grid passed on both cases.',
              'Grid labels give spatial side after g and velocity side after v. '
              'Fine and half are the full spatial and time refinement gaps. '
              'See [the independent checks](v2/checks/pilot.json).', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    CHECK.mkdir(exist_ok=True)
    panel = sys.argv[1]
    assert panel in ('pilot', 'ref')
    result = qualification(sys.argv[2:], panel == 'pilot')
    (CHECK/f'{panel}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if panel == 'pilot':
        (CHECK/'pilot.md').write_text(evidence(result))
    print(result['checks'], result['passing'], result['qualified'])
    assert result['qualified']
