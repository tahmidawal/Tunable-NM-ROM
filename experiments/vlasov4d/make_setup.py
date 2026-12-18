"""Regenerate Hari's note and SVG from registered inputs and validation JSON."""
import json
import math
from pathlib import Path
import sys
from accept import verify


def figure(g):
    gamma, omega, A, B = g['fit']
    points = [(i*g['dt'], s[0]/g['stats'][0][0]) for i, s in enumerate(g['stats'])]
    X = lambda t: 66+744*t/points[-1][0]
    Y = lambda y: 160-112*y
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="340" viewBox="0 0 840 340">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#163048">',
             '<text x="66" y="25" font-weight="bold">First density mode / initial amplitude</text>',
             '<text x="480" y="25" fill="#126b82">━━ simulation</text>',
             '<text x="630" y="25" fill="#bf4616">┄┄ damped fit</text>']
    for y in [-1, -.5, 0, .5, 1]:
        lines += [f'<path d="M66 {Y(y)}H810" stroke="#c9d2da"/>',
                  f'<text x="53" y="{Y(y)+5}" text-anchor="end">{y}</text>']
    for x in range(0, int(points[-1][0])+1, 2):
        lines.append(f'<text x="{X(x)}" y="297" text-anchor="middle">{x}</text>')
    for series, color, dash in [(points, '#126b82', 'none'),
            ([(t, math.exp(gamma*t)*(A*math.cos(omega*t)+B*math.sin(omega*t)))
              for t, _ in points if t >= g['fit_start']], '#bf4616', '6 5')]:
        pts = ' '.join(f'{X(t):.2f},{Y(v):.3f}' for t, v in series)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
    lines.append('<text x="430" y="326" text-anchor="middle">Time</text></g></svg>')
    return '\n'.join(lines)+'\n'


def build():
    c = json.loads(Path('setup.json').read_text())
    a = c['validation']
    _, r, rec = verify(a)
    gate = json.loads(Path(f'checks/accept-{a}.json').read_text())
    assert all(gate[k] == v for k, v in rec.items())
    g = next(g for g in r['grids'].values() if 'fit' in g)
    rows = '\n'.join(f"| {key} | {v['steps']} | {v['dt']} | "+' | '.join(
        f'{x:.3e}' for x in v['drift'])+' |' for key, v in sorted(r['grids'].items()))
    fit = '\n'.join(f'| {label} | {value:.7f} | {target} | {abs(value/target-1):.4%} |'
                    for label, value, target in zip(['Damping rate', 'Angular frequency'], g['fit'], r['target']))
    av, kv = c['a'], c['k']
    orders = ', '.join(f'{q:.4f}' for q in gate['details']['orders'])
    steps = list(map(int,r['halving']))
    return fr"""# Weak Landau damping in {c['dimensions']}D phase space

Hari, this example tests whether the cost of advancing a reduced state stays flat as the requested grid grows. The full solver validation below is final for this setup. The reduced study is separate.

## Physical setup

Electrons move against a uniform fixed ion background. In dimensionless variables,

$$
\partial_t f+v\cdot\nabla_x f-E\cdot\nabla_v f=0,\qquad
E=-\nabla_x\phi,\qquad -\Delta_x\phi=1-\int f\,dv .
$$

Both spatial directions are periodic with period $2\pi/k$. Velocity is truncated to $[-{c['vmax']},{c['vmax']})^2$. The initial distribution is

$$
f_0(x,v)=(1+a\cos(k x_1)+a\cos(k x_2))\frac{{e^{{-|v|^2/2}}}}{{2\pi}} .
$$

Draw $a$ uniformly on $[{av[0]},{av[1]})$ and $k$ independently on $[{kv[0]},{kv[1]})$. Training and held-out groups each contain {c['cohort_size']} cases with PCG64 seeds {r['seeds']['train']} and {r['seeds']['test']} respectively. Varying the period keeps each wave periodic. At $T={r['T']}$, even the highest primary wave satisfies $k T\Delta v\le {kv[1]*r['T']*12/min(map(int,r['grids'])):.2f}<\pi/2$ on the coarsest grid. This argument concerns the primary wave only.

## Discretisation and checks

Use uniform left endpoints and Strang splitting. Drift in space for half a step, solve Poisson using the drifted density, translate in velocity by the electron acceleration for one step, then drift again for half a step. Translations use Fourier phases with periodic velocity extension and zero derivative at the unpaired Nyquist frequency. The potential has zero mean. Removing mean charge absorbs the small Maxwellian truncation mismatch.

For the separate linear check, $a={r['a']}$ and $k={r['k']}$. Fit the signed cosine density amplitude divided by its initial value to $e^{{\gamma t}}(A\cos\omega t+B\sin\omega t)$ over $[{g['fit_start']},{g['steps']*g['dt']:g}]$ on ${g['N']}^{c['dimensions']}$. Both relative differences meet the {c['tolerance']:.0%} requirement.

| Quantity | Fit | Target from brief | Relative difference |
|---|---|---|---|
{fit}

![Signed density wave and fitted oscillation](landau.svg)

Peak absolute relative drifts across all steps follow. Total energy includes kinetic and electric field energy.

| $N$ | Steps | $\Delta t$ | Mass | Energy | $L^2$ norm |
|---|---|---|---|---|---|
{rows}

At $N={c['test_grid']}$, the successive halving orders were {orders} over {', '.join(map(str,steps+[2*max(steps)]))} steps. Each distance takes the maximum over {c['frames']} output times. Job {r['job_id']} ran on {r['gpu']} in double precision. Independent checks reproduced {gate['compared']} quantities with worst absolute difference {gate['worst']:.3e}.

## Glossary

- $N$ counts nodes along each spatial and velocity direction. $\Delta t$ is the time step and $\Delta v$ the velocity spacing.
- $a$ sets the perturbation strength, $k$ its wave number and $T$ the study end time.
- $\gamma$ measures exponential decay and $\omega$ the oscillation speed in radians per unit time.
- $L^2$ measures the square root of integrated squared density in phase space. Drift measures change from the initial value.
- A halving order is the base-two logarithm of the ratio of successive solution differences. PCG64 is the generator used to reproduce the parameter draws.
""", figure(g)


if __name__ == '__main__':
    assembled=build()
    if '--check' in sys.argv:
        assert Path('landau.svg').read_bytes()==assembled[1].encode()
    else:
        Path('landau.svg').write_text(assembled[1])
    for name, text in zip(['SETUP-FOR-HARI.md', 'landau.svg'], assembled):
        name = 'pilot/'+name
        if '--check' in sys.argv:
            assert Path(name).read_bytes() == text.encode()
        else:
            Path(name).write_text(text)
