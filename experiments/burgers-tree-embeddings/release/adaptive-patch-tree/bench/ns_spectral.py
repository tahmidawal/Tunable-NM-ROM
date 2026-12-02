"""Reference for the Navier-Stokes benchmark: incompressible pseudo-spectral solver (vorticity form).

omega_t + u . grad(omega) = nu Lap(omega), u = (psi_y, -psi_x), -Lap(psi) = omega, periodic unit square.
Fourier collocation with 2/3 dealiasing, exact viscous integrating factor, RK4. Each case is solved
at N and N/2; their largest difference at the output times is the reference's allowance. The same
runs give the uniform-grid work-precision points (error and warm seconds at each N).
  python scripts/make_ns_reference.py --out refs/ns

Stored: vorticity Fourier coefficients truncated to `--store` modes per axis, and the initial pressure.
"""
import sys, argparse, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.util import *
from bench import ns_cases as NS


def wavenumbers(N):
    k = 2*np.pi*np.fft.fftfreq(N, 1./N); return k[:, None], 2*np.pi*np.fft.rfftfreq(N, 1./N)[None, :]


def make(N, nu, dt):
    kx, ky = map(jnp.asarray, wavenumbers(N)); k2 = kx**2+ky**2; ik2 = jnp.where(k2 > 0, 1./jnp.where(k2 > 0, k2, 1.), 0.)
    cut = (jnp.abs(kx) <= 2*np.pi*(N//3)) & (jnp.abs(ky) <= 2*np.pi*(N//3)); E = jnp.exp(-nu*k2*dt/2); E2 = E*E
    def nl(w):
        psi = w*ik2; u = jnp.fft.irfft2(1j*ky*psi, (N, N)); v = jnp.fft.irfft2(-1j*kx*psi, (N, N))
        wx = jnp.fft.irfft2(1j*kx*w, (N, N)); wy = jnp.fft.irfft2(1j*ky*w, (N, N))
        return -(cut*jnp.fft.rfft2(u*wx+v*wy))
    def step(w):
        k1 = nl(w); k2_ = nl(E*(w+.5*dt*k1)); k3 = nl(E*w+.5*dt*k2_); k4 = nl(E2*w+dt*E*k3)
        return E2*w+dt/6*(E2*k1+2*E*(k2_+k3)+k4)
    @jax.jit
    def run(w, n):
        return jax.lax.fori_loop(0, n, lambda i, x: step(x), w)
    return run


def solve(case, N, cfl=.5):
    x = np.arange(N)/N; X, Y = np.meshgrid(x, x, indexing='ij'); w = jnp.fft.rfft2(jnp.asarray(NS.vorticity(X, Y, case)))
    n = int(np.ceil(.3/(cfl/(N*1.2)))); dt = .3/n; run = make(N, case['nu'], dt); out = [np.asarray(w)]
    for _ in NS.OUTPUTS:
        w = run(w, n); out.append(np.asarray(w))
    return np.stack(out), dt


def truncate(w, N, K):
    """rfft2 coefficients of an N grid -> those of a K grid (K <= N), same normalization per grid point."""
    h = K//2; return np.concatenate([w[..., :h, :h+1], w[..., N-h:, :h+1]], -2)*(K/N)**2


def velocity_grid(w, K, n, shift=.5):
    """(u, v) on the n^2 cell-centre grid from rfft2 vorticity coefficients of a K grid."""
    kx, ky = wavenumbers(K); k2 = kx**2+ky**2; ik2 = np.where(k2 > 0, 1./np.where(k2 > 0, k2, 1.), 0.); psi = w*ik2
    def up(f):
        f = f*np.exp(1j*(kx+ky)*shift/n); f = f.copy(); f[K//2] = 0.; f[:, K//2] = 0.
        g = np.zeros((n, n//2+1), dtype=complex); h = K//2; g[:h, :h+1] = f[:h]; g[n-h:, :h+1] = f[K-h:]
        return np.fft.irfft2(g, (n, n))*(n/K)**2
    return up(1j*ky*psi), up(-1j*kx*psi), up(w)


def pressure_grid(case, M=2048):
    """Initial incompressible pressure on the M^2 node grid: Lap p = -(u_x^2 + 2 u_y v_x + v_y^2)."""
    x = np.arange(M)/M; X, Y = np.meshgrid(x, x, indexing='ij'); u, v = NS.velocity(X, Y, case); kx, ky = wavenumbers(M); k2 = kx**2+ky**2
    d = lambda f, k: np.fft.irfft2(1j*k*np.fft.rfft2(f), (M, M))
    rhs = -(d(u, kx)**2+2*d(u, ky)*d(v, kx)+d(v, ky)**2); ph = -np.fft.rfft2(rhs)*np.where(k2 > 0, 1./np.where(k2 > 0, k2, 1.), 0.)
    return np.fft.irfft2(ph, (M, M))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--levels', default='128,256,512,1024,2048')
    ap.add_argument('--store', type=int, default=1024); ap.add_argument('--cases', default='0,1'); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); levels = [int(v) for v in a.levels.split(',')]; top = levels[-1]; K = min(a.store, top)
    result = dict(meta=meta(), status='running', version=NS.VERSION, levels=levels, rows=[]); save(out/'result.json', result)
    for ci in [int(v) for v in a.cases.split(',')]:
        case = NS.CASES[ci]; sol = {}; rec = []
        for N in levels:
            (w, dt), first = timer(lambda: solve(case, N)); (_, _), warm = timer(lambda: solve(case, N)); sol[N] = truncate(w, N, min(N, K)); rec.append(dict(N=N, dt=dt, seconds_first=first, seconds_warm=warm))
            print('ns ref', case['case'], N, round(first, 2), round(warm, 2), flush=True)
        ref = sol[top]; n = max(K, 1024)
        fields = [velocity_grid(ref[t], K, n) for t in range(len(ref))]; norm = [float(np.sqrt((f[0]**2+f[1]**2).mean())) for f in fields]
        for r in rec:
            N = r['N']
            if N == top: continue
            e = []
            for t in range(len(ref)):
                u, v, _ = velocity_grid(sol[N][t], min(N, K), n); e.append(float(np.sqrt(((u-fields[t][0])**2+(v-fields[t][1])**2).mean())/norm[t]))
            r.update(velocity_error_by_time=e, worst_evolved=max(e[1:]))
        allowance = rec[-2]['worst_evolved']; path = out/f"{case['case']}.npz"
        np.savez_compressed(path, vorticity_hat=ref, times=np.asarray([0.]+NS.OUTPUTS), store=K, pressure0=pressure_grid(case).astype(np.float64), definition_json=json.dumps(case, sort_keys=True))
        result['rows'].append(dict(case=case['case'], definition=case, spectral=rec, reference_N=top, stored=K, allowance=allowance, velocity_norm=norm, file=path.name, sha256=digest(path), bytes=path.stat().st_size))
        save(out/'result.json', result); print('ns ref row', case['case'], 'allowance', allowance, flush=True)
    result.update(status='complete'); save(out/'result.json', result)


if __name__ == '__main__':
    main()
