"""Independent numpy re-score of held-out floor rows via Parseval (no lane code imported)."""
import json, sys
import numpy as np

lane = sys.argv[1]
run = sys.argv[2]
bankfile = sys.argv[3]
tau = 2*np.pi
N = 1024
out = f'{lane}/runs/{run}/archive/output'
res = json.load(open(f'{out}/result.json'))
W = np.load(f'{out}/W.npz')
z = np.load(f'{out}/fields.npz')
net = np.load(bankfile)
k = net['k']; Gfull = net['G']
nx, ny = N//8, N


def ref_spectrum(packed):
    # packed: (F, 2dx+1, dy+1) vorticity coefficients of the 2048 strip; idx -dx..dx, ky 0..dy
    F, nxp, nyp = packed.shape
    dx = (nxp-1)//2
    full = np.zeros((F, nx, ny), complex)
    for ii in range(-dx, dx+1):
        if abs(ii) >= nx//2:  # open Nyquist box on output strip
            continue
        row = packed[:, ii+dx, :]
        for_ky = np.arange(nyp)
        keep = for_ky < ny//2
        kys = for_ky[keep]
        full[:, ii % nx, kys] = row[:, keep]
        pos = kys > 0
        full[:, (-ii) % nx, (-kys[pos]) % ny] = np.conj(row[:, keep][:, pos])
    xi = np.rint(np.fft.fftfreq(nx)*nx)[:, None]*8
    yi = np.rint(np.fft.fftfreq(ny)*ny)[None, :]
    psi = full/(tau*np.maximum(xi*xi+yi*yi, 1))
    return 1j*np.stack([psi*yi, -psi*xi], axis=1)  # (F,2,nx,ny)


def model_spectrum(a, c, r):
    G = Gfull[:, :r]
    kk = k.astype(float)
    geom = kk[:, ::-1]*np.array([1., -1.])/np.linalg.norm(kk, axis=1)[:, None]
    zz = (-1j/np.sqrt(2))*np.exp(-1j*tau*(kk@c))
    v = (a@G.T*zz)[:, None, :]*geom.T  # (F,2,M)
    f = np.zeros((len(a), 2, nx, ny), complex)
    np.add.at(f, (slice(None), slice(None), (k[:, 0]//8) % nx, k[:, 1] % ny), v)
    np.add.at(f, (slice(None), slice(None), (-k[:, 0]//8) % nx, (-k[:, 1]) % ny), np.conj(v))
    return f


cases = range(int(sys.argv[4])) if len(sys.argv) > 4 else range(12)
keys = sys.argv[5].split(',') if len(sys.argv) > 5 else ['best/{r}', 'fixed/{r}/GAL/640/tight', 'fixed/{r}/LSPG/2560/tight']
summary = {}
worst = 0.
for i in cases:
    b = ref_spectrum(z[f'ref/{i}'])
    n0 = np.sum(abs(b[0])**2)
    for r in (32, 64, 96, 128):
        for tmpl in keys:
            key = tmpl.format(r=r)+f'/{i}'
            x = W[key]
            a, c = x[:, :r], x[0, r:]
            f = model_spectrum(a, c, r)
            s = np.sqrt(np.sum(abs(f-b)**2, axis=(1, 2, 3))/n0)
            saved = np.array(res['rows'][key]['scores'])
            rel = np.max(abs(s-saved)/np.maximum(abs(saved), 1e-300))
            worst = max(worst, rel)
            summary.setdefault(tmpl.format(r=r), []).append(float(s[1:].max()))
    print('case', i, 'worst rel gap so far', worst, flush=True)
for key, v in summary.items():
    print(key, 'median peak (%)', 100*np.median(v), 'n', len(v))
