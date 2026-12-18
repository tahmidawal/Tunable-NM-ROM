"""A1. Post-data, untimed velocity interpolation only. No new dynamics or timing."""
import numpy as np
from audit import Gate, verify
from fits import load
from verify_panels import WEIGHTS, decoder, expansion, norm, write


def series(n):
    # Real Fourier cardinal matrix for an even input with split Nyquist.
    delta = 2*np.pi*(np.arange(n)[:, None]/n - np.arange(96)/96)
    h = np.arange(1, 48)
    return (1+2*np.cos(delta[:, :, None]*h).sum(2)+np.cos(48*delta))/96


def spectral(x, n):
    # Transform one axis at a time, evaluate every retained complex mode.
    # Real projection splits the self-conjugate terminal frequency equally.
    E = np.exp(2j*np.pi*np.outer(np.arange(n)/n, np.fft.fftfreq(96)*96))
    for _ in range(2):
        x = (np.fft.fft(x, axis=-1, norm='forward')@E.T).real.swapaxes(-1, -2)
    return x


def equilibrium(m):
    v = np.linspace(-6, 6, m, endpoint=False)
    return np.exp(-.5*np.add.outer(v*v, v*v))/(2*np.pi)


def main():
    folder, r, job = verify(load('scale')['job']['attempt'])
    gate = Gate()
    weights = dict(np.load(WEIGHTS))
    native = decoder(weights, 96)
    inputs = []
    for i in range(3):
        key = 'w64_96_96_1152'
        C = np.load(folder/f'c{i}_{key}.npz')[key+'_C']
        h = expansion(C[3::4], native, 64).reshape(-1, 13, 96, 96)
        h[:, 0] += equilibrium(96)
        inputs.append((C, h))
    result = []
    for n in (64, 72, 80, 96, 112):
        basis = decoder(weights, n)
        key = f'w64_{n}_{n}_1152'
        A = series(n)
        values = []

        def interpolated(x):
            H = A@x@A.T
            H[:, 0] -= equilibrium(n)
            return H.reshape(6, 13, -1)

        for i, (C, h) in enumerate(inputs):
            truth = dict(np.load(folder/f'c{i}x{n}.npz'))
            saved = np.load(folder/f'c{i}_{key}.npz')[key+'_C']
            assert np.array_equal(C, saved)
            direct = expansion(C[3::4], basis, 64)
            other = interpolated(h)
            audit = spectral(h, n)
            audit[:, 0] -= equilibrium(n)
            audit = audit.reshape(other.shape)

            def error(H):
                return np.hypot(n*norm(H-truth['proj']), truth['orth'])/truth['amp']

            gap = n*norm(other-direct)/truth['amp']
            gate.compare(error(direct), r['rows'][i]['results'][key]['scores'][0])
            gate.compare(error(audit), error(other))
            gate.compare(n*norm(audit-direct)/truth['amp'], gap)
            gate.compare(error(np.roll(audit, 1, axis=0)), error(other), 'shift')
            gate.compare(error(interpolated(inputs[(i+1) % 3][1])), error(other), 'swap')
            if n == 96:
                gate.compare(gap, np.zeros_like(gap))
            values.append([max(error(direct)), max(error(other)), max(gap)])
        result.append(dict(side=n, median=np.median(values, 0), worst=np.max(values, 0), cases=values))
        print(result[-1])
    write('offgrid', dict(job=job, checks=gate.finish(), results=result))


if __name__ == '__main__':
    main()
