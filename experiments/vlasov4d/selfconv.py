"""Case distances from independently decoded coefficients. Adapted from conv-complexity/selfconv.py."""
import numpy as np
from score import decode, expected, STEPS, WIDTHS, RULES
from accept import init, distances


def compute(out, r):
    B = np.load(out/'bank.npz')['B']
    cases = []
    for i, (a, k) in enumerate(r['test']):
        z = np.load(out/f'case{i}.npz')
        norm = np.linalg.norm(init(a))
        U = {label: decode(B, z[label]) for label in expected()}
        def compare(x, y):
            return float(max(distances(U[x], U[y], norm)))
        case = {}
        for w in WIDTHS:
            main = [f'{w}_36_{s}_0' for s in STEPS]
            tight = [f'{w}_36_{s}_1' for s in STEPS]
            case[str(w)] = dict(time=[compare(x,y) for x,y in zip(main,main[1:])],
                                contamination=[compare(x,y) for x,y in zip(main,tight)],
                                anchor=compare(*tight[-2:]))
        quad = [f'16_{b}_128_1' for b in RULES]
        case['quad'] = dict(finest=[compare(x,quad[-1]) for x in quad[:-1]],
                            adjacent=[compare(x,y) for x,y in zip(quad,quad[1:])])
        cases.append(case)
    return cases
