"""Tree bookkeeping: after random refine/coarsen passes the leaves tile the box and every face is covered once."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from atree import tree as T


def check(d, periodic):
    lev, idx = T.uniform(2, d); rng = np.random.default_rng(0)
    for _ in range(4):
        lev, idx, kind, src = T.regrid(lev, idx, (rng.random(len(lev)) < .15) & (lev < 6), rng.random(len(lev)) < .3, periodic)
        T.check_faces(lev, idx, T.faces(lev, idx, periodic), periodic)
        assert abs((2.**(-lev*d)).sum()-1) < 1e-12
    return len(lev)


def test_tiling_and_faces():
    for d in (2, 3):
        for periodic in (False, True):
            assert check(d, periodic) > 16


if __name__ == '__main__':
    test_tiling_and_faces(); print('ok')
