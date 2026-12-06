"""Paths and numerics owned by nsdec2; imports of prior work are read-only."""
import os
import sys
from pathlib import Path
import json
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
LANE = HERE.parents[1]
for path in (LANE / 'release/adaptive-patch-tree', HERE.parent / 'nsdec'):
    sys.path.insert(0, str(path))
# Own modules must win over read-only legacy helpers with generic names.
sys.path.insert(0,str(HERE))
SHARED = Path(os.environ.get('NS2_SHARED', '/cluster/tufts/paralab/tawal01/ptb-shared/ns2'))
LEVELS = (2, 3, 4, 5)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def phi(x, q):
    return np.polynomial.legendre.legvander(2 * np.asarray(x) - 1, q - 1) * np.sqrt(2 * np.arange(q) + 1)


def quadrature(q, nq=None):
    x, w = np.polynomial.legendre.leggauss(nq or q)
    x, w = (x + 1) / 2, w / 2
    return x, w, phi(x, q)


def condition(level, nu):
    return (0.5 * np.log2(nu) + np.asarray(level) + 2.56) / 1.75


def metadata():
    import jax
    import subprocess
    assert jax.config.x64_enabled
    assert os.environ.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest'
    assert jax.default_backend() == 'gpu'
    return dict(job=os.environ.get('SLURM_JOB_ID'), commit=os.environ.get('SOURCE_COMMIT'),
                device=str(jax.devices()[0]), jax=jax.__version__, f64=True,
                matmul_precision=os.environ['JAX_DEFAULT_MATMUL_PRECISION'],
                gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip())
