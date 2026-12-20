"""Tiny timing path with open inputs. No test draws or production output."""
import tempfile
from pathlib import Path
import broad_times as w
import numpy as np
import jax
import json
import os

assert w.size(('Lin',0,32,64),3,'dense')==2
assert w.size(('Quadratic',12,24,64),3,'dense')==4
assert w.size(('Tensor',10,12,64),3,'state')==64
assert w.size(('Real',16,32,64),3,'state')==2
with tempfile.TemporaryDirectory(dir='.cache') as scratch:
    path=Path(scratch).resolve()
    src=Path('runs/wMore1/output').resolve()
    (path/'pod1.npz').symlink_to(src/'bank.npz')
    (path/'fit1.json').symlink_to(src/'result.json')
    old=Path.cwd()
    os.chdir(path)
    w.OUT=path
    try:
        zs=w.w.cases(1,1)[:4]
        r={'params':zs,'times':{},'cpu':{}}
        print(np.median(w.launch(jax.device_put(zs[:1]))))
        refs=[w.t.reference(1,z,{})[:2] for z in zs]
        w.prepare_bank(r,1,refs)
        assert len(r['times'])==12
        for method in r['cpu']:
            y=dict(np.load(f'd1{method}raw0.npz'))
            np.testing.assert_allclose(y['cpu'],y['gpu'],atol=1.e-9)
    finally:
        os.chdir(old)
