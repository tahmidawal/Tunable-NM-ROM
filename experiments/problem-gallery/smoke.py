"""Only tiny local checks. All production data are generated on Tufts."""
import sys
from pathlib import Path

import jax
import periodic

assert jax.default_backend() == 'gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision == 'highest'
print(jax.devices(), 'x64=True precision=highest', flush=True)
for d in (2, 3):
    sys.path.insert(0, str(next(Path('../unified-head-span/hard').rglob('fd_fom.py')).parent.resolve()))
    import fd_fom
    print(d, periodic.validate(d, fd_fom if d == 3 else None, small=True), flush=True)
import burgers
for d in (2,3):
    print('Burgers',d,burgers.dirichlet.validate(d),flush=True)
import plasma
import numpy as np
for kind in ('L','T'):
    a,k=plasma.p.cases(kind,True)[0]
    f=plasma.p.solve(kind,8,16,a,k,16)
    assert np.isfinite(f).all()
    assert np.ptp(np.asarray(f).mean((1,2,3,4))) < 1e-12
from beam import physics as cold
a,k=cold.cases('test')[0]
g=list(cold.stream((16,16),a,k,8))
assert np.isfinite(g).all()
print('VP, both schedules: finite')
print('SMOKE PASSED',flush=True)
