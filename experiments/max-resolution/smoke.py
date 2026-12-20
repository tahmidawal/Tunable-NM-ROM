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
print('SMOKE PASSED',flush=True)
