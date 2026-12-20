import numpy as np
import jax
from burgers import cube
from measure import PLAN,Study,clock
from a2 import config
assert jax.default_backend()=='gpu' and jax.config.x64_enabled
assert jax.config.jax_default_matmul_precision=='highest'
print(jax.devices(),'x64=True precision=highest')
cfg=config('b3x',PLAN)
study=Study('b3',cfg,{},clock()+120)
assert study.dev==list(range(5)) and study.test==[5,6,7]
draw=cube.C.b3.draw_param_table
# Unrelated synthetic seed. The new production cases remain unopened.
a,b=draw(1234,5),draw(1234,8)
for key in ['B','c','w','rho','A','nu']:
    np.testing.assert_array_equal(a[key],b[key][:5])
print('SMOKE PASSED')
