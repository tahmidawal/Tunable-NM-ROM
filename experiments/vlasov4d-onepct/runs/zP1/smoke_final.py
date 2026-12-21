import tempfile
import final_state as f
import numpy as np
from pathlib import Path
a=f.a
z=a.dev(1)[:2]
with tempfile.TemporaryDirectory(dir='.cache') as td:
    a.OUT=Path(td)
    ref=[f.t.reference(1,u,{})[:2] for u in z]
    X,V=a.factors(1,f.t.make_data(1,a.training(1)[:3]))
    C=f.clock.rebuild(1,8,X,V)
    args=a.truncate(a.operators(1,X,V),24,40,C)
    r={'params':z}
    a.tune(r,ref,'Global','Global',args,32,('state',))
    assert len(r['tuning'])==1
    print(f.clock.probe(z[0].astype(np.float32),a.cast(args,32),16,'Global','state').shape)
