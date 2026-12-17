"""Tiny local tests. No production data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from model import *
import selfconv as S

assert jax.default_backend()=="gpu" and jax.config.jax_enable_x64
G,ops,meta=setup("core", True)
print(meta)
gh=S.spectral_basis(G,12)
with TemporaryDirectory(dir=HERE/".tmp") as d:
    for i,x in enumerate(F.parameters(P["seed"],2)):
        u=j.asarray(F.initial(12,x))
        t=F.make_solver(.0025,80,16)(u,x[-1],F.geometry(12))
        for p in (8,12):
            st=solver(12,4,5)[0](project(u,G),x[-1],ops[4,p],1e-7)
            print(audit_steps(12,5,x[-1],ops[4,p],st,1e-7))
            for m in (8,12,16):
                fields=decode(G,*st[:2],12,m)
                key=f"{m}-{p}.npz"
                w,_=S.witness(Path(d)/f"{i}-{key}",st,fields,gh,E3.spec_resample(t,m),1,
                              Path(d)/f"0-{key}" if i else None)
                print(m,p,w["replay"],w.get("negative"))
print("smoke passed")
