"""Exercise each driver's case, reference and on-disk replay contract at tiny sizes."""
import sys
from tempfile import TemporaryDirectory
import study as d
from model import HERE, F, P
kind = sys.argv[1]
assert kind in ("mesh","core")
d.N,d.R=12,4
P.update(widths=[4],steps=[20,40],meshes=[12,16],space=[12],quad=[8,12],
         comparators=[12],cnab2=[20],rk4=[10],cost_steps=[20],reps=1)
P[kind]["ref"]=160 if kind=="mesh" else 80
d.burn=lambda: None  # no production timing from smoke
G,ops,meta=d.setup(kind,True)
gh=d.S.spectral_basis(G,12)
with TemporaryDirectory(dir=HERE/".tmp") as td:
    d.OUT=d.Path(td)
    for i,x in enumerate(F.parameters(P["seed"],2)):
        obj=getattr(d,kind)(i,x,G,gh,ops)
        d.save(d.OUT/"sample.json",obj)
        w=obj["mesh"][12]["model"] if kind=="mesh" else obj["runs"]["4_20_tight"]
        print(kind,i,w["replay"],w.get("negative"))
print("driver smoke passed")
