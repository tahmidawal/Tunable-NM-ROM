import empirical_grid as q
import sites as s
import wider as w
import broad_bench as e
import three as a
r={'panel':'egridL1'}
z=q.setup(r)[:2]
r['params']=z
g=q.Search(r,[(w.lift(w.solution(u,w.harmonic(1,24),40,16),16,16),None) for u in z])
for method in s.METHODS:
    spec=(method,24,40,32)
    assert g.tune(spec,e.bundle(1,spec),16,.01)
assert len(r['picks'])==5
