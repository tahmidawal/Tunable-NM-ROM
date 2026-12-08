"""Export configuration from the runtime-verified cylinder case, not typed prose."""
import common as C
import json
from bench import cylinder_case as CY

r=json.loads((C.HERE/'evidence/cycmp0110-forces.json').read_text());assert r['evidence_audit']['accepted']
case='release/adaptive-patch-tree/bench/cylinder_case.py';assert C.sha(C.LANE/case)==r['meta']['sources'][case]
native=next(v for v in r['rows'] if v['panel']=='native_polynomial');cfg=native['invocation_config']
C.save(C.HERE/'evidence/case-geometry.json',dict(family='DFG 2D-2 channel cylinder',source=case,source_sha256=C.sha(C.LANE/case),
       verified_runtime_evidence_sha256=C.sha(C.HERE/'evidence/cycmp0110-forces.json'),lengths=list(map(float,CY.LENGTHS)),
       roots=list(map(int,CY.ROOTS)),center=list(map(float,CY.CENTER)),diameter=float(CY.DIAMETER),
       maximum_inflow=float(CY.UMAX),mean_inflow=float(CY.UMEAN),
       mask={k:cfg[k] for k in ('eta','smooth','inset')},maximum_level=int(native['setting'].split(':')[2])))
print('Geometry exported from the runtime-verified source and retained native configuration.')
