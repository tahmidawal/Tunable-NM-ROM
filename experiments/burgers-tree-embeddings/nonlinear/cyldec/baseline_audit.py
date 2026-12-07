"""Audit cited timing denominators against the earlier retained JSON in git."""
import common as C
import json,re,subprocess,hashlib
from pathlib import Path

branch='exp/2026-11-03-cylinder-unsteady-rom'
artifact='experiments/cylinder-unsteady-rom/artifacts/r5-heldout01/results/timing/R5-TIMING.json'
commit=subprocess.check_output(['git','rev-parse',branch],text=True).strip()
raw=subprocess.check_output(['git','show',commit+':'+artifact]);r=json.loads(raw)
(C.HERE/'evidence/cited-r5-timing.json').write_bytes(raw)
release=C.LANE/'release/adaptive-patch-tree/results/RESULTS.md';text=release.read_text()
line=next(x for x in text.splitlines() if x.startswith('| Finite elements, body-fitted'))
parts=[x.strip() for x in line.strip('|').split('|')]
reported=float(parts[-1]);nominal=float(re.search(r'finite-element time is for its ([0-9.]+)-unit',text).group(1))
window=r['workload']['window_s'];summary=r['summary']
rows=[dict(method='FE production reference',cold_seconds_per_unit=summary['fe_cold_median_s']/window,
           warm_seconds_per_unit=summary['fe_warm_median_s']/window)]
for key,value in summary['rom'].items():
    rows.append(dict(method=key,cold_seconds_per_unit=value['cold_median_s']/window,warm_seconds_per_unit=value['warm_median_s']/window,
                     reconstruction_seconds_per_unit=value['reconstruction_median_s']/window))
C.save(C.HERE/'evidence/baseline-audit.json',dict(source_commit=commit,source_path=artifact,source_sha256=hashlib.sha256(raw).hexdigest(),
       release_source=str(release.relative_to(C.LANE)),release_sha256=C.sha(release),reported_fe_seconds_per_unit=reported,
       release_stated_fe_window=nominal,actual_timing_workload=r['workload'],threads=r['threads'],normalized_rows=rows,
       conclusion='The release used the recorded accuracy-window duration to normalize a different short timing workload. Its FE per-unit time is not supported by the retained timing JSON. Timings are Re105 on CPU, while release force errors use Re100; keep these separate contextual facts, not a matched cost/accuracy claim.'))
print('release FE seconds/unit',reported,'actual workload',window,'retained warm seconds/unit',rows[0]['warm_seconds_per_unit'])
