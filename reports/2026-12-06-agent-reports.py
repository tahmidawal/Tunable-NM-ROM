"""Bring the reports of the 2026-12-06 Codex-agent lanes onto main.

For each lane: re-run the lane's own report generator in the lane, require that it reproduces the committed report
byte for byte (so the report is generated from the run JSONs, not edited), then copy the report, its aggregates and
the lane protocol into reports/ under a dated name, with a SOURCE.json recording the lane branch and commit.
Usage: python reports/2026-12-06-agent-reports.py [dhead] [costho] [hoat]
"""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WT = ROOT.parent / 'worktrees'
LANES = {
    'dhead': ('2026-12-06-hard-dense-head', 'DHEAD', '2026-12-06-harder-ns-dense-head'),
    'costho': ('2026-12-06-ns-cost-heldout', 'COSTHO', '2026-12-06-ns-cost-heldout'),
    'hoat': ('2026-12-06-hard-heldout-alltimes', 'HOAT', '2026-12-06-harder-ns-heldout-alltimes-speedup'),
}
PY = '/home/tahmid/Dev/.venv/bin/python'
for key in (sys.argv[1:] or LANES):
    wt, name, out = LANES[key]
    lane = WT / wt / 'experiments/unified-head-span'
    rep = lane / 'report'
    before = (rep / f'{name}.md').read_bytes()
    subprocess.run([PY, f'{name}.py'], cwd=rep, check=True, capture_output=True)
    after = (rep / f'{name}.md').read_bytes()
    assert before == after, f'{name}: regenerated report differs from the committed one'
    dirty = subprocess.run(['git', '-C', str(lane), 'status', '--porcelain', '--', 'report'], capture_output=True, text=True).stdout
    assert not dirty.strip(), f'{name}: report folder not clean after regeneration:\n{dirty}'
    assets = ROOT / f'{out}-assets'
    assets.mkdir(exist_ok=True)
    shutil.copy(rep / f'{name}.md', ROOT / f'{out}.md')
    shutil.copy(rep / f'{name}-aggregates.json', assets / 'aggregates.json')
    shutil.copy(lane / f'{name}-PROTOCOL.md', assets / f'{name}-PROTOCOL.md')
    head = subprocess.run(['git', '-C', str(lane), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(['git', '-C', str(lane), 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True).stdout.strip()
    (assets / 'SOURCE.json').write_text(json.dumps(dict(branch=branch, commit=head, generator=f'experiments/unified-head-span/report/{name}.py',
                                                        written_by='Codex gpt-6-astra agent; verified and copied by Claude Code'), indent=1) + '\n')
    print(key, '->', out, head[:9])
