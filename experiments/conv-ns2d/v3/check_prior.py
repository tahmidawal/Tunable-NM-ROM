"""Compare the unchanged v2 generator with the archived v2 files, in memory."""
from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'v2'))
import make_report as v2
F=json.loads((root/'v2/checks/fits.json').read_text())
for name,render in [('REPORT-v2.md',v2.report),('LAB-LOG-ENTRY-v2.md',v2.lab)]:
    assert (root/name).read_bytes()==render(F).encode()
    print('byte-identical',name)
