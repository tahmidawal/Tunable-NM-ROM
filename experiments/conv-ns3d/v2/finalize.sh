#!/bin/bash
# Run from anywhere. One memory-limited process at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# == 1 && "$1" != --check ) ]]; then exit 2; fi
bash local.sh v2/archive.py
for a in replay_1 dev_1 fine_1 pair64_1 pair96_1 pair128_1 verify_1; do
    bash local.sh -W error::RuntimeWarning v2/analyze.py "$a" "$@"
done
bash local.sh v2/combine.py "$@"
bash local.sh make_report.py "$@"
bash local.sh make_report.py --check
for f in REPORT LAB-LOG-ENTRY; do
    git show "4fd369650e:experiments/conv-ns3d/$f.md" | cmp - "$f-v1.md"
done
bash local.sh - <<'PY'
from pathlib import Path
import xml.etree.ElementTree as ET
import re
for name in ["curves.svg","v2/matched.svg"]:
    ET.parse(name)
for name in ["REPORT.md","v2/MATCHES.md","v2/CONTROL.md"]:
    p=Path(name)
    lines=p.read_text().splitlines()
    assert lines[0].startswith("# ") and [s for s in lines if s.startswith("## ")][-1]=="## Glossary"
    for link in re.findall(r"\]\(([^)]*)\)",p.read_text()):
        assert (p.parent/link).exists(),link
    prev=0
    for line in lines:
        if line.startswith("| "):
            k=line.count("|")
            assert not prev or prev==k,(name,line)
            prev=k
        else:prev=0
print("both studies regenerated, linked files present, tables and SVG documents valid")
PY
