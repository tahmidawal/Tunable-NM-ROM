#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checks/smoke
for p in n3 b2 b3 n2 sh vl vt; do
    file=".tmp/smoke-$p/output/result.json"
    [[ -f ".tmp/$p-test.log" ]] || continue
    grep -q '^verified ' ".tmp/$p-test.log" || continue
    jq -e '.complete and .smoke and .audit.max<=1e-8' "$file" >/dev/null
    jq '{panel,commit,smoke,config,backend,gpu,precision,x64,audit}' "$file" > "checks/smoke/$p.json"
    cp ".tmp/$p-test.log" "checks/smoke/$p.log"
done
