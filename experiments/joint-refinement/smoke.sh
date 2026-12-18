#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .tmp
panel=$1
stage=.tmp/smoke-$panel
bash cluster/snapshot.sh "${panel}_0" "$stage" smoke
bash local.sh -c 'import os,runpy,sys,signal
signal.alarm(57)
os.chdir(sys.argv.pop(1))
sys.argv[0]="study.py"
runpy.run_path("study.py",run_name="__main__")' "$stage" "$panel" --smoke
