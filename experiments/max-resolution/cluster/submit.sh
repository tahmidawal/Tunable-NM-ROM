#!/bin/bash
# Adapted from conv-complexity and conv-ns3d/v2. Locked reservation and exclusive directory.
source "$(dirname "$0")/common.sh"
exec 8>.tmp/submit.lock
flock -x 8
test -f "$L/stage/run.sbatch" && test ! -e "$L/submit.log"
test -s checks/smoke.log && grep -q '^SMOKE PASSED$' checks/smoke.log
grep -qx "SMOKE PASSED" checks/kernels.log
grep -qx "SMOKE PASSED" checks/query.log
if [[ $TAG == *p ]]; then
  grep -qx "SMOKE PASSED" checks/p-cohorts.log
  grep -qx "SMOKE PASSED" checks/p-flow.log
fi
if [[ "$A" == landaup_2 ]]; then grep -qx "SMOKE PASSED" checks/p-memory.log; fi
if [[ "$A" =~ ^(b2|b3|shear)p_2$ ]]; then grep -qx "SMOKE PASSED" checks/p-edge.log; fi
if [[ $TAG == *q ]]; then grep -qx "SMOKE PASSED" "checks/q-${TAG%q}.log"; fi
if [[ "$A" == b2q_2 ]]; then grep -qx "SMOKE PASSED" checks/extended.log; fi
if [[ "$A" == hardq_2 ]]; then grep -qx "SMOKE PASSED" checks/extended-hard.log; fi
if [[ $TAG == *s ]]; then grep -qx "SMOKE PASSED" "checks/sym-${TAG%s}.log"; fi
if [[ $TAG == *z ]]; then grep -qx "SMOKE PASSED" "checks/endpoint-${TAG%z}.log"; fi
if [[ $TAG == cal ]]; then grep -qx "SMOKE PASSED" checks/cal.log; fi
if [[ $TAG == b3x ]]; then grep -qx "SMOKE PASSED" checks/prefix.log; fi
if [[ $TAG == easyx || $TAG == shearx ]]; then grep -qx "SMOKE PASSED" checks/planar.log; fi
if [[ $TAG =~ ^(landau|stream)$ ]]; then grep -qx "SMOKE PASSED" checks/slabs.log; fi
(cd "$L/stage" && sha256sum -c MANIFEST.sha256 --quiet)
test "$(cat "$L/stage/COMMIT.txt")" = "$(git rev-parse HEAD)"
test "$(git diff 50230fd84f3e1eeeb3c8086a49a879b804b4325f HEAD --name-only | grep -vc '^experiments/max-resolution/' || true)" -eq 0
remote=$(git rev-parse origin/codeonly/exp/2026-12-19-max-resolution)
test "$(git rev-parse "$remote:experiments/max-resolution/DESIGN.md")" = "$(git rev-parse HEAD:experiments/max-resolution/DESIGN.md)"
total=0
for d in runs/*; do
  if [ -s "$d/removed.txt" ]; then
    seconds=$(cut -d'|' -f4 "$d/accounting.txt")
  elif [ -e "$d/submit.log" ] || [ "$d" = "$L" ]; then
    seconds=$((3600*$(cat "$d/hours")))
  else
    continue
  fi
  [[ "$seconds" =~ ^[0-9]+$ ]]
  total=$((total+seconds))
done
echo "Reserved including $A $total GPU-seconds"
((total <= 216000))
token="$A.$(hostname).$$.$(date +%s%N)"
$SSH tufts-login "mkdir -p $NS/.staging && test ! -e $R && mkdir $NS/.staging/$token"
rsync -a -e "$SSH" "$L/stage/" "tufts-login:$NS/.staging/$token/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s -- $A $token" <<'REMOTE' | tee "$L/submit.log"
set -euo pipefail
a=$1
test ! -e "$a" || { echo 'attempt exists'; exit 3; }
q=$(squeue -u "$USER" -h -o "%i %j %T %Z")
echo "queue before"
echo "$q" | awk '$2~/^mr_/'
test "$(echo "$q" | awk '$2~/^mr_/{c++}END{print c+0}')" -lt 8
mv -T ".staging/$2" "$a"
cd "$a"
sha256sum -c MANIFEST.sha256 --quiet
jid=$(sbatch --parsable run.sbatch | cut -d ';' -f1)
echo "JOB $jid"
echo "queue after"
squeue -u "$USER" -h -o "%i %j %T %Z" | awk -v id="$jid" -v d="$PWD" -v n="mr_$a" '
$2~/^mr_/{print} $4==d{c++; if($1==id && $2==n)ok++} END{exit !(c==1 && ok==1)}'
REMOTE
awk '/^JOB [0-9]+$/{print $2}' "$L/submit.log" > "$L/job.id"
grep -qE '^[0-9]+$' "$L/job.id"
