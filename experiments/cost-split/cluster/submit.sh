#!/bin/bash
# Adapted from conv-complexity and conv-ns3d/v2. Locked reservation and exclusive directory.
source "$(dirname "$0")/common.sh"
exec 8>.tmp/submit.lock
flock -x 8
test -f "$L/stage/run.sbatch" && test ! -e "$L/submit.log"
test -s checks/smoke.log && grep -q '^SMOKE PASSED$' checks/smoke.log
(cd "$L/stage" && sha256sum -c MANIFEST.sha256 --quiet)
test "$(cat "$L/stage/COMMIT.txt")" = "$(git rev-parse HEAD)"
test "$(git diff c8b164125c62caa316857c51cddfd1e7386fd775 HEAD --name-only | grep -vc '^experiments/cost-split/' || true)" -eq 0
remote=$(git rev-parse origin/codeonly/exp/2026-12-18-cost-split)
test "$(git rev-parse "$remote:experiments/cost-split/DESIGN.md")" = "$(git rev-parse HEAD:experiments/cost-split/DESIGN.md)"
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
((total <= 144000))
token="$A.$(hostname).$$.$(date +%s%N)"
$SSH tufts-login "mkdir -p $NS/.staging && test ! -e $R && mkdir $NS/.staging/$token"
rsync -a -e "$SSH" "$L/stage/" "tufts-login:$NS/.staging/$token/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s -- $A $token" <<'REMOTE' | tee "$L/submit.log"
set -euo pipefail
a=$1
test ! -e "$a" || { echo 'attempt exists'; exit 3; }
q=$(squeue -u "$USER" -h -o "%i %j %T %Z")
echo "queue before"
echo "$q" | awk '$2~/^cs_/'
test "$(echo "$q" | awk '$2~/^cs_/{c++}END{print c+0}')" -lt 8
mv -T ".staging/$2" "$a"
cd "$a"
sha256sum -c MANIFEST.sha256 --quiet
jid=$(sbatch --parsable run.sbatch | cut -d ';' -f1)
echo "JOB $jid"
echo "queue after"
squeue -u "$USER" -h -o "%i %j %T %Z" | awk -v id="$jid" -v d="$PWD" -v n="cs_$a" '
$2~/^cs_/{print} $4==d{c++; if($1==id && $2==n)ok++} END{exit !(c==1 && ok==1)}'
REMOTE
awk '/^JOB [0-9]+$/{print $2}' "$L/submit.log" > "$L/job.id"
grep -qE '^[0-9]+$' "$L/job.id"
