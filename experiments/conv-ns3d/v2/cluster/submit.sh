#!/bin/bash
# Adapted from conv-complexity/cluster/submit.sh.
source "$(dirname "$0")/common.sh"
test -f "$L/stage/run.sbatch" && test ! -e "$L/job.id" || exit 2
(cd "$L/stage" && sha256sum -c MANIFEST.sha256 --quiet)
TAG="$A.$(hostname).$$.$(date +%s%N)"
$SSH tufts-login "mkdir -p $NS/.staging && mkdir $NS/.staging/$TAG"
rsync -a -e "$SSH" "$L/stage/" "tufts-login:$NS/.staging/$TAG/"
$SSH tufts-login "cd $NS && flock -x -w 60 .submit.lock bash -s -- $A $TAG" <<'REMOTE' | tee "$L/submit.log"
set -euo pipefail
a=$1
test ! -e "$a" || { echo "attempt exists"; exit 3; }
q=$(squeue -u "$USER" -h -o "%i %j %T %Z")
echo "queue before"
echo "$q" | awk '$2~/^n3_/'
test "$(echo "$q" | awk '$2~/^n3_/{c++}END{print c+0}')" -lt 8
mv -T ".staging/$2" "$a"
cd "$a"
sha256sum -c MANIFEST.sha256 --quiet
jid=$(sbatch --parsable run.sbatch | cut -d ';' -f1)
echo "JOB $jid"
echo "queue after"
squeue -u "$USER" -h -o "%i %j %T %Z" | awk -v id="$jid" -v d="$PWD" -v n="n3_$a" '
$2~/^n3_/{print} $4==d{c++; if($1==id && $2==n)ok++} END{exit !(c==1 && ok==1)}'
REMOTE
awk '/^JOB [0-9]+$/{print $2}' "$L/submit.log" > "$L/job.id"
grep -qE '^[0-9]+$' "$L/job.id"
