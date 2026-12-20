#!/bin/bash
# Adapted from conv-complexity. A unique staged directory and a namespace lock.
source "$(dirname "$0")/common.sh"
test -f "stage/$A/run.sbatch"
test ! -e "runs/$A"
test -f stage/"$A"/DESIGN.md
TAG="$A.$(hostname).$$.$(date +%s%N)"
remote "mkdir -p $NS/.staging && mkdir $NS/.staging/$TAG && test ! -e $NS/$A"
rsync -e "$SSH" -a "stage/$A/" "tufts-login:$NS/.staging/$TAG/"
remote "cd $NS && flock -x -w 60 .submit.lock bash -s" <<REMOTE
set -euo pipefail
q=\$(squeue -u \$USER -h -o "%i %j %T %Z")
echo "squeue before"; echo "\$q"
n=\$(printf "%s\n" "\$q" | awk '\$2 ~ /^v1_/ {n++} END {print n+0}')
if (( n >= 8 )); then echo "lane cap 8"; exit 4; fi
test ! -e "$NS/$A"
! grep -Fq " v1_$A " <<<"\$q" || exit 5
mv "$NS/.staging/$TAG" "$NS/$A"
cd "$NS/$A"
sha256sum -c MANIFEST.sha256 --quiet
id=\$(sbatch --parsable run.sbatch)
echo "job=\$id"
echo "squeue after"
q=\$(squeue -u \$USER -h -o "%i %j %T %Z")
echo "\$q"
awk -v id="\$id" '\$4=="$NS/$A" {n++; if (\$1==id && \$2=="v1_$A") ok=1} END {exit !(ok && n==1)}' <<<"\$q"
REMOTE
