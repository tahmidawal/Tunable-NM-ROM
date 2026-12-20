#!/bin/bash
# Adapted from conv-complexity. Require terminal accounting before any deletion.
source "$(dirname "$0")/common.sh"
id="$2"; [[ "$id" =~ ^[0-9]+$ ]]
D="runs/$A"
mkdir -p "$D"
info=$(remote "set -e; cd $NS/$A; test -f logs/$id.out; q=\$(squeue -h -j $id -o '%i' 2>/dev/null || true); test -z \"\$q\"; sacct -X -n -P -j $id -o JobID,JobName,State,ElapsedRaw,ExitCode,WorkDir")
echo "$info"
[[ "$info" == "$id|v1_$A|"*"|$NS/$A" ]]
printf "%s\n" "$info" > "$D/accounting.txt"
remote "cd $NS/$A && sha256sum logs/* > LOGS.sha256 && if test -d output; then find output -type f -print0 | sort -z | xargs -0 -r sha256sum > PULL.sha256; fi"
if [[ "$A" == y* || "$A" == z* ]]; then
  sz=$(remote "du -sb --exclude=cache --exclude=tmp $NS/$A | cut -f1")
  echo "archive bytes $sz"
  [[ $sz -lt 32000000 ]] || exit 84
  df -h /home/tahmid
  [[ $(df -B1 --output=avail /home/tahmid | tail -1) -ge 3221225472 ]] || exit 83
fi
rsync -e "$SSH" -a --exclude cache --exclude tmp "tufts-login:$NS/$A/" "$D/"
cmp "stage/$A/MANIFEST.sha256" "$D/MANIFEST.sha256"
if test -s "$D/PULL.sha256"; then (cd "$D"; sha256sum -c PULL.sha256 --quiet); fi
(cd "$D"; sha256sum -c MANIFEST.sha256 LOGS.sha256 --quiet)
if [[ "$info" == *"|COMPLETED|"* ]]; then
    (cd "$D"; sha256sum -c OUTPUTS.sha256 --quiet
     diff <(awk '{print $2}' OUTPUTS.sha256 | sort) <(find output -type f | sort)
     test -f output/COMPLETE && test -s output/result.json
     for pat in '^jax_backend=gpu$' 'x64=True' 'precision=highest' '^ALL-DONE$'; do
       grep -qE "$pat" "logs/$id.out"
     done)
else
    [[ "$info" =~ \|(FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|CANCELLED[^|]*)\| ]]
    if test -e "$D/FAILED.sha256"; then (cd "$D"; sha256sum -c FAILED.sha256 --quiet); fi
    echo "Failed attempt archived"
fi
find "$D" -type f -size +50000000c -print0 | xargs -0 -r sha256sum >> LARGE_FILES.sha256
sort -u -o LARGE_FILES.sha256 LARGE_FILES.sha256
remote "cd $NS/$A && test -f logs/$id.out && sha256sum -c LOGS.sha256 --quiet && cd $NS && rm -rf -- $NS/$A"
echo "verified and removed $NS/$A"
