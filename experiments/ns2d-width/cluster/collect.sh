#!/bin/bash
# Adapted from conv-complexity/cluster/collect.sh. Keep failed jobs separate.
source "$(dirname "$0")/common.sh"
D="runs/$A"
L="$D/archive"
id=$(awk '/^Submitted batch job / {print $NF}' "$D/submit.log")
[[ "$id" =~ ^[0-9]+$ ]]
test ! -e "$D/deleted"
mkdir -p "$L"
$SSH tufts-login "sacct -nPX -j $id -o JobIDRaw,JobName,Partition,State,ExitCode,ElapsedRaw,AllocTRES,WorkDir" > "$D/accounting.psv"
cat "$D/accounting.psv"
grep -Eq "^$id\|nw_$A\|gpu\|(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY)\|" "$D/accounting.psv"
grep -qF "|$NS/$A" "$D/accounting.psv"
$SSH tufts-login "set -eo pipefail; cd $NS/$A; q=\$(squeue -u \"\$USER\" -h -o %i); ! grep -qx $id <<< \"\$q\" || exit 4; test -f logs/$id.out; test -f logs/$id.err; sha256sum -c MANIFEST.sha256 --quiet; find . -type f ! -path './tmp/*' ! -path './cache/*' -print0 | sort -z | xargs -0 sha256sum" > "$D/TRANSFER.sha256"
rsync -e "$SSH" -a --partial --exclude cache --exclude tmp "tufts-login:$NS/$A/" "$L/"
(cd "$L"; sha256sum -c ../TRANSFER.sha256 --quiet; sha256sum -c MANIFEST.sha256 --quiet)
(cd "$L"; diff <(awk '{print $2}' ../TRANSFER.sha256 | sort) <(find . -type f | sort))
cmp "$D/MANIFEST.sha256" "$L/MANIFEST.sha256"
if grep -qF '|COMPLETED|0:0|' "$D/accounting.psv"; then
    (cd "$L"; sha256sum -c OUTPUTS.sha256 --quiet
    diff <(awk '{print $2}' OUTPUTS.sha256 | sort) <(find output -type f | sort))
    grep -qx "jax_backend=gpu" "$L/logs/$id.out"
    grep -q "^x64=True precision=highest " "$L/logs/$id.out"
    grep -q "^independent gate " "$L/logs/$id.out"
    grep -qx "ALL-DONE" "$L/logs/$id.out"
    test -s "$L/output/W.npz" && test -s "$L/output/result.json"
    test "$(cat "$L/output/COMPLETE")" = "$id"
    cmp "$D/COMMIT.txt" "$L/COMMIT.txt"
else
    echo "Failed attempt $A archived for diagnosis. Retaining on Tufts pending review."
    exit 3
fi
# Delete only our verified terminal job, protecting against a changed manifest.
manifest=$(sha256sum "$L/OUTPUTS.sha256" | cut -d' ' -f1)
$SSH tufts-login "set -e; cd $NS; test ! -L $A; test \"\$(cat $A/output/COMPLETE)\" = '$id'; echo '$manifest  $A/OUTPUTS.sha256' | sha256sum -c -; rm -rf -- $A; test ! -e $A"
echo "$id $NS/$A" > "$D/deleted"
find "$D" -type f -size +50000000c -print0 | xargs -0 -r sha256sum > "$D/LARGE_FILES.sha256"
echo "Collected $A after verified transfer. Run accept.py before fitting."
