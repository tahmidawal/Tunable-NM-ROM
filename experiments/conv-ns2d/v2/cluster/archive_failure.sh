#!/bin/bash
# V2-A2 only. Verify the exact exception and transfer before deleting a failed attempt.
source "$(dirname "$0")/common.sh"
[[ "$A" =~ ^vflor[a-d]$ ]]
D="runs/$A"
id=$(awk '/^Submitted batch job / {print $NF}' "$D/submit.log")
[[ "$id" =~ ^[0-9]+$ ]]
while $SSH tufts-login "squeue -u \"\$USER\" -h -o %i" |grep -qx "$id"; do sleep 20; done
rc=0
bash cluster/collect.sh "$A" || rc=$?
test "$rc" = 3
grep -q "^$id|n2_$A|gpu|FAILED|1:0|" "$D/accounting.psv"
grep -Fq "FileNotFoundError: [Errno 2] No such file or directory: 'output/bank.npz'" "$D/archive/logs/$id.err"
(cd "$D/archive" && sha256sum -c ../TRANSFER.sha256 --quiet)
$SSH tufts-login "set -e; cd $NS; test ! -L $A; cd $A; test ! -e output/COMPLETE; sha256sum --quiet -c -; cd ..; rm -rf -- $A; test ! -e $A" < "$D/TRANSFER.sha256"
echo "$id $NS/$A" > "$D/deleted"
