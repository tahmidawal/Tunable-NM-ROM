#!/bin/bash
# Run after collect.sh has already archived the terminal log and partial files.
source "$(dirname "$0")/common.sh"
test "$A" = wmatch
D="runs/$A"
test ! -e "$D/deleted"
id=$(awk '/^Submitted batch job / {print $NF}' "$D/submit.log")
[[ "$id" =~ ^[0-9]+$ ]]
bash local.sh -c 'import accept; print(accept.timeout("wmatch",True))'
grep -q "^$id|n2_$A|gpu|TIMEOUT|" "$D/accounting.psv"
(cd "$D/archive"; sha256sum --quiet -c ../TRANSFER.sha256)
$SSH tufts-login "set -e; cd $NS; test ! -L $A; cd $A; test ! -e output/COMPLETE; sha256sum --quiet -c -; cd ..; rm -rf -- $A; test ! -e $A" < "$D/TRANSFER.sha256"
echo "$id $NS/$A" > "$D/deleted"
