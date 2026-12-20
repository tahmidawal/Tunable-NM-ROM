#!/bin/bash
# Release duplicate unpacked arrays only after testing the SHA-pinned local tar.
set -euo pipefail
cd "$(dirname "$0")"
a=${1:?attempt name}
[[ "$a" =~ ^(b2|b3|easy|shear|hard|landau|stream|cal)[qxszp]?_[0-9]+$ ]]
dir=runs/$a
test -s "$dir/verified.json" && test -s "$dir/removed.txt"
hash=$(jq -er '.pack_sha // empty' "$dir/verified.json" ||
  git show HEAD:experiments/max-resolution/LARGE_FILES.sha256 | awk -v path="$dir/evidence.tar" '$2==path {print $1}')
[[ "$hash" =~ ^[a-f0-9]{64}$ ]]
test -z "$(git ls-files -- "$dir/archive/output/*.npz" "$dir/archive/output/*.npy")"
grep -Fx "$hash  $dir/evidence.tar" LARGE_FILES.sha256 | sha256sum -c -
cd "$dir/archive"
diff <(tar -tf ../evidence.tar|LC_ALL=C sort) <(awk '$2~/^output\/[[:alnum:]_]+\.np[yz]$/{print $2}' OUTPUTS.sha256 | LC_ALL=C sort)
tar --compare --file=../evidence.tar
while read -r _ path; do
    if [[ "$path" =~ ^output/[[:alnum:]_]+\.np[yz]$ ]]; then
        rm -- "$path"
    fi
done < OUTPUTS.sha256
