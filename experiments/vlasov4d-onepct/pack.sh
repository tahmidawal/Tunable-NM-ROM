#!/bin/bash
# Lossless second compression of the NPZ byte stream for mirror portability.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---check}
[[ $mode == --pack || $mode == --check ]]
while read -r digest path; do
  [[ $path =~ ^runs/sRace[0-9]+/output/d3c[0-3].npz$ && $digest =~ ^[0-9a-f]{64}$ ]] || exit 1
  file="packed/${path#runs/}.xz"
  if [[ $mode == --pack && ! -f $file ]]; then
    mkdir -p "$(dirname "$file")"
    xz -3 -c "$path" > "$file"
  fi
  test "$(stat -c %s "$file")" -lt 50000000
  [[ $(xz -dc "$file" | sha256sum) == "$digest  -" ]]
  if [[ ! -e $path ]]; then xz -dc "$file" > "$path"; fi
  printf '%s  %s\n' "$digest" "$path" | sha256sum -c - --quiet
done < LARGE_FILES.sha256
