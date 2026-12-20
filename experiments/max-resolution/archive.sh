#!/bin/bash
# Pack samples as one seekable evidence file per job. Keep its exact SHA and
# the ordinary per-member hashes. Never put the large binary pack in Git.
set -euo pipefail
cd "$(dirname "$0")"
a=${1:?attempt}
[[ "$a" =~ ^(b2|b3|b3x|easy|shear|easyx|shearx|hard|landau|stream|b2s|b3s|easys|shears|hards|landaus|streams|cal|shearz|landauz|b2q|b3q|easyq|shearq|hardq|landauq|streamq|b2p|b3p|easyp|shearp|hardp|landaup|streamp)_[0-9]+$ ]]
d=runs/$a
test -s "$d/removed.txt"
(
  cd "$d/archive"
  if [ ! -s ../evidence.tar ]; then
    sha256sum --quiet -c ARCHIVE.sha256
    find output -type f \( -name '*.npy' -o -name '*.npz' \) -print0 | sort -z |
        tar --no-recursion --null -cf ../evidence.part -T -
    tar --compare --file=../evidence.part
    mv ../evidence.part ../evidence.tar
  fi
)
if [ "$(stat -c %s "$d/evidence.tar")" -gt 50000000 ]; then
  sha256sum "$d/evidence.tar" >> LARGE_FILES.sha256
  sort -u -o LARGE_FILES.sha256 LARGE_FILES.sha256
else
  git add -f -- "$d/evidence.tar"
fi
