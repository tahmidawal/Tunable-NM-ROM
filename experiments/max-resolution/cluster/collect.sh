#!/bin/bash
# Adapted from conv-complexity/cluster/collect.sh. Verify and archive failed attempts too.
source "$(dirname "$0")/common.sh"
JOB=$(cat "$L/job.id")
[[ "$JOB" =~ ^[0-9]+$ ]]
D="$L/archive"
mkdir -p "$D"
$SSH tufts-login "sacct -j $JOB -X -nP -o JobID,JobName,State,ElapsedRaw,ExitCode,AllocTRES,WorkDir" > "$L/accounting.txt"
IFS='|' read -r id name state seconds code tres dir < "$L/accounting.txt"
[[ "$id" = "$JOB" && "$name" = "mr_$A" && "$dir" = "$R" && "$seconds" =~ ^[0-9]+$ ]]
[[ "$state" =~ ^(COMPLETED|FAILED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL)$ ]]
$SSH tufts-login "cd $R && test -f logs/$JOB.out && sha256sum -c MANIFEST.sha256 --quiet && find logs output -type f -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum > ARCHIVE.sha256"
if [[ "$TAG" == *p && ( "$state" == COMPLETED || "$A" == landaup_1 ) ]]; then
  # Stream the exact raw pack once. Never require two loose copies on the local disk.
  rsync -a -e "$SSH" --exclude .nv --exclude experiments --exclude cache --exclude tmp \
        --exclude '*.npz' --exclude '*.npy' "tufts-login:$R/" "$D/"
  test ! -e "$L/evidence.tar"
  $SSH tufts-login "cd $R && find output -type f \\( -name '*.npz' -o -name '*.npy' \\) -print0 | sort -z | tar --no-recursion --null -cf - -T -" > "$L/evidence.part"
  bash report.sh members10.py "$L"
  mv "$L/evidence.part" "$L/evidence.tar"
else
  rsync -a -e "$SSH" --exclude .nv --exclude experiments --exclude cache --exclude tmp "tufts-login:$R/" "$D/"
  (cd "$D" && sha256sum -c ARCHIVE.sha256 --quiet)
fi
cmp "$D/MANIFEST.sha256" "$L/stage/MANIFEST.sha256"
test -f "$D/logs/$JOB.out" && test -f "$D/logs/$JOB.err"
if [ "$state" = COMPLETED ]; then
  if [[ "$TAG" != *p ]]; then
    (cd "$D" && sha256sum -c OUTPUTS.sha256 --quiet &&
      diff <(awk '{print $2}' OUTPUTS.sha256 | sort) <(find output -type f | sort))
  fi
  test -s "$D/output/result.json" && test -f "$D/output/COMPLETE"
  for pat in '^jax_backend=gpu$' 'x64=True' 'precision=highest' '^ALL-DONE$'; do
    grep -qE "$pat" "$D/logs/$JOB.out"
  done
  grep -q "output/cell.*npz" "$D/OUTPUTS.sha256"
  test "$(cat "$D/output/COMPLETE")" = "$(sha256sum "$D/output/result.json"|cut -d" " -f1)"
  grep -q "NVIDIA H200" "$D/logs/$JOB.out"
  if grep -Ei "captured.*constant|out of memory|oom-kill|no space left|cuInit.*failed" "$D/logs/$JOB."*; then
    case "$A/$JOB" in
      landau_1/8490465|stream_1/8490466) echo "Excluded by A1" ;;
      *) echo "Review log before removing"; exit 4 ;;
    esac
  fi
  jq -e --arg id "$JOB" --arg commit "$(cat "$D/COMMIT.txt")" '.job==$id and .commit==$commit and .jax_backend=="gpu" and .dtype=="float64" and .precision=="highest"' "$D/output/result.json"
fi
find "$D" -type f -size +50000000c -print0 | xargs -0 -r sha256sum >> LARGE_FILES.sha256
sort -u -o LARGE_FILES.sha256 LARGE_FILES.sha256
digest=$(sha256sum "$D/ARCHIVE.sha256" | cut -d' ' -f1)
$SSH tufts-login "cd $R && echo '$digest  ARCHIVE.sha256' | sha256sum -c - && sha256sum -c ARCHIVE.sha256 --quiet && cd $NS && rm -rf -- '$A' && test ! -e '$A'"
echo "$R $JOB $digest" > "$L/removed.txt"
echo "$A $JOB $state $seconds GPU-seconds verified and removed"
