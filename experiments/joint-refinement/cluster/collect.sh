#!/bin/bash
# Verify a terminal job, including incomplete attempts. Delete only the
# verified, isolated job directory after a checksum-identical pull.
source "$(dirname "$0")/env.sh"
job=$(cat "$L/job.id")
[[ $job =~ ^[0-9]+$ ]]
test ! -e "$L/removed.txt"
$SSH tufts-login "sacct -X -n -P -j $job --format=JobID,JobName,State,ElapsedRaw,ExitCode,AllocTRES,WorkDir" > "$L/accounting.pending"
IFS='|' read -r id name state seconds code alloc path < "$L/accounting.pending"
[[ $id = "$job" && $name = jr_"$attempt" && $path = "$remote" && $seconds =~ ^[0-9]+$ ]]
[[ $state =~ ^(COMPLETED|FAILED|TIMEOUT|OUT_OF_MEMORY|CANCELLED|NODE_FAIL)$ ]]
[[ $(wc -l < "$L/accounting.pending") = 1 ]]
mv "$L/accounting.pending" "$L/accounting.txt"
$SSH tufts-login "cd $remote && sha256sum -c MANIFEST.sha256 --quiet && find output logs -type f -print0 | sort -z | xargs -0 -r sha256sum > TRANSFER.sha256"
rsync -a -e "$SSH" --include='/output/***' --include='/logs/***' --include='/*.sha256' --include='/COMMIT' --exclude='*' "tufts-login:$remote/" "$L/archive/"
(
  cd "$L/archive"
  cmp ../MANIFEST.sha256 MANIFEST.sha256
  cmp ../COMMIT COMMIT
  sha256sum -c TRANSFER.sha256 --quiet
  diff <(awk '{print $2}' TRANSFER.sha256 | sort) <(find logs output -type f | sort)
  if [[ $state = COMPLETED ]]; then
    [[ $code = 0:0 ]]
    sha256sum -c OUTPUTS.sha256 --quiet
    diff <(awk '{print $2}' OUTPUTS.sha256 | sort) <(find output -type f | sort)
    for pat in '^jax_backend=gpu$' 'x64=True precision=highest' '^ALL-DONE$'; do grep -qE "$pat" "logs/$job.out"; done
    if grep -Ei 'out of memory|RESOURCE_EXHAUSTED|captured constants|captured.*bytes|no space left|OOM|Traceback' logs/*; then exit 1; fi
    jq -e --arg job "$job" --arg panel "$panel" --arg rev "$(cat COMMIT)"        '.job==$job and .panel==$panel and .commit==$rev and .complete and .backend=="gpu" and .x64 and .precision=="highest" and .audit.max<=1e-8 and (.audit.swapped>1e-8) and (.audit.shifted>1e-8)' output/result.json >/dev/null
  fi
)
find "$L" -type f -size +49000000c -print0 | xargs -0 -r sha256sum >> LARGE_FILES.sha256
sort -u -o LARGE_FILES.sha256 LARGE_FILES.sha256
$SSH tufts-login "cd $remote && sha256sum -c TRANSFER.sha256 --quiet && cd $NS && rm -rf -- $attempt && test ! -e $remote && echo removed $remote" | tee "$L/removed.txt"
