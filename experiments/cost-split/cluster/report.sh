#!/bin/bash
# Replay the committed archives with the cluster venv. No timing from this job
# enters the scientific tables. Keep original revisions separate from the report.
source "$(dirname "$0")/common.sh"
test "$TAG" = report
test ! -e "$L"
rev=$(git rev-parse HEAD)
root=$(git rev-parse --show-toplevel)
test -z "$(git status --porcelain -- .)"
mkdir "$L"
echo 1 > "$L/hours"
stage=$PWD/$L/stage
dest=$stage/experiments/cost-split
mkdir -p "$stage/logs" "$dest"
echo "$rev" > "$stage/COMMIT.txt"
cp plan.json sensitivity.json analyze.py make_report.py test_stats.py figures.py "$dest"
mkdir "$dest/checks"
for dir in runs/*; do
  [[ -e "$dir/job.id" && "$dir" != runs/report_* ]] || continue
  test -s "$dir/removed.txt"
  (cd "$dir/archive" && sha256sum --quiet -c ARCHIVE.sha256)
  version=$(cat "$dir/archive/COMMIT.txt")
  [[ "$version" =~ ^[0-9a-f]{40}$ ]]
  mapfile -t paths < <(awk '$2~/^\.\/experiments\//{print substr($2,3)}' "$dir/archive/MANIFEST.sha256")
  test "${#paths[@]}" -gt 0
  mkdir -p "$dest/sources/$version"
  git -C "$root" archive "$version" -- "${paths[@]}" | tar -x -C "$dest/sources/$version"
  mkdir -p "$dest/$dir"
  cp -al "$dir/archive" "$dir/accounting.txt" "$dir/job.id" "$dir/removed.txt" "$dest/$dir/"
done
sed -e "s|@DIR@|$R|g" -e "s/@NAME@/$A/g" -e "s/@GPU@/a100/g" -e 's/@HOURS@/1/g' \
    -e 's/--mem=160G/--mem=32G/' -e 's/--cpus-per-task=8/--cpus-per-task=4/' \
    -e 's/--time=01:00:00/--time=00:15:00/' -e '/^"\$PY" -u/,$d' cluster/template > "$stage/run.sbatch"
cat >> "$stage/run.sbatch" <<'JOB'
echo 'x64=True precision=highest'
export MPLCONFIGDIR="$PWD/cache/mpl"
mkdir output
cd experiments/cost-split
"$PY" test_stats.py
"$PY" analyze.py
"$PY" make_report.py
"$PY" figures.py
"$PY" analyze.py --check
"$PY" make_report.py --check
"$PY" figures.py --check
cp -r figures checks REPORT.md LAB-LOG-ENTRY.md ../../output/
cd ../..
printf '{"job":"%s","commit":"%s","jax_backend":"gpu","dtype":"float64","precision":"highest"}\n' "$SLURM_JOB_ID" "$SOURCE_COMMIT" > output/result.json
sha256sum output/result.json > output/COMPLETE
find output -type f -print0 | sort -z | xargs -0 sha256sum > OUTPUTS.sha256
echo REPORT CHECKED
echo ALL-DONE
JOB
(cd "$stage"; bash -n run.sbatch; find . -type f ! -path ./MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
