#!/usr/bin/env bash
# Mirror this lane's committed work to GitHub without pushing the lane branch itself.
#
# The lane branch descends from history carrying multi-GB archive blobs that cannot
# reach GitHub, so the lane is mirrored onto origin/codeonly/<branch>, whose history is
# the filtered code-only mirror. The mirror tree is the parent mirror's base tree plus
# every path changed on the lane since LOCAL_BASE (taken from HEAD), minus files over
# MAX_BYTES, which are listed on stdout and must be tracked by SHA256 in a manifest.
# Idempotent: commits and pushes only when the mirrored tree changes.
#
# Usage (after every `git commit` on the lane): bash experiments/unified-head-span/sync_github.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mkdir -p experiments/unified-head-span/runs
exec 9>experiments/unified-head-span/runs/.mirror.lock
flock 9
SOURCE=$(git rev-parse HEAD)

LOCAL_BASE=e34631ed1024f2b34ad44daeb2c1efedd99cb0a7    # exp/2026-11-23-jcp-consolidated (fork point of the parent lanes)
REMOTE_BASE=daf56aff82eff040e258d60a293ef213c98ec958   # origin/codeonly/exp/2026-11-23-jcp-consolidated (its mirror)
MIRROR=codeonly/$(git rev-parse --abbrev-ref HEAD)
MAX_BYTES=$((50 * 1024 * 1024))

git fetch -q origin "+refs/heads/$MIRROR:refs/remotes/origin/$MIRROR" 2>/dev/null || true
PARENT=$(git rev-parse -q --verify "refs/remotes/origin/$MIRROR" || echo "$REMOTE_BASE")

export GIT_INDEX_FILE
mkdir -p experiments/unified-head-span/runs
GIT_INDEX_FILE=$(mktemp "$PWD/experiments/unified-head-span/runs/.mirror-index.XXXXXX")
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git read-tree "$REMOTE_BASE^{tree}"

git diff --no-renames --name-status -z "$LOCAL_BASE" "$SOURCE" |
while IFS= read -r -d '' status && IFS= read -r -d '' path; do
  if [ "$status" = D ]; then
    git update-index --force-remove -- "$path"
    continue
  fi
  read -r mode type sha size _ < <(git ls-tree -l "$SOURCE" -- "$path")
  if [ "$type" = blob ] && [ "$size" -gt "$MAX_BYTES" ]; then
    echo "skipped (>${MAX_BYTES} bytes, track by SHA256): $path"
    git update-index --force-remove -- "$path"
    continue
  fi
  git update-index --add --cacheinfo "$mode,$sha,$path"
done

TREE=$(git write-tree)
if [ "$TREE" = "$(git rev-parse "$PARENT^{tree}")" ]; then
  echo "mirror up to date: origin/$MIRROR"
  exit 0
fi
MSG="mirror of ${SOURCE:0:9}: $(git log -1 --format=%s "$SOURCE")"
NEW=$(git commit-tree "$TREE" -p "$PARENT" -m "$MSG")
git push -q origin "$NEW:refs/heads/$MIRROR"
echo "pushed origin/$MIRROR -> ${NEW:0:9} ($MSG)"
