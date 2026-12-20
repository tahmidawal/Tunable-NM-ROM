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
# Usage (after every `git commit` on the lane): bash experiments/vlasov4d-onepct/sync_github.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

LOCAL_BASE=3c16dbd21c07ddfbeb84b4f17c0b049be74b4634    # exp/2026-12-18-vlasov4d-large (fork point of this lane)
REMOTE_BASE=91481574d30af98269e0daa252f4bcbff3a5b93e   # origin/codeonly/exp/2026-12-18-vlasov4d-large (its mirror)
MIRROR=codeonly/$(git rev-parse --abbrev-ref HEAD)
MAX_BYTES=$((50 * 1024 * 1024))

df -h /home/tahmid
[[ $(df -B1 --output=avail /home/tahmid | tail -1) -ge 3221225472 ]] || exit 83
git fetch -q origin "+refs/heads/$MIRROR:refs/remotes/origin/$MIRROR" 2>/dev/null || true
PARENT=$(git rev-parse -q --verify "refs/remotes/origin/$MIRROR" || echo "$REMOTE_BASE")

export GIT_INDEX_FILE
lane=experiments/vlasov4d-onepct
GIT_INDEX_FILE=$(mktemp "$lane/.mirror.XXXXXXXX")
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git read-tree "$REMOTE_BASE^{tree}"

# Avoid rewriting the entire index once per archive file on a nearly full disk.
# Fast path applies only to a new lane, with the same size and scope checks.
if [[ -z $(git ls-tree "$LOCAL_BASE" -- "$lane") && -z $(git ls-tree "$REMOTE_BASE" -- "$lane") ]] &&
   git diff --quiet "$LOCAL_BASE" HEAD -- . ":(exclude)$lane" &&
   git ls-tree -rl HEAD -- "$lane" | awk -v cap="$MAX_BYTES" '$4>cap {bad=1} END{exit bad}'; then
  git read-tree --prefix="$lane/" "HEAD:$lane"
else
git diff --no-renames --name-status -z "$LOCAL_BASE" HEAD |
while IFS= read -r -d '' status && IFS= read -r -d '' path; do
  if [ "$status" = D ]; then
    git update-index --force-remove -- "$path"
    continue
  fi
  read -r mode type sha size _ < <(git ls-tree -l HEAD -- "$path")
  if [ "$type" = blob ] && [ "$size" -gt "$MAX_BYTES" ]; then
    echo "skipped (>${MAX_BYTES} bytes, track by SHA256): $path"
    git update-index --force-remove -- "$path"
    continue
  fi
  git update-index --add --cacheinfo "$mode,$sha,$path"
done
fi

TREE=$(git write-tree)
if [ "$TREE" = "$(git rev-parse "$PARENT^{tree}")" ]; then
  echo "mirror up to date: origin/$MIRROR"
  exit 0
fi
MSG="mirror of $(git rev-parse --short HEAD): $(git log -1 --format=%s HEAD)"
NEW=$(git commit-tree "$TREE" -p "$PARENT" -m "$MSG")
git push -q origin "$NEW:refs/heads/$MIRROR"
echo "pushed origin/$MIRROR -> ${NEW:0:9} ($MSG)"
