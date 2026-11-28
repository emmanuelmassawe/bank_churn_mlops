#!/usr/bin/env bash
# Purge the revoked DagsHub token from every commit in this repo's history.
#
# ONLY run this AFTER the token has been rotated in DagsHub.
# Rewrites history and force-pushes ALL branches -> coordinate with collaborators.
#
# Usage:  ./purge_history.sh /path/to/bank_churn_mlops
set -euo pipefail

REPO="${1:-.}"
TOKEN="2d1de8dba7efe82cbd12b1887e8ec78e2172fbaa"
REPLACEMENT="[ROTATED-REVOKED-TOKEN]"

cd "$REPO"
git rev-parse --git-dir >/dev/null 2>&1 || { echo "Not a git repo: $REPO"; exit 1; }
BARE=$(git rev-parse --is-bare-repository)
# A bare mirror can't run a --tree-filter, so rewrite inside a scratch worker.
if [[ "$BARE" == "true" ]]; then
  WORK=$(mktemp -d)
  echo "==> Bare repo detected; rewriting in scratch clone $WORK"
  git clone -q "$REPO" "$WORK/repo"
  "$0" "$WORK/repo" "${@:2}"
  echo "==> Scratch clone rewritten. Push from: $WORK/repo"
  exit $?
fi

echo "==> Backing up (mirror clone) to ${REPO%/}.backup.git"
git clone --mirror -q "$REPO" "${REPO%/}.backup.git"

echo "==> Purging token from all commits (backup refs are NOT rewritten)"
FILTER_BRANCH_SQUELCH_WARNING=1 git filter-branch --force --tree-filter \
  "grep -rl '$TOKEN' . 2>/dev/null | xargs -r sed -i 's/$TOKEN/$REPLACEMENT/g'" \
  -- --all

echo "==> Deleting original refs + expiring reflogs + gc"
git for-each-ref --format='%(refname)' refs/original | xargs -r -n1 git update-ref -d
rm -rf .git/refs/original
git reflog expire --expire=now --all
git gc --prune=now -q

echo "==> Verifying"
if git grep -l "$TOKEN" $(git rev-list --all) 2>/dev/null; then
  echo "❌ Token still present in a commit tree — do NOT push."; exit 1
fi
for obj in $(git cat-file --batch-all-objects --batch-check='%(objectname) %(objecttype)' | awk '$2=="blob"{print $1}'); do
  if git cat-file blob "$obj" 2>/dev/null | grep -q "$TOKEN"; then
    echo "❌ Token still present in blob $obj — do NOT push."; exit 1
  fi
done
echo "✅ Token absent from every commit and blob."

cat <<'NEXT'
==> Now push the rewritten history:
    git push --force-with-lease origin main
    git push origin --force --all   # only the branches you intend to rewrite

==> Then, on GitHub:
    1. Settings -> Code security -> check secret-scanning alerts
    2. Ask GitHub Support to purge cached views (old commit SHAs stay reachable
       via the API/cached pages even after a force-push)
NEXT
