#!/usr/bin/env bash
# Purge a leaked secret string from every commit in this repo's history.
#
# ONLY run this AFTER the secret has been revoked at its source. Rewriting
# history and force-pushing is irreversible for other clones.
#
# The secret is NEVER stored in this file — it is read from an environment
# variable, so this script cannot itself become a leak.
#
# Usage:
#   export LEAKED_SECRET='<the revoked token>'
#   ./scripts/purge_history.sh /path/to/bank_churn_mlops
#
# Optional:
#   LEAK_REPLACEMENT='[REDACTED]'    # substitution text (default: [REDACTED])
set -euo pipefail

REPO="${1:-.}"
REPLACEMENT="${LEAK_REPLACEMENT:-[REDACTED]}"

if [[ -z "${LEAKED_SECRET:-}" ]]; then
  cat >&2 <<'USAGE'
ERROR: LEAKED_SECRET is not set.

   export LEAKED_SECRET='<the revoked token>'
   ./scripts/purge_history.sh /path/to/repo

The secret is intentionally not stored in this script.
USAGE
  exit 2
fi

cd "$REPO"
git rev-parse --git-dir >/dev/null 2>&1 || { echo "Not a git repo: $REPO" >&2; exit 1; }

# A bare mirror has no worktree, so rewrite inside a scratch clone instead.
if [[ "$(git rev-parse --is-bare-repository)" == "true" ]]; then
  WORK=$(mktemp -d)
  echo "==> Bare repo detected; rewriting in scratch clone $WORK"
  git clone -q "$REPO" "$WORK/repo"
  "$0" "$WORK/repo" "${@:2}"
  rc=$?
  echo "==> Scratch clone rewritten. Push from: $WORK/repo"
  exit $rc
fi

export LEAKED_SECRET REPLACEMENT
export FILTER_BRANCH_SQUELCH_WARNING=1

# Helper lives outside the repo so it isn't part of any rewritten commit.
HELPER=$(mktemp -d)/redact.py
cat > "$HELPER" <<'PY'
import os
import sys

secret = os.environ["LEAKED_SECRET"]
repl = os.environ.get("LEAK_REPLACEMENT", "[REDACTED]")

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d != ".git"]
    for name in files:
        path = os.path.join(root, name)
        try:
            with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
                data = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        if secret in data:
            with open(path, "w", encoding="utf-8", errors="surrogateescape") as fh:
                fh.write(data.replace(secret, repl))
PY

echo "==> Backing up (mirror clone) to ${REPO%/}.backup.git"
git clone --mirror -q "$REPO" "${REPO%/}.backup.git"

echo "==> Rewriting history (backup refs are NOT rewritten)"
git filter-branch --force --tree-filter "python3 '$HELPER'" -- --all

echo "==> Deleting original refs + expiring reflogs + gc"
git for-each-ref --format='%(refname)' refs/original | xargs -r -n1 git update-ref -d
rm -rf .git/refs/original
git reflog expire --expire=now --all
git gc --prune=now -q

echo "==> Verifying (commit trees, then raw blobs)"
if git grep -l -F "$LEAKED_SECRET" $(git rev-list --all) 2>/dev/null | head -1 | grep -q .; then
  echo "FAILED: secret still present in a commit tree — do NOT push." >&2
  exit 1
fi
for obj in $(git cat-file --batch-all-objects --batch-check='%(objectname) %(objecttype)' | awk '$2=="blob"{print $1}'); do
  if git cat-file blob "$obj" 2>/dev/null | grep -qF "$LEAKED_SECRET"; then
    echo "FAILED: secret still present in blob $obj — do NOT push." >&2
    exit 1
  fi
done

echo "==> ✅ Secret absent from every commit and every blob."
echo "    Commits scanned: $(git rev-list --all --count)"

cat <<'NEXT'

==> Next steps:
    git push --force-with-lease origin <branch>
    git push origin --force --all          # only branches you intend to rewrite

    On GitHub:
      1. Settings -> Code security -> verify secret-scanning alerts
      2. Open a GitHub Support request to purge cached refs/pull/* views.
         Force-pushing does NOT remove old commit SHAs from the GitHub API;
         only revoking the secret makes them harmless.
NEXT
