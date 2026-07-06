#!/usr/bin/env bash
# One-command export: commit + push main, print the Colab link.
set -euo pipefail
cd "$(dirname "$0")"

MSG="${1:-colab sync $(date '+%Y-%m-%d %H:%M')}"
NOTEBOOK="PPE_Colab.ipynb"

if ! git check-ignore -q .env; then
  echo "ERROR: .env is not gitignored — refusing to sync." >&2
  exit 1
fi

ORIGIN_URL=$(git remote get-url origin 2>/dev/null) || {
  echo "ERROR: no 'origin' remote configured." >&2
  echo "Create a GitHub repo, then: git remote add origin <url>" >&2
  exit 1
}

git add -A
if git diff --cached --quiet; then
  echo "(nothing to commit)"
else
  git commit -m "${MSG}"
fi
git push -u origin main

SLUG=$(echo "${ORIGIN_URL}" | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')
echo ""
echo "Open in Colab (Runtime > Run all, GPU runtime):"
echo "  https://colab.research.google.com/github/${SLUG}/blob/main/${NOTEBOOK}"
