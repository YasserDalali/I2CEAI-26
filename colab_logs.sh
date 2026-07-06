#!/usr/bin/env bash
# Print the newest Colab run report from the colab-logs branch.
set -euo pipefail
cd "$(dirname "$0")"

if ! git fetch origin colab-logs 2>/dev/null; then
  echo "No colab-logs branch yet — no Colab runs have reported."
  exit 0
fi

LATEST=$(git ls-tree --name-only origin/colab-logs | grep '^run-' | sort | tail -n 1 || true)
if [ -z "${LATEST}" ]; then
  echo "colab-logs branch exists but contains no runs."
  exit 0
fi

echo "=== ${LATEST} — status.json ==="
git show "origin/colab-logs:${LATEST}/status.json"
for f in error.log metrics.json; do
  if git cat-file -e "origin/colab-logs:${LATEST}/${f}" 2>/dev/null; then
    echo ""
    echo "=== ${LATEST} — ${f} ==="
    git show "origin/colab-logs:${LATEST}/${f}"
  fi
done
