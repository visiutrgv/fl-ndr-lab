#!/usr/bin/env bash
# Pool every graded deployment into reports/generated and push it to GitHub.
#
#   ./publish.sh              # regenerate, commit and push if anything changed
#   PUBLISH_BRANCH=milestone2 ./publish.sh
#
# Safe to run from cron or by hand: it does nothing when the pooled tables did not
# change, so teammates only see a commit when a new deployment was graded.
# Needs: the venv, the branch checked out on this VM, and push rights (a deploy key
# or token) for the repo.
set -euo pipefail
cd "$(dirname "$0")/../.."
BRANCH=${PUBLISH_BRANCH:-milestone2}

. .venv/bin/activate
python -m flndr.pool runs --out reports/generated

git add reports/generated
if git diff --cached --quiet; then
  echo "publish: no change in pooled results"
  exit 0
fi
graded=$(ls runs/*/report/results.csv 2>/dev/null | awk -F/ '{print $2}' | grep -v pilot | paste -sd, -)
git commit -q -m "Results: pooled tables from ${graded}"
git push -q origin "HEAD:${BRANCH}"
echo "publish: pushed pooled results (${graded}) to ${BRANCH}"
