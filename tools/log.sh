#!/usr/bin/env bash
# Record a piece of work: refresh PROGRESS.md, commit everything, push.
#   tools/log.sh "m01: P1 epsilon-greedy passing"
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo 'usage: tools/log.sh "what you did"'; exit 1; }
.venv/bin/python tools/progress.py --fast > /dev/null
git add -A
git commit -q -m "$1" || { echo "nothing new to commit"; }
if err=$(git push -q 2>&1); then
  echo "✓ committed and pushed: $1"
else
  echo "✓ committed locally, but the push FAILED. Git said:"
  echo "$err" | sed 's/^/    /'
  echo "  Your work is safe. Retry later with:  git push"
fi
grep "Autograder:" PROGRESS.md | sed 's/\*\*//g' | cut -d'·' -f1
