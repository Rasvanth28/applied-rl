#!/usr/bin/env bash
# Record a piece of work: refresh PROGRESS.md, commit everything, push.
#   tools/log.sh "m01: P1 epsilon-greedy passing"
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo 'usage: tools/log.sh "what you did"'; exit 1; }
.venv/bin/python tools/progress.py --fast > /dev/null
git add -A
git commit -q -m "$1"
git push -q 2>/dev/null && echo "✓ committed and pushed: $1" || echo "✓ committed locally (push failed — no remote yet?)"
grep "Autograder:" PROGRESS.md | sed 's/\*\*//g' | cut -d'·' -f1
