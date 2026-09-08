#!/usr/bin/env bash
# Sync D:/WOLF source changes to D:/WOLF/gitlab/wolf.
#
# Usage:
#   bash scripts/sync_to_gitlab.sh          # sync only
#   bash scripts/sync_to_gitlab.sh --commit # sync + auto-commit in gitlab/wolf
#
# Deploy to AI platform after sync:
#   cd gitlab/wolf && git push

set -euo pipefail

WOLF_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GITLAB_ROOT="$WOLF_ROOT/gitlab/wolf"
WIN_SRC="$(cygpath -w "$WOLF_ROOT")"
WIN_DST="$(cygpath -w "$GITLAB_ROOT")"

if [ ! -d "$GITLAB_ROOT/.git" ]; then
    echo "ERROR: $GITLAB_ROOT is not a git repo." >&2
    exit 1
fi

echo "Syncing $WOLF_ROOT -> $GITLAB_ROOT ..."

# Call PowerShell to avoid Git Bash converting /FLAG to C:/path
powershell -NoProfile -Command "
\$excludeDirs = '.git','artifacts','Robust-Gymnasium','gitlab','logs','.venv','__pycache__'
\$src = '${WIN_SRC}'
\$dst = '${WIN_DST}'

# Build robocopy exclude string
\$xdArgs = \$excludeDirs -join ' '
\$cmd = \"robocopy `\"\$src`\" `\"\$dst`\" /MIR /XD \$xdArgs /XF *.pyc *.egg-info .DS_Store /NFL /NDL /NJH /NJS\"
Invoke-Expression \$cmd | Out-Null
" || true   # robocopy exit 1 = files copied (success)

echo "Sync done."

if [[ "${1:-}" == "--commit" ]]; then
    cd "$GITLAB_ROOT"
    if git diff --quiet && git diff --cached --quiet; then
        echo "Nothing to commit in gitlab/wolf."
    else
        SOURCE_HASH=$(cd "$WOLF_ROOT" && git log -1 --pretty='%h')
        SOURCE_MSG=$(cd  "$WOLF_ROOT" && git log -1 --pretty='%s')
        git add -A
        git commit -m "sync: [$SOURCE_HASH] $SOURCE_MSG"
        echo ""
        echo "Committed in gitlab/wolf. Run: cd gitlab/wolf && git push"
    fi
fi
