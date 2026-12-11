#!/usr/bin/env bash
# Start run_queue.sh in a detached tmux session. Used by start_and_run.ps1.
#   bash vm/launch.sh <queue_file> [no-shutdown]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
queue="${1:?usage: bash vm/launch.sh <queue_file> [no-shutdown]}"
no_shutdown=0
[ "${2:-}" = "no-shutdown" ] && no_shutdown=1
[ -f "$queue" ] || { echo "no such queue file: $queue" >&2; exit 2; }
[ -f vm/vm.env ] || { echo "missing vm/vm.env" >&2; exit 2; }
if tmux has-session -t doccgen 2>/dev/null; then
    echo "ERROR: a 'doccgen' tmux session already exists; the queue was NOT started" >&2
    exit 1
fi
tmux new-session -d -s doccgen "env NO_SHUTDOWN=$no_shutdown bash vm/run_queue.sh '$queue'"
echo "queue started in tmux session 'doccgen' (attach: tmux attach -t doccgen)"
