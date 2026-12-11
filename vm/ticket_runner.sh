#!/usr/bin/env bash
# Take one job ticket from the bucket and run its queue. Installed in /opt/doccgen-guard/ by
# install_ticket_service.sh and started once per boot; the checked-out branch cannot change it.
#
#   ticket_runner.sh                                  # the oldest pending ticket, if any
#   ticket_runner.sh complete <run_id> <summary file> # called by run_queue.sh before it shuts down
#
# Tickets: gs://$BUCKET/<hostname>/tickets/ pending/ -> claimed/ -> done/ or rejected/
# With no pending ticket nothing happens. NO_SHUTDOWN=1 (manual tests) keeps the VM up after a
# rejection; an accepted queue still shuts down when it ends.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/ticket.env" ] || { echo "no $HERE/ticket.env (run vm/install_ticket_service.sh)" >&2; exit 2; }
# shellcheck disable=SC1091
source "$HERE/ticket.env"   # DOCCGEN_REPO, BUCKET
export PATH="$PATH:/snap/bin"
REPO="$DOCCGEN_REPO"
BUCKET="${BUCKET#gs://}"
BUCKET="${BUCKET%/}"
HOST="$(hostname)"
BASE="gs://$BUCKET/$HOST"
TICKETS="$BASE/tickets"
PY="${TICKET_PYTHON:-/usr/bin/python3}"
STEP_SECONDS="${TICKET_STEP_SECONDS:-120}"     # each Cloud Storage call
GIT_SECONDS="${TICKET_GIT_SECONDS:-600}"
POLL_SECONDS="${TICKET_POLL_SECONDS:-15}"
MAX_HOURS="${TICKET_MAX_HOURS:-13}"            # longer than Google's 12 h limit on the VM
no_shutdown="${NO_SHUTDOWN:-0}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG=""
run_id="" queue="" sha="" ref=""

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
helper() { "$PY" -I -B "$HERE/ticket.py" "$@"; }
gs() { timeout --kill-after=30 "$STEP_SECONDS" gcloud storage "$@" < /dev/null; }

exists() {  # 0 yes, 1 no, 2 could not find out
    local answer
    answer="$(gs ls "$1" 2>&1)" && return 0
    case "$answer" in *"matched no objects"*) return 1 ;; esac
    echo "cannot check $1: $answer" >&2
    return 2
}

upload_log() {
    [ -z "$LOG" ] || gs cp "$LOG" "$BASE/logs/$(basename "$LOG")" > /dev/null 2>&1 \
        || echo "WARNING: the ticket log was not uploaded"
}

shut_down() {  # shut_down <exit code>
    upload_log
    if [ "$no_shutdown" = "1" ]; then
        echo "NO_SHUTDOWN=1: leaving the VM running"
    else
        echo "shutting down"
        sudo -n shutdown -h now
    fi
    exit "$1"
}

give_up() {  # something other than the ticket is wrong: it stays where it is
    echo "ERROR: $1"
    shut_down 1
}

reject() {  # reject <ticket url> <name> <reason>
    local source="$1" name="$2" reason work summary
    reason="$(printf '%s' "$3" | tr '\r\n\t' '   ' | cut -c1-500)"
    echo "REJECTED $name: $reason"
    work="$(mktemp -d)"
    gs cp "$source" "$work/in.json" > /dev/null 2>&1
    helper annotate "$work/in.json" "$work/out.json" "reason=$reason" "state=rejected" "rejected_at=$(now)"
    # Nothing that is already there is overwritten.
    if gs cp "$work/out.json" "$TICKETS/rejected/$name.json" --if-generation-match=0 \
        || gs cp "$work/out.json" "$TICKETS/rejected/$name.$STAMP.json" --if-generation-match=0; then
        gs rm "$source" || echo "WARNING: could not remove $source"
    else
        echo "WARNING: could not record the rejection; the ticket stays at $source"
    fi
    summary="$work/summary.txt"
    {
        echo "== queue summary ($STAMP, host $HOST)"
        echo "state: rejected"
        echo "reason: $reason"
        echo "run_id: $name"
        echo "queue: $queue"
        echo "git: $sha"
        echo "ended: $(now)"
    } > "$summary"
    if [ -d "$REPO/outputs/logs" ] && [ ! -e "$REPO/outputs/logs/queue_$name.summary.txt" ]; then
        cp "$summary" "$REPO/outputs/logs/queue_$name.summary.txt"
    fi
    gs cp "$summary" "$BASE/logs/queue_$name.summary.txt" --if-generation-match=0 \
        || gs cp "$summary" "$BASE/logs/ticket_rejected_${name}_$STAMP.summary.txt" \
        || echo "WARNING: the rejection summary was not uploaded"
    rm -rf "$work"
    shut_down 3
}

complete() {  # complete <run_id> <summary file>: claimed/ -> done/, with the summary's state
    local id="$1" summary="$2" state work
    [[ "$id" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || return 2
    state="$(sed -n 's/^state: //p' "$summary" | head -n 1)"
    if [ "$state" = "interrupted" ] || [ -z "$state" ]; then
        echo "ticket $id stays in claimed/ (state: ${state:-unknown})"
        return 0
    fi
    exists "$TICKETS/claimed/$id.json" || return 0   # not a ticket run, or already moved
    work="$(mktemp -d)"
    gs cp "$TICKETS/claimed/$id.json" "$work/in.json" > /dev/null || return 1
    helper annotate "$work/in.json" "$work/out.json" "state=$state" "finished_at=$(now)"
    if gs cp "$work/out.json" "$TICKETS/done/$id.json" --if-generation-match=0; then
        gs rm "$TICKETS/claimed/$id.json" || echo "WARNING: could not remove claimed/$id.json"
        echo "ticket $id moved to done/ (state: $state)"
    else
        echo "WARNING: could not write done/$id.json; the ticket stays in claimed/"
        return 1
    fi
    rm -rf "$work"
}

queue_running() {  # some run_queue.sh holds the lock
    command -v flock > /dev/null && [ -e "$REPO/outputs/logs/queue.lock" ] \
        && ! flock -n "$REPO/outputs/logs/queue.lock" true
}

if [ "${1:-}" = "complete" ]; then
    [ $# -eq 3 ] || { echo "usage: ticket_runner.sh complete <run_id> <summary file>" >&2; exit 2; }
    LOG="$REPO/outputs/logs/ticket_$2.log"
    complete "$2" "$3" 2>&1 | tee -a "$LOG"
    code=${PIPESTATUS[0]}
    upload_log
    exit "$code"
fi

# ---- the oldest pending ticket -------------------------------------------------------------
listing="$(gs ls -l "$TICKETS/pending/" 2>&1)" || {
    case "$listing" in *"matched no objects"*) echo "no pending ticket"; exit 0 ;; esac
    echo "ERROR: cannot list $TICKETS/pending/: $listing"
    exit 1   # as on a manual boot; the idle guard handles shutdown
}
# "  <size>  <time>  <url>" per object; sort by time
pending="$(printf '%s\n' "$listing" | tr -d '\r' \
    | awk -v prefix="$TICKETS/pending/" 'index($3, prefix) == 1 && $3 ~ /\.json$/ { print $2, $3 }' | LC_ALL=C sort)"
[ -n "$pending" ] || { echo "no pending ticket"; exit 0; }
count="$(printf '%s\n' "$pending" | grep -c .)"
url="$(printf '%s\n' "$pending" | head -n 1 | cut -d' ' -f2-)"
name="${url##*/}"
name="${name%.json}"
if queue_running; then
    echo "a queue is already running; ticket $name stays pending"
    exit 0
fi

if [[ "$name" =~ ^[A-Za-z0-9_-]{1,64}$ ]]; then label="$name"; else label="invalid-$STAMP"; fi
if [ -d "$REPO/.git" ] && mkdir -p "$REPO/outputs/logs"; then
    LOG="$REPO/outputs/logs/ticket_$label.log"
else
    LOG="$HOME/ticket_$label.log"
fi
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1
trap 'echo "runner stopped by a signal; a claimed ticket stays in claimed/"; exit 130' INT TERM HUP
echo "ticket runner $STAMP on $HOST: $url"
[ "$count" -eq 1 ] || echo "$count tickets pending; taking the oldest, the others stay pending"

generation="$(gs objects describe "$url" --format='value(generation)' | tr -d '\r')"
[[ "$generation" =~ ^[0-9]+$ ]] || give_up "cannot read the generation of $url"
[ "$label" = "$name" ] || reject "$url" "$label" "the file name is not a valid run_id"

# ---- claim: creating claimed/<id> only if it does not exist can succeed once ---------------
claimed="$TICKETS/claimed/$name.json"
if ! gs cp "$url" "$claimed" --if-generation-match=0; then
    exists "$claimed" && reject "$url" "$name" "run_id has already been claimed; submit a new run_id"
    give_up "could not claim $url"
fi
gs rm "$url" --if-generation-match="$generation" || echo "WARNING: could not remove the pending copy"

# ---- validate ------------------------------------------------------------------------------
work="$(mktemp -d)"
gs cp "$claimed" "$work/ticket.json" > /dev/null || give_up "cannot read $claimed"
fields="$(helper check "$work/ticket.json" "$name")" || reject "$claimed" "$name" "$fields"
IFS=$'\t' read -r run_id queue sha ref <<< "$fields"
echo "run_id $run_id  queue $queue  sha $sha  ref $ref"

for used in "$TICKETS/done/$run_id.json" "$TICKETS/rejected/$run_id.json" \
    "$BASE/logs/queue_$run_id.summary.txt" "$BASE/progress/$run_id.json"; do
    exists "$used"
    case $? in
        0) reject "$claimed" "$run_id" "run_id has been used before (${used#"$BASE"/} exists)" ;;
        2) give_up "cannot check whether run_id is new" ;;
    esac
done
[ ! -e "$REPO/outputs/logs/queue_$run_id.summary.txt" ] || reject "$claimed" "$run_id" "run_id has a summary on this VM"

# ---- the repository ------------------------------------------------------------------------
repo_git() { GIT_TERMINAL_PROMPT=0 timeout --kill-after=30 "$GIT_SECONDS" git -C "$REPO" "$@" < /dev/null; }

[ -d "$REPO/.git" ] || reject "$claimed" "$run_id" "no repository at $REPO"
changes="$(repo_git status --porcelain)" || reject "$claimed" "$run_id" "git status failed"
[ -z "$changes" ] || reject "$claimed" "$run_id" "the working tree is dirty: $(printf '%s' "$changes" | head -n 5)"
repo_git fetch origin || reject "$claimed" "$run_id" "git fetch origin failed"
repo_git cat-file -e "$sha^{commit}" || reject "$claimed" "$run_id" "commit $sha is not in the repository after fetching"
repo_git show "$sha:$queue" > "$work/queue" || reject "$claimed" "$run_id" "$queue does not exist at $sha"
problem="$(helper final "$work/queue")" || reject "$claimed" "$run_id" "$problem"
repo_git show "$sha:vm/run_queue.sh" > "$work/run_queue.sh" && grep -q QUEUE_FINISH_HOOK "$work/run_queue.sh" \
    || reject "$claimed" "$run_id" "vm/run_queue.sh at $sha is too old for job tickets"
session="ticket-$run_id"
! tmux has-session -t "=$session" 2> /dev/null || reject "$claimed" "$run_id" "tmux session $session already exists"
repo_git checkout --detach "$sha" || reject "$claimed" "$run_id" "git checkout of $sha failed"

# ---- run -----------------------------------------------------------------------------------
tmux new-session -d -s "$session" -c "$REPO" \
    "env -u NO_SHUTDOWN -u DOCCGEN_ALLOW_FINAL ALLOW_FINAL=0 QUEUE_RUN_ID=$run_id QUEUE_FINISH_HOOK=$(printf '%q' "$HERE/ticket_runner.sh") bash vm/run_queue.sh '$queue'" \
    || reject "$claimed" "$run_id" "could not start tmux session $session"
echo "queue started in tmux session $session"
started=$SECONDS
limit="$(awk -v h="$MAX_HOURS" 'BEGIN { printf "%d", h * 3600 }')"
while tmux has-session -t "=$session" 2> /dev/null; do
    if [ $((SECONDS - started)) -ge "$limit" ]; then
        echo "ERROR: the queue has run for more than $MAX_HOURS h"
        shut_down 1
    fi
    sleep "$POLL_SECONDS"
done

# ---- afterwards (run_queue.sh has normally moved the ticket already) ------------------------
if [ "$(systemctl is-system-running 2> /dev/null)" = "stopping" ]; then
    echo "the VM is stopping"
    upload_log
    exit 0
fi
summary="$REPO/outputs/logs/queue_$run_id.summary.txt"
if exists "$claimed"; then
    if [ -f "$summary" ]; then
        complete "$run_id" "$summary"
        if grep -q '^state: interrupted' "$summary"; then upload_log; exit 0; fi
    elif queue_running; then
        echo "another queue holds the lock; ticket stays in claimed/ and the VM stays up"
        upload_log
        exit 1
    else
        reject "$claimed" "$run_id" "run_queue.sh ended without writing a summary"
    fi
fi
shut_down 0
