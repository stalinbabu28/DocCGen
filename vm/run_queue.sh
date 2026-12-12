#!/usr/bin/env bash
# Run a queue of experiments from start to end. Safe to run again after a Spot preemption.
#
#   bash vm/run_queue.sh vm/example_queue.txt
#
# A script beside the queue, <queue name>.pre.sh, is run first if it exists. If it fails, no job
# runs, the state is preflight_failed and its last output line is the reason.
#
# NO_SHUTDOWN=1   leave the VM running at the end, also after an error
# QUEUE_RUN_ID    names the log, summary and progress files (default: the start time)
# ALLOW_FINAL=1   permit --final / test-split jobs (command line only; ignored in vm.env)
# JOB_TIMEOUT_HOURS, TESTS_TIMEOUT_MINUTES, BACKUP_TIMEOUT_MINUTES (vm.env; 0 = no limit)
# QUEUE_FINISH_HOOK  script run as "<script> complete <run id> <summary>" before shutting down
#                    (set by ticket_runner.sh)
#
# Every exit after the arguments are read writes a summary, tries a backup and shuts the VM down.
# The one exception: a second run_queue.sh refused by the lock must not stop the first one's VM.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -eq 1 ] || { echo "usage: bash vm/run_queue.sh <queue_file>" >&2; exit 2; }
QUEUE_ARG="$1"
QUEUE="$1"
[ -f "$QUEUE" ] || QUEUE="$ROOT/$1"
[ -f "$QUEUE" ] && QUEUE="$(cd "$(dirname "$QUEUE")" && pwd)/$(basename "$QUEUE")"
ENV_FILE="${VM_ENV:-$ROOT/vm/vm.env}"

# Taken from the command line before vm.env is read, so that vm.env cannot change them.
allow_final="${ALLOW_FINAL:-0}"
no_shutdown="${NO_SHUTDOWN:-0}"
requested_id="${QUEUE_RUN_ID:-}"
finish_hook="${QUEUE_FINISH_HOOK:-}"
unset QUEUE_RUN_ID QUEUE_FINISH_HOOK

cd "$ROOT" || exit 2
mkdir -p outputs/logs outputs/experiments
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUN_ID="$STAMP"
bad_id=""
if [ -n "$requested_id" ]; then
    if [[ "$requested_id" =~ ^[A-Za-z0-9_-]{1,64}$ ]]; then RUN_ID="$requested_id"; else bad_id=1; fi
fi
LOG="outputs/logs/queue_$RUN_ID.log"
SUMMARY="outputs/logs/queue_$RUN_ID.summary.txt"
if command -v flock >/dev/null; then
    exec 9> outputs/logs/queue.lock
    flock -n 9 || {
        echo "another run_queue.sh is already running; nothing was started" \
            | tee -a "outputs/logs/queue_refused_$STAMP.log" >&2
        exit 2
    }
fi
# tee must outlive a signal, and must not hold the lock
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG" 9>&-) 2>&1

HOST="$(hostname)"
GIT_SHA="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
BUCKET=""
done_jobs=() skipped_jobs=() failed_jobs=()
total_jobs=0
tests="not run"
state="setup_error"
reason="unexpected exit (see the log)"
interrupted=""

# bounded <command...>: stop it after BACKUP_TIMEOUT_MINUTES (the whole process group).
backup_minutes() {
    [[ "${BACKUP_TIMEOUT_MINUTES:-10}" =~ ^[0-9]+([.][0-9]+)?$ ]] && echo "${BACKUP_TIMEOUT_MINUTES:-10}" || echo 10
}
bounded() { timeout --kill-after=60 "$(backup_minutes)m" "$@" 9>&-; }

explain() {  # explain <what> <exit code>
    if [ "$2" -eq 124 ] || [ "$2" -eq 137 ]; then
        echo "WARNING: $1 timed out after $(backup_minutes) min"
    else
        echo "WARNING: $1 failed (exit $2)"
    fi
}

backup() {  # backup <directory relative to the repository>; never deletes remote files
    [ -d "$1" ] || return 0
    bounded gcloud storage rsync --recursive "$1" "gs://$BUCKET/$HOST/${1#outputs/}" < /dev/null \
        || { explain "backup of $1" $?; return 1; }
}

json_list() {  # job names hold only letters, digits and _.-[], so they need no escaping
    local out="" item
    for item in "$@"; do out+="${out:+, }\"$item\""; done
    printf '[%s]' "$out"
}

progress() {  # progress <current job or empty> <state>; a failed upload never stops the queue
    local file=outputs/logs/progress.json current=null
    [ -n "$1" ] && current="\"$1\""
    printf '{"run_id": "%s", "total_jobs": %d, "done": %s, "skipped": %s, "failed": %s, "current_job": %s, "state": "%s", "updated_at": "%s"}\n' \
        "$RUN_ID" "$total_jobs" \
        "$(json_list ${done_jobs[@]+"${done_jobs[@]}"})" \
        "$(json_list ${skipped_jobs[@]+"${skipped_jobs[@]}"})" \
        "$(json_list ${failed_jobs[@]+"${failed_jobs[@]}"})" \
        "$current" "$2" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$file.tmp" && mv -f "$file.tmp" "$file" \
        || { echo "WARNING: could not write $file"; return 0; }
    [ -n "$BUCKET" ] || return 0
    bounded gcloud storage cp "$file" "gs://$BUCKET/$HOST/progress/$RUN_ID.json" < /dev/null \
        || explain "progress upload" $?
}

finish() {
    local status=$?
    trap - EXIT
    if [ -n "$interrupted" ]; then
        state="interrupted"
        reason="stopped by SIG$interrupted"
    fi
    [ "$state" = "setup_error" ] && status=2
    # An earlier summary under the same QUEUE_RUN_ID is kept aside.
    [ -e "$SUMMARY" ] && mv -f "$SUMMARY" "$SUMMARY.previous-$STAMP"
    {
        echo "== queue summary ($STAMP, host $HOST)"
        echo "state: $state"
        [ -n "$reason" ] && echo "reason: $reason"
        echo "run_id: $RUN_ID"
        echo "queue: $QUEUE"
        echo "git: $GIT_SHA"
        echo "started: $STARTED"
        echo "ended: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "tests: $tests"
        echo "done (${#done_jobs[@]}): ${done_jobs[*]:-}"
        echo "skipped, already complete (${#skipped_jobs[@]}): ${skipped_jobs[*]:-}"
        echo "failed or refused (${#failed_jobs[@]}): ${failed_jobs[*]:-}"
        [ -n "$interrupted" ] && echo "interrupted by SIG$interrupted"
    } | tee "$SUMMARY"
    progress "" "$state"
    if [ -n "$BUCKET" ]; then
        bounded gcloud storage rsync --recursive outputs "gs://$BUCKET/$HOST" --exclude='.*queue\.lock$' < /dev/null \
            || { explain "final backup" $?; echo "results are still on the VM disk"; }
    else
        echo "WARNING: BUCKET is not known; nothing was backed up"
    fi
    if [ -n "$finish_hook" ]; then
        bounded bash "$finish_hook" complete "$RUN_ID" "$ROOT/$SUMMARY" < /dev/null || explain "finish hook" $?
    fi
    if [ -n "$interrupted" ]; then
        echo "interrupted: not shutting the VM down (idle_stop.sh will if it stays idle)"
    elif [ "$no_shutdown" = "1" ]; then
        echo "NO_SHUTDOWN=1: leaving the VM running"
    else
        echo "shutting down"
        sudo shutdown -h now
    fi
    exit "$status"
}
trap finish EXIT
for signal in INT TERM HUP; do
    trap "interrupted=$signal; exit 130" "$signal"
done

setup_error() {
    reason="$1"
    echo "ERROR: $1"
    exit 2
}

[ -f "$ENV_FILE" ] || setup_error "missing $ENV_FILE (copy vm/vm.env.example and edit it)"
[ -r "$ENV_FILE" ] && bash -n <(tr -d '\r' < "$ENV_FILE") || setup_error "cannot read $ENV_FILE (permissions or syntax)"
reason="error while reading $ENV_FILE (see the log)"
set -a
# shellcheck disable=SC1090
source <(tr -d '\r' < "$ENV_FILE")
set +a
reason="unexpected exit (see the log)"
export ALLOW_FINAL="$allow_final"
unset DOCCGEN_ALLOW_FINAL QUEUE_RUN_ID   # the first is set per job, never inherited
BUCKET="${BUCKET:-}"
BUCKET="${BUCKET#gs://}"
BUCKET="${BUCKET%/}"
export PATH="$PATH:/snap/bin"   # gcloud is a snap on some images; non-login shells miss it
echo "queue $QUEUE  host $HOST  started $STAMP  run_id $RUN_ID  ALLOW_FINAL=$ALLOW_FINAL NO_SHUTDOWN=$no_shutdown"

# Problems found here stop before any GPU time is used.
[ -z "$bad_id" ] || setup_error "QUEUE_RUN_ID must be 1 to 64 letters, digits, _ or -"
[ -f "$QUEUE" ] || setup_error "no such queue file: $QUEUE_ARG"
for name in BUCKET DOCCGEN_MODEL_PATH DOCCGEN_DOCS_ROOT HF_HOME; do
    [ -n "${!name:-}" ] || setup_error "$name is not set in $ENV_FILE"
done
JOB_TIMEOUT_HOURS="${JOB_TIMEOUT_HOURS:-6}"
TESTS_TIMEOUT_MINUTES="${TESTS_TIMEOUT_MINUTES:-20}"
BACKUP_TIMEOUT_MINUTES="${BACKUP_TIMEOUT_MINUTES:-10}"
[[ "$JOB_TIMEOUT_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] || setup_error "JOB_TIMEOUT_HOURS must be a number of hours"
for name in TESTS_TIMEOUT_MINUTES BACKUP_TIMEOUT_MINUTES; do
    [[ "${!name}" =~ ^[0-9]+([.][0-9]+)?$ ]] || setup_error "$name must be a number of minutes"
done
export HF_HOME DOCCGEN_MODEL_PATH DOCCGEN_DOCS_ROOT
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 PYTHONPATH="$ROOT"
export DOCCGEN_TEST_MODEL="$DOCCGEN_MODEL_PATH"
PY="${VM_PYTHON:-${VENV:-$HOME/envs/doccgen}/bin/python}"

command -v "$PY" >/dev/null || setup_error "no Python at $PY (run vm/setup_vm.sh)"
[ -f "$DOCCGEN_MODEL_PATH/DOWNLOAD_INFO.json" ] || setup_error "no DOWNLOAD_INFO.json in $DOCCGEN_MODEL_PATH"
[ -d "$DOCCGEN_DOCS_ROOT" ] || setup_error "no docs directory $DOCCGEN_DOCS_ROOT"
jobs_list="$("$PY" -B vm/queue_logic.py list "$QUEUE")" \
    || setup_error "bad queue file: $("$PY" -B vm/queue_logic.py list "$QUEUE" 2>&1 >/dev/null)"
mapfile -t job_names < <(printf '%s\n' "$jobs_list" | cut -f2)
total_jobs=${#job_names[@]}
date -u | bounded gcloud storage cp - "gs://$BUCKET/$HOST/write_check.txt" \
    || setup_error "cannot write to gs://$BUCKET (bucket name, VM service account or storage scope)"

PRE="${QUEUE%.txt}.pre.sh"
if [ -f "$PRE" ]; then
    echo "== queue preflight (${PRE##*/})"
    pre_log="outputs/logs/preflight_$RUN_ID.log"
    PY="$PY" timeout --foreground --kill-after=60 "${TESTS_TIMEOUT_MINUTES}m" \
        bash <(tr -d '\r' < "$PRE") < /dev/null 2>&1 9>&- | tee "$pre_log"
    code=${PIPESTATUS[0]}
    if [ "$code" -ne 0 ]; then
        state="preflight_failed"
        tests="not run; no job was run"
        if [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then
            reason="the queue preflight timed out after $TESTS_TIMEOUT_MINUTES min"
        else
            reason="the queue preflight failed: $(grep -v '^[[:space:]]*$' "$pre_log" | tail -n 1 | cut -c1-600)"
        fi
        exit 1
    fi
fi

echo "== test suite"
# --foreground keeps Ctrl-C working; whatever ignores TERM is killed a minute later.
timeout --foreground --kill-after=60 "${TESTS_TIMEOUT_MINUTES}m" \
    "$PY" -B -m unittest discover -s tests -p "test_phase*.py" < /dev/null 9>&-
code=$?
if [ "$code" -ne 0 ]; then
    state="tests_failed"
    if [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then
        reason="the test suite timed out after $TESTS_TIMEOUT_MINUTES min"
        tests="FAILED (timed out); no job was run"
    else
        reason="the test suite failed"
        tests="FAILED; no job was run"
    fi
    exit 1
fi
tests="passed"
progress "${job_names[0]}" running

run_job() {  # run_job <config> <name> <flag>
    local config="$1" name="$2" flag="$3" action output code count
    echo "== $name ($config)"
    action="$("$PY" -B vm/queue_logic.py decide "$config" "$name" "$flag" < /dev/null)"
    output="outputs/experiments/$name"
    local command=(timeout --foreground --kill-after=60 "${JOB_TIMEOUT_HOURS}h"
                   "$PY" -B -m evaluation.run_experiment --config "$config" --output "$output")
    case "$action" in
        skip)   echo "already complete"; skipped_jobs+=("$name"); backup "$output"; return ;;
        stale_complete*) echo "$action"; failed_jobs+=("$name[stale_complete]"); return ;;
        fresh)  ;;
        resume) command+=(--resume) ;;
        *)      echo "${action:-error: no decision}"; failed_jobs+=("$name"); return ;;
    esac
    echo "$action"
    if [ "$flag" = "--final" ]; then   # decide() has already required ALLOW_FINAL=1
        DOCCGEN_ALLOW_FINAL=1 "${command[@]}" --final < /dev/null 9>&-
    else
        "${command[@]}" < /dev/null 9>&-
    fi
    code=$?
    if [ "$code" -eq 0 ]; then
        count="$("$PY" -B vm/queue_logic.py exceptions "$name" < /dev/null)"
        [ "${count:-0}" != "0" ] && name="$name[${count}_task_exceptions]"
        done_jobs+=("$name")
    elif [ "$code" -eq 124 ]; then
        echo "job failed: timed out after $JOB_TIMEOUT_HOURS h"; failed_jobs+=("$name[timeout]")
    else
        echo "job failed with exit code $code"; failed_jobs+=("$name")
    fi
    backup "$output"
}

index=0
while IFS=$'\t' read -r -u 3 config name flag; do
    index=$((index + 1))
    run_job "$config" "$name" "$flag"
    progress "${job_names[index]:-}" running
done 3<<< "$jobs_list"

state="completed"
reason=""
[ ${#failed_jobs[@]} -eq 0 ]
