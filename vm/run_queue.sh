#!/usr/bin/env bash
# Run a queue of experiments from start to end. Safe to run again after a Spot preemption.
#
#   bash vm/run_queue.sh vm/example_queue.txt
#
# NO_SHUTDOWN=1   leave the VM running at the end
# JOB_TIMEOUT_HOURS (vm.env, default 6; 0 = no limit) stops a job that runs longer; the queue goes on.
# ALLOW_FINAL=1   permit --final / test-split jobs (command line only; ignored in vm.env)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -eq 1 ] || { echo "usage: bash vm/run_queue.sh <queue_file>" >&2; exit 2; }
QUEUE="$1"
[ -f "$QUEUE" ] || QUEUE="$ROOT/$1"
[ -f "$QUEUE" ] || { echo "no such queue file: $1" >&2; exit 2; }
QUEUE="$(cd "$(dirname "$QUEUE")" && pwd)/$(basename "$QUEUE")"
ENV_FILE="${VM_ENV:-$ROOT/vm/vm.env}"
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy vm/vm.env.example and edit it)" >&2; exit 2; }

allow_final="${ALLOW_FINAL:-0}"
no_shutdown="${NO_SHUTDOWN:-0}"
set -a
# shellcheck disable=SC1090
source <(tr -d '\r' < "$ENV_FILE")
set +a
export ALLOW_FINAL="$allow_final"
unset DOCCGEN_ALLOW_FINAL   # set per job, never inherited

for name in BUCKET DOCCGEN_MODEL_PATH DOCCGEN_DOCS_ROOT HF_HOME; do
    [ -n "${!name:-}" ] || { echo "$name is not set in $ENV_FILE" >&2; exit 2; }
done
JOB_TIMEOUT_HOURS="${JOB_TIMEOUT_HOURS:-6}"
[[ "$JOB_TIMEOUT_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "JOB_TIMEOUT_HOURS must be a number of hours" >&2; exit 2; }
BUCKET="${BUCKET#gs://}"; BUCKET="${BUCKET%/}"
export HF_HOME DOCCGEN_MODEL_PATH DOCCGEN_DOCS_ROOT
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 PYTHONPATH="$ROOT"
export DOCCGEN_TEST_MODEL="$DOCCGEN_MODEL_PATH"
export PATH="$PATH:/snap/bin"   # gcloud is a snap on some images; non-login shells miss it
PY="${VM_PYTHON:-${VENV:-$HOME/envs/doccgen}/bin/python}"
HOST="$(hostname)"

cd "$ROOT" || exit 2
mkdir -p outputs/logs outputs/experiments
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="outputs/logs/queue_$STAMP.log"
if command -v flock >/dev/null; then
    exec 9> outputs/logs/queue.lock
    flock -n 9 || { echo "another run_queue.sh is already running" >&2; exit 2; }
fi
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1   # tee must outlive a signal
echo "queue $QUEUE  host $HOST  started $STAMP  ALLOW_FINAL=$ALLOW_FINAL NO_SHUTDOWN=$no_shutdown"

# Problems found here stop before any GPU time is used and leave the VM running to be fixed.
command -v "$PY" >/dev/null || { echo "ERROR: no Python at $PY (run vm/setup_vm.sh)"; exit 2; }
[ -f "$DOCCGEN_MODEL_PATH/DOWNLOAD_INFO.json" ] || { echo "ERROR: no DOWNLOAD_INFO.json in $DOCCGEN_MODEL_PATH"; exit 2; }
[ -d "$DOCCGEN_DOCS_ROOT" ] || { echo "ERROR: no docs directory $DOCCGEN_DOCS_ROOT"; exit 2; }
jobs_list="$("$PY" -B vm/queue_logic.py list "$QUEUE")" || exit 2
date -u | gcloud storage cp - "gs://$BUCKET/$HOST/write_check.txt" \
    || { echo "ERROR: cannot write to gs://$BUCKET (bucket name, or VM storage scope)"; exit 2; }

done_jobs=() skipped_jobs=() failed_jobs=()
tests="not run"
interrupted=""

backup() {  # backup <directory relative to the repository>; never deletes remote files
    [ -d "$1" ] || return 0
    gcloud storage rsync --recursive "$1" "gs://$BUCKET/$HOST/${1#outputs/}" < /dev/null \
        || { echo "WARNING: backup of $1 failed"; return 1; }
}

finish() {
    local status=$?
    trap - EXIT
    {
        echo "== queue summary ($STAMP, host $HOST)"
        echo "tests: $tests"
        echo "done (${#done_jobs[@]}): ${done_jobs[*]:-}"
        echo "skipped, already complete (${#skipped_jobs[@]}): ${skipped_jobs[*]:-}"
        echo "failed or refused (${#failed_jobs[@]}): ${failed_jobs[*]:-}"
        [ -n "$interrupted" ] && echo "interrupted by SIG$interrupted"
    } | tee "outputs/logs/queue_$STAMP.summary.txt"
    gcloud storage rsync --recursive outputs "gs://$BUCKET/$HOST" --exclude='.*queue\.lock$' < /dev/null \
        || echo "WARNING: final backup failed; results are still on the VM disk"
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

echo "== test suite"
if "$PY" -B -m unittest discover -s tests -p "test_phase*.py" < /dev/null; then
    tests="passed"
else
    tests="FAILED; no job was run"
    exit 1
fi

while IFS=$'\t' read -r -u 3 config name flag; do
    echo "== $name ($config)"
    action="$("$PY" -B vm/queue_logic.py decide "$config" "$name" "$flag" < /dev/null)"
    output="outputs/experiments/$name"
    # --foreground keeps Ctrl-C working; a job that ignores TERM is killed a minute later.
    command=(timeout --foreground --kill-after=60 "${JOB_TIMEOUT_HOURS}h"
             "$PY" -B -m evaluation.run_experiment --config "$config" --output "$output")
    case "$action" in
        skip)   echo "already complete"; skipped_jobs+=("$name"); backup "$output"; continue ;;
        fresh)  ;;
        resume) command+=(--resume) ;;
        *)      echo "${action:-error: no decision}"; failed_jobs+=("$name"); continue ;;
    esac
    echo "$action"
    if [ "$flag" = "--final" ]; then   # decide() has already required ALLOW_FINAL=1
        DOCCGEN_ALLOW_FINAL=1 "${command[@]}" --final < /dev/null
    else
        "${command[@]}" < /dev/null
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
done 3<<< "$jobs_list"

[ ${#failed_jobs[@]} -eq 0 ]
