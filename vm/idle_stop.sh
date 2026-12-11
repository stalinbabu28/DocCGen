#!/usr/bin/env bash
# Run every 5 minutes. Shuts the VM down when, for IDLE_MINUTES, the GPU has shown 0% utilization
# and no run_queue.sh process has existed, or when the VM has been up for more than MAX_UPTIME_HOURS
# (default 24; 0 = no limit) whatever it is doing. Backs outputs/ up first.
#
# install_idle_stop.sh copies this file to /opt/doccgen-guard/ with a guard.env beside it. That
# copy reads only guard.env, so it works whatever is checked out, or if the repository is gone.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/guard.env" ]; then
    ENV_FILE="$HERE/guard.env"
    ROOT=""
else
    ROOT="$(cd "$HERE/.." && pwd)"
    ENV_FILE="${VM_ENV:-$ROOT/vm/vm.env}"
fi
if [ -f "$ENV_FILE" ]; then
    set -a; source <(tr -d '\r' < "$ENV_FILE"); set +a
fi
ROOT="${ROOT:-${DOCCGEN_REPO:-}}"
export PATH="$PATH:/snap/bin"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
STATE="${IDLE_STATE:-$HOME/.doccgen_idle_state}"
SAMPLES="${IDLE_SAMPLES:-6}"
SAMPLE_SECONDS="${IDLE_SAMPLE_SECONDS:-5}"

MAX_UPTIME_HOURS="${MAX_UPTIME_HOURS:-24}"
if ! [[ "$MAX_UPTIME_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "WARNING: MAX_UPTIME_HOURS='$MAX_UPTIME_HOURS' is not a number; using 24"
    MAX_UPTIME_HOURS=24
fi

busy() { echo "busy: $1"; rm -f "$STATE"; exit 0; }

back_up_and_shut_down() {
    if [ -n "${BUCKET:-}" ] && [ -n "$ROOT" ] && [ -d "$ROOT/outputs" ]; then
        local bucket="${BUCKET#gs://}"
        # Bounded, so that a stuck upload cannot keep the VM running.
        timeout 600 gcloud storage rsync --recursive "$ROOT/outputs" "gs://${bucket%/}/$(hostname)" \
            --exclude='.*queue\.lock$' < /dev/null || echo "WARNING: backup failed; results are still on the VM disk"
    fi
    rm -f "$STATE"
    echo "shutting down: $1"
    sudo -n shutdown -h now
    exit
}

uptime_seconds="$(cut -d' ' -f1 "${UPTIME_FILE:-/proc/uptime}" 2>/dev/null)"
if awk -v up="${uptime_seconds:-0}" -v max="$MAX_UPTIME_HOURS" 'BEGIN { exit !(max > 0 && up > max * 3600) }'; then
    back_up_and_shut_down "up for more than $MAX_UPTIME_HOURS h"
fi

# Match the shell that is running the script, not a tmux server that merely has its name in its arguments.
QUEUE_PROCESS='^([^ ]*/)?bash ([^ ]*/)?run_queue\.sh'
pgrep -f "$QUEUE_PROCESS" > /dev/null && busy "run_queue.sh is running"
for ((i = 0; i < SAMPLES; i++)); do
    used="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" || busy "cannot read the GPU"
    for value in $(echo "$used" | tr -d '\r'); do
        [ "$value" = "0" ] || busy "GPU utilization $value%"
    done
    sleep "$SAMPLE_SECONDS"
done

now="$(date +%s)"
boot="$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)"
saved_boot="" since="" last=""
[ -f "$STATE" ] && read -r saved_boot since last < "$STATE"
# A reboot, or a gap in the checks (timer stopped), starts the count again.
if [ "$saved_boot" != "$boot" ] || [ -z "$last" ] || [ $((now - last)) -gt 900 ]; then
    since="$now"
fi
echo "$boot $since $now" > "$STATE"
idle=$(( (now - since) / 60 ))
echo "idle for $idle of $IDLE_MINUTES minutes"
[ $((now - since)) -ge $((IDLE_MINUTES * 60)) ] || exit 0
back_up_and_shut_down "idle"
