#!/usr/bin/env bash
# Install the idle guard outside the repository and run it every 5 minutes (systemd timer).
#   bash vm/install_idle_stop.sh          # as your own user, not with sudo
# idle_stop.sh and the settings it needs are copied to /opt/doccgen-guard/, owned by root, so that
# checking out another branch cannot remove or change the guard. Run this again to update it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GUARD_DIR="${GUARD_DIR:-/opt/doccgen-guard}"     # the two overrides are for the tests
UNIT_DIR="${UNIT_DIR:-/etc/systemd/system}"
ENV_FILE="${VM_ENV:-$ROOT/vm/vm.env}"
fail() { echo "NOT INSTALLED: $*" >&2; exit 1; }

[ "$(id -u)" != 0 ] || fail "run it as your own user; it calls sudo itself"
[ -r "$ENV_FILE" ] || fail "cannot read $ENV_FILE"

staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
tr -d '\r' < "$ROOT/vm/idle_stop.sh" > "$staging/idle_stop.sh"
(
    unset BUCKET IDLE_MINUTES MAX_UPTIME_HOURS
    set +u
    source <(tr -d '\r' < "$ENV_FILE") > /dev/null
    [ -n "${BUCKET:-}" ] || exit 1
    printf 'DOCCGEN_REPO=%q\n' "$ROOT"
    for name in BUCKET IDLE_MINUTES MAX_UPTIME_HOURS; do
        if [ -n "${!name:-}" ]; then printf '%s=%q\n' "$name" "${!name}"; fi
    done
) > "$staging/guard.env" || fail "BUCKET is not set in $ENV_FILE"

hash="$(cat "$staging/idle_stop.sh" "$staging/guard.env" | sha256sum | cut -c1-12)"
commit="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
printf 'version %s\ncommit %s\ninstalled %s\n' "$hash" "$commit" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$staging/VERSION"

sudo install -d -o root -g root -m 755 "$GUARD_DIR"
sudo install -o root -g root -m 755 "$staging/idle_stop.sh" "$GUARD_DIR/idle_stop.sh"
sudo install -o root -g root -m 644 "$staging/guard.env" "$GUARD_DIR/guard.env"
sudo install -o root -g root -m 644 "$staging/VERSION" "$GUARD_DIR/VERSION"

sudo tee "$UNIT_DIR/doccgen-idle.service" > /dev/null <<UNIT
[Unit]
Description=Shut the VM down when DocCGen is idle

[Service]
Type=oneshot
User=$(id -un)
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin
ExecStart=/usr/bin/env bash "$GUARD_DIR/idle_stop.sh"
UNIT
sudo tee "$UNIT_DIR/doccgen-idle.timer" > /dev/null <<UNIT
[Unit]
Description=Check for DocCGen idleness every 5 minutes

[Timer]
OnBootSec=5min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now doccgen-idle.timer
echo "installed idle guard version $hash (from commit $commit) in $GUARD_DIR"
cat "$GUARD_DIR/guard.env"
sha256sum "$GUARD_DIR/idle_stop.sh" "$GUARD_DIR/guard.env"
echo "Log: journalctl -u doccgen-idle   Pause: sudo systemctl stop doccgen-idle.timer"
