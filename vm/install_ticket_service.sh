#!/usr/bin/env bash
# Install the job-ticket runner outside the repository, to start once per boot.
#   bash vm/install_ticket_service.sh      # as your own user, not with sudo
# ticket_runner.sh and ticket.py are copied to /opt/doccgen-guard/, owned by root. Run again to update.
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
tr -d '\r' < "$ROOT/vm/ticket_runner.sh" > "$staging/ticket_runner.sh"
tr -d '\r' < "$ROOT/vm/ticket.py" > "$staging/ticket.py"
(
    unset BUCKET
    set +u
    source <(tr -d '\r' < "$ENV_FILE") > /dev/null
    [ -n "${BUCKET:-}" ] || exit 1
    printf 'DOCCGEN_REPO=%q\nBUCKET=%q\n' "$ROOT" "$BUCKET"
) > "$staging/ticket.env" || fail "BUCKET is not set in $ENV_FILE"

hash="$(cat "$staging/ticket_runner.sh" "$staging/ticket.py" "$staging/ticket.env" | sha256sum | cut -c1-12)"
commit="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
printf 'version %s\ncommit %s\ninstalled %s\n' "$hash" "$commit" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$staging/TICKET_VERSION"

sudo install -d -o root -g root -m 755 "$GUARD_DIR"
sudo install -o root -g root -m 755 "$staging/ticket_runner.sh" "$GUARD_DIR/ticket_runner.sh"
for name in ticket.py ticket.env TICKET_VERSION; do
    sudo install -o root -g root -m 644 "$staging/$name" "$GUARD_DIR/$name"
done

sudo tee "$UNIT_DIR/doccgen-ticket.service" > /dev/null <<UNIT
[Unit]
Description=Run a pending DocCGen job ticket
Wants=network-online.target
After=network-online.target snapd.seeded.service google-guest-agent.service

[Service]
Type=oneshot
User=$(id -un)
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin
Environment=LANG=C.UTF-8
ExecStart=/usr/bin/env bash "$GUARD_DIR/ticket_runner.sh"
TimeoutStartSec=infinity

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable doccgen-ticket.service   # not started now: it runs at the next boot
echo "installed ticket runner version $hash (from commit $commit) in $GUARD_DIR"
cat "$GUARD_DIR/ticket.env"
sha256sum "$GUARD_DIR/ticket_runner.sh" "$GUARD_DIR/ticket.py"
echo "Log: journalctl -u doccgen-ticket   Turn off: sudo systemctl disable doccgen-ticket.service"
