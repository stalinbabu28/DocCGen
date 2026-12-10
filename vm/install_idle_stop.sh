#!/usr/bin/env bash
# Install idle_stop.sh as a systemd timer that runs every 5 minutes as the current user.
#   bash vm/install_idle_stop.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sudo tee /etc/systemd/system/doccgen-idle.service > /dev/null <<UNIT
[Unit]
Description=Shut the VM down when DocCGen is idle

[Service]
Type=oneshot
User=$(id -un)
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin
ExecStart=/usr/bin/env bash "$ROOT/vm/idle_stop.sh"
UNIT
sudo tee /etc/systemd/system/doccgen-idle.timer > /dev/null <<UNIT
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
echo "installed. Log: journalctl -u doccgen-idle   Pause: sudo systemctl stop doccgen-idle.timer"
