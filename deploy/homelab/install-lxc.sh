#!/usr/bin/env bash
# Provisioning script to run INSIDE a dedicated Debian 12/13 unprivileged LXC on pve
# Recommended Proxmox LXC spec (e.g. CT 118 'redact-ai' on 192.168.1.0/24):
#   cores: 2, memory: 2048, swap: 512, disk: 8G, unprivileged: 1
#   Reverse proxy via CT 105 (Nginx Proxy Manager): redact.home.lan -> http://192.168.1.<IP>:8420
#   (Set client_max_body_size 50M; in NPM custom nginx config for large scanned PDFs)
set -euo pipefail

APP_DIR="/opt/redact-ai"
ENV_DIR="/etc/redact-ai"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "[1/5] Installing system packages (Python 3 + libgl/glib for OpenCV/RapidOCR)..."
apt-get update -qq
apt-get install -y --no-install-recommends \
  python3 python3-venv python3-pip curl ca-certificates libglib2.0-0 libgl1

echo "[2/5] Creating dedicated 'redact' service user..."
if ! id -u redact >/dev/null 2>&1; then
  useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin redact
fi

echo "[3/5] Installing Redact-AI into $APP_DIR..."
mkdir -p "$APP_DIR"
cp -r "$SRC_DIR/pyproject.toml" "$SRC_DIR/README.md" "$SRC_DIR/src" "$APP_DIR/"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install "$APP_DIR"
chown -R redact:redact "$APP_DIR"

echo "[4/5] Preparing $ENV_DIR/redact-ai.env..."
mkdir -p "$ENV_DIR"
if [[ ! -f "$ENV_DIR/redact-ai.env" ]]; then
  cp "$SRC_DIR/deploy/homelab/redact-ai.env.example" "$ENV_DIR/redact-ai.env"
  chmod 640 "$ENV_DIR/redact-ai.env"
  chown root:redact "$ENV_DIR/redact-ai.env"
  echo "  -> Edit $ENV_DIR/redact-ai.env to set REDACT_LLAMA_API_KEY (from CT 106 /etc/llama/abl.key)."
fi

echo "[5/5] Installing systemd unit..."
cp "$SRC_DIR/deploy/homelab/redact-ai.service" /etc/systemd/system/redact-ai.service
systemctl daemon-reload
systemctl enable --now redact-ai.service
systemctl status redact-ai.service --no-pager
