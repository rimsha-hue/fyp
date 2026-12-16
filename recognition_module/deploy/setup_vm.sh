#!/usr/bin/env bash
# One-shot (and re-runnable) setup of the Coach Vision server on an Ubuntu 22.04/24.04 x86_64 server
# (AWS EC2, Google Cloud, Azure, any VPS). Guide: deploy/README.md.
#
#   sudo GITHUB_TOKEN=<token> bash recognition_module/deploy/setup_vm.sh            # domain from coach.env,
#   sudo GITHUB_TOKEN=<token> COACH_DOMAIN=coach.example.com bash .../setup_vm.sh  # or given here
#
# GITHUB_TOKEN is only needed to download the model files from the private repo's Release (skipped when
# they are already in place, e.g. copied with scp). It is not stored anywhere.
# Without a domain, the server's public IP (AWS or Google Cloud metadata, else a public lookup) is used as
# <ip-with-dashes>.sslip.io, which gets a real HTTPS certificate.
# Steps: system packages -> user "coach" -> Python 3.11 venv -> packages -> models -> /etc/coach-vision/coach.env
#        -> systemd service -> Caddy (HTTPS) -> health checks.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
[[ $(uname -m) == x86_64 ]] || { echo "needs an x86_64 server: MediaPipe 0.10.35 has no Linux ARM build (AWS: use c7i/m7i/t3, not Graviton *g types)"; exit 1; }
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # recognition_module/
REPO="$(cd "$APP/.." && pwd)"
[[ $REPO != /home/* && $REPO != /root/* ]] || { echo "clone the repo under /opt (e.g. /opt/coach-vision), not $REPO: the service cannot read home folders"; exit 1; }
ENV_DIR=/etc/coach-vision
ENV_FILE=$ENV_DIR/coach.env
PY_DIR=/opt/coach-python
log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

log "system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git curl ca-certificates gnupg debian-keyring debian-archive-keyring apt-transport-https \
    libgl1 libglib2.0-0 libegl1 libgles2

log "service user 'coach'"
id coach &>/dev/null || useradd --system --home-dir /nonexistent --no-create-home --shell /usr/sbin/nologin coach
chown -R coach:coach "$REPO"
git config --system --add safe.directory "$REPO" 2>/dev/null || true

log "Python 3.11 (uv) + virtualenv"
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh
fi
mkdir -p "$PY_DIR" && chown coach:coach "$PY_DIR"
sudo -u coach env UV_PYTHON_INSTALL_DIR="$PY_DIR" UV_CACHE_DIR="$PY_DIR/.cache" \
    uv python install 3.11
[[ -x "$APP/.venv/bin/python" ]] || sudo -u coach env UV_PYTHON_INSTALL_DIR="$PY_DIR" UV_CACHE_DIR="$PY_DIR/.cache" \
    uv venv --seed --python 3.11 "$APP/.venv"

log "Python packages (CPU torch, MediaPipe, server)"
sudo -u coach env PIP_CACHE_DIR="$PY_DIR/.pip-cache" "$APP/.venv/bin/pip" install -q --upgrade pip
sudo -u coach env PIP_CACHE_DIR="$PY_DIR/.pip-cache" "$APP/.venv/bin/pip" install -q -r "$APP/deploy/requirements-server.txt"

log "model files (SHA-256 checked)"
cd "$APP"
if sudo -u coach "$APP/.venv/bin/python" scripts/download_models.py --verify-only &>/dev/null; then
    echo "already in place and verified"
else
    [[ -n "${GITHUB_TOKEN:-}" ]] || { echo "models missing: rerun with GITHUB_TOKEN=..., or copy results/final_b1/*.pt and models/*.task here"; exit 1; }
    sudo -u coach env GITHUB_TOKEN="$GITHUB_TOKEN" "$APP/.venv/bin/python" scripts/download_models.py
fi

log "configuration $ENV_FILE"
mkdir -p "$ENV_DIR"
if [[ ! -f $ENV_FILE ]]; then
    cp "$APP/deploy/coach.env.example" "$ENV_FILE"
    KEY="$(openssl rand -hex 24)"
    sed -i "s|^COACH_API_KEYS=.*|COACH_API_KEYS=$KEY|" "$ENV_FILE"
    VCPU=$(nproc); W=$(( VCPU > 4 ? VCPU - 2 : (VCPU > 1 ? VCPU : 1) )); S=$(( W / 2 > 0 ? W / 2 : 1 ))   # 2 vCPU -> 2 workers, 1 stream
    sed -i "s|^COACH_POSE_WORKERS=.*|COACH_POSE_WORKERS=$W|; s|^COACH_MAX_STREAMS=.*|COACH_MAX_STREAMS=$S|" "$ENV_FILE"
    echo "created with a new API key (shown once, also in $ENV_FILE):"
    echo "    COACH_API_KEYS=$KEY"
fi
DOMAIN="${COACH_DOMAIN:-$(sed -n 's/^COACH_DOMAIN=//p' "$ENV_FILE")}"
if [[ -z $DOMAIN ]]; then
    IP=""
    TOK=$(curl -sf --max-time 3 -X PUT http://169.254.169.254/latest/api/token \
        -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)                     # AWS (IMDSv2)
    [[ -n $TOK ]] && IP=$(curl -sf --max-time 3 -H "X-aws-ec2-metadata-token: $TOK" \
        http://169.254.169.254/latest/meta-data/public-ipv4 || true)
    [[ -n $IP ]] || IP=$(curl -sf --max-time 3 -H 'Metadata-Flavor: Google' \
        http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip || true)
    [[ -n $IP ]] || IP=$(curl -sf --max-time 5 https://checkip.amazonaws.com | tr -d '[:space:]' || true)
    [[ $IP =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "no COACH_DOMAIN and no public IP found: set COACH_DOMAIN"; exit 1; }
    DOMAIN="${IP//./-}.sslip.io"
    echo "no domain given: using $DOMAIN"
fi
sed -i "s|^COACH_DOMAIN=.*|COACH_DOMAIN=$DOMAIN|" "$ENV_FILE"
chown root:coach "$ENV_FILE" && chmod 640 "$ENV_FILE"

log "systemd service coach-vision"
sed "s|@APP@|$APP|g" "$APP/deploy/coach-vision.service" > /etc/systemd/system/coach-vision.service
systemctl daemon-reload
systemctl enable coach-vision >/dev/null
systemctl restart coach-vision

log "Caddy (HTTPS for $DOMAIN)"
if ! command -v caddy &>/dev/null; then
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -q && apt-get install -y -q caddy
fi
sed "s|@DOMAIN@|$DOMAIN|g" "$APP/deploy/Caddyfile" > /etc/caddy/Caddyfile
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null
systemctl enable caddy >/dev/null
systemctl reload caddy 2>/dev/null || systemctl restart caddy

log "health checks"
for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8000/healthz >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8000/healthz && echo "  <- app (local)" || { echo "app not up: journalctl -u coach-vision -n 80"; exit 1; }
for _ in $(seq 1 30); do curl -sf "https://$DOMAIN/healthz" >/dev/null && break; sleep 3; done
curl -sf "https://$DOMAIN/healthz" && echo "  <- https://$DOMAIN (public)" \
    || echo "HTTPS not answering yet: check DNS / firewall ports 80+443, then: journalctl -u caddy -n 80"

cat <<EOF

Done.
  Live stream (app):   wss://$DOMAIN/ws
  Video upload:        https://$DOMAIN/api/recognize
  Health:              https://$DOMAIN/healthz
  Config:              $ENV_FILE   (after editing: sudo systemctl restart coach-vision)
  Logs:                journalctl -u coach-vision -f
EOF
