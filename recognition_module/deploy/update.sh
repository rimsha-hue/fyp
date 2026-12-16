#!/usr/bin/env bash
# Pull the latest code of the deployed branch, refresh packages and models, restart. Run on the VM:
#   sudo bash recognition_module/deploy/update.sh            (GITHUB_TOKEN=... if the model files changed)
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$APP/.." && pwd)"
cd "$REPO"
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    sudo -u coach git -c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" pull --ff-only
else
    sudo -u coach git pull --ff-only
fi
sudo -u coach env PIP_CACHE_DIR=/opt/coach-python/.pip-cache "$APP/.venv/bin/pip" install -q -r "$APP/deploy/requirements-server.txt"
cd "$APP"
sudo -u coach "$APP/.venv/bin/python" scripts/download_models.py --verify-only >/dev/null 2>&1 \
    || sudo -u coach env GITHUB_TOKEN="${GITHUB_TOKEN:?model files changed: rerun with GITHUB_TOKEN=...}" \
       "$APP/.venv/bin/python" scripts/download_models.py
sed "s|@APP@|$APP|g" "$APP/deploy/coach-vision.service" > /etc/systemd/system/coach-vision.service
systemctl daemon-reload
systemctl restart coach-vision
for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8000/healthz && echo && exit 0; sleep 2; done
echo "not up: journalctl -u coach-vision -n 80"; exit 1
