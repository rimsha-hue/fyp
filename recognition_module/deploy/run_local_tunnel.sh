#!/usr/bin/env bash
# Free hosting for development and the FYP demo: the server runs on THIS computer (production mode, token
# required) and a Cloudflare quick tunnel gives it a public HTTPS / WSS address. No account, no card.
#
#   bash deploy/run_local_tunnel.sh          (from recognition_module/; Ctrl+C stops server and tunnel)
#
# First run creates .env.local (git-ignored) with a random API key. The public address changes every time
# the tunnel starts; it is printed and written to workdir/tunnel_url.txt. The computer must stay on and online
# (the script keeps it from idle-sleeping while running). Needs: cloudflared (brew install cloudflared).
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP"
ENV_FILE="$APP/.env.local"
PORT="${PORT:-8000}"
mkdir -p workdir

command -v cloudflared >/dev/null || { echo "cloudflared missing: brew install cloudflared"; exit 1; }
[ -x .venv/bin/python ] || { echo "no .venv: see docs/SETUP.md"; exit 1; }
.venv/bin/python scripts/download_models.py --verify-only >/dev/null || { echo "model files missing: python scripts/download_models.py"; exit 1; }
.venv/bin/python -c "import jwt" 2>/dev/null || .venv/bin/pip install -q "PyJWT[crypto]==2.10.1"
if lsof -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $PORT is in use (another server running?). Stop it or run with PORT=8010"; exit 1
fi

if [ ! -f "$ENV_FILE" ]; then
    CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 4)
    W=$(( CORES > 3 ? CORES - 2 : 2 )); [ "$W" -gt 6 ] && W=6
    S=$(( W / 2 > 0 ? W / 2 : 1 ))
    umask 077
    cat > "$ENV_FILE" <<EOF
# Local production settings for deploy/run_local_tunnel.sh (git-ignored; never share or commit).
# Same variables as deploy/coach.env.example.
COACH_ENV=production
COACH_API_KEYS=$(openssl rand -hex 24)
SUPABASE_URL=
SUPABASE_JWT_SECRET=
COACH_POSE_WORKERS=$W
COACH_MAX_STREAMS=$S
# /ws/demo (token required) is the only socket with the R3b rep counter today
COACH_EXPOSE_DEMO_WS=1
COACH_REPS_R3B=1
EOF
    echo "created $ENV_FILE with a new API key"
fi
set -a; . "$ENV_FILE"; set +a

SERVER_LOG=workdir/server.log
TUNNEL_LOG=workdir/tunnel.log
PIDS=""
cleanup() {
    trap - INT TERM EXIT
    echo; echo "stopping server and tunnel"
    for p in $PIDS; do kill "$p" 2>/dev/null || true; done
    rm -f workdir/tunnel_url.txt
}
trap cleanup INT TERM EXIT

echo "starting server on 127.0.0.1:$PORT (log: $SERVER_LOG)"
.venv/bin/python -m uvicorn demo_app.backend.app:app --host 127.0.0.1 --port "$PORT" --no-access-log \
    --ws-ping-interval 20 --ws-ping-timeout 20 >"$SERVER_LOG" 2>&1 &
PIDS="$PIDS $!"
for _ in $(seq 1 90); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null || { echo "server did not start:"; tail -30 "$SERVER_LOG"; exit 1; }

# Quick tunnels have no uptime guarantee: the request can time out, and a new name can take minutes to
# appear in DNS (or never). Retry, and only report ready once the name resolves publicly. DNS is checked over
# HTTPS at Cloudflare so this computer does not cache a "not found" for the new name.
resolves() {
    curl -s --max-time 10 -H 'accept: application/dns-json' \
        "https://cloudflare-dns.com/dns-query?name=$1&type=A" | grep -q '"Status":0'
}
URL=""
for attempt in 1 2 3; do
    echo "starting Cloudflare tunnel, attempt $attempt (log: $TUNNEL_LOG)"
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$TUNNEL_LOG" 2>&1 &
    TPID=$!
    URL=""
    for _ in $(seq 1 60); do
        URL=$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | grep -v '//api\.' | head -1 || true)
        [ -n "$URL" ] && break
        kill -0 "$TPID" 2>/dev/null || break
        sleep 1
    done
    if [ -n "$URL" ]; then
        echo "tunnel $URL created; waiting for its DNS name (up to 3 min)"
        for _ in $(seq 1 36); do resolves "${URL#https://}" && break; sleep 5; done
        if resolves "${URL#https://}"; then
            for _ in $(seq 1 15); do curl -sf --max-time 10 "$URL/healthz" >/dev/null && break; sleep 2; done
            curl -sf --max-time 10 "$URL/healthz" >/dev/null && break
        fi
        echo "not reachable"
    else
        echo "tunnel request failed: $(grep -E 'ERR|failed' "$TUNNEL_LOG" | tail -1)"
    fi
    kill "$TPID" 2>/dev/null || true; wait "$TPID" 2>/dev/null || true
    URL=""; sleep 5
done
[ -n "$URL" ] || { echo "Cloudflare quick tunnel unavailable right now; try again in a few minutes"; exit 1; }
PIDS="$PIDS $TPID"
echo "$URL" > workdir/tunnel_url.txt

HOST=${URL#https://}
cat <<EOF

Public and running (this address changes every time the tunnel restarts):
  Live stream (app):   wss://$HOST/ws
  Demo socket + reps:  wss://$HOST/ws/demo?reps=r3b
  Video upload:        $URL/api/recognize
  Health (no token):   $URL/healthz
  Token:               COACH_API_KEYS in $ENV_FILE  (header "Authorization: Bearer <key>" or ?token=<key>)
Test:  .venv/bin/python scripts/ws_client.py --url wss://$HOST/ws --token <key> --video clip.mp4
Ctrl+C to stop.
EOF

# keep the Mac from idle-sleeping while this runs (macOS only)
if command -v caffeinate >/dev/null; then caffeinate -i -w $$ & PIDS="$PIDS $!"; fi
while :; do
    for p in $PIDS; do
        kill -0 "$p" 2>/dev/null || { echo "a process exited; see $SERVER_LOG and $TUNNEL_LOG"; exit 1; }
    done
    sleep 5
done
