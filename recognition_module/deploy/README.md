# Deploying the recognition server (AWS EC2)

The server (`demo_app/backend/app.py`) runs on one Ubuntu x86_64 machine behind Caddy, which provides HTTPS.
The mobile app connects over **WSS** for live recognition and **HTTPS** for video uploads.

```
React Native app ──wss://<domain>/ws────────────▶ Caddy :443 (HTTPS, automatic certificate)
                 ──https://<domain>/api/recognize ▶        │
                                                           ▼
                                   uvicorn 127.0.0.1:8000 (MediaPipe + B1 models, CPU)
```

| Endpoint | Token | What |
|---|---|---|
| `GET /healthz` | no | `{"status":"ok","model_version",...}` for uptime checks |
| `WSS /ws` | yes | live stream: the app contract, `docs/RECOGNITION_API.md` section 7 |
| `POST /api/recognize` | yes | a whole video, or skeleton frames: section 7 of the same doc |
| `WSS /ws/demo` | yes | only with `COACH_EXPOSE_DEMO_WS=1`: the demo protocol, the only socket with the R3b rep counter today (`docs/UI_HANDOFF_for_Ali.md`) |
| `GET /api/curl_report/{name}` | yes | with `COACH_EXPOSE_DEMO_WS=1` and `COACH_FORM=1`: HTML set form report saved at stop (`summary.curl.html`) |
| `GET /api/run_log/{name}` | yes | with `COACH_EXPOSE_DEMO_WS=1`: run log download when `log: true` on start |

In production (`COACH_ENV=production`) every other path, including the demo pages, returns 404.

WebSocket `/ws/demo` also sends `type: "curl"` live updates and puts the final snapshot on `summary.curl` when `COACH_FORM=1` (curl, squat, push-up).

## Files

| File | Purpose |
|---|---|
| `setup_vm.sh` | one-shot, re-runnable install: packages, Python 3.11, models, config, service, HTTPS |
| `update.sh` | pull the branch, refresh packages and models, restart |
| `coach.env.example` | settings template (it becomes `/etc/coach-vision/coach.env`) |
| `coach-vision.service` | systemd unit (installed by `setup_vm.sh`) |
| `Caddyfile` | HTTPS reverse proxy (installed by `setup_vm.sh`) |
| `requirements-server.txt` | Linux CPU package set (tested on Ubuntu 24.04 x86_64, Python 3.11) |
| `run_local_tunnel.sh` | no server: run it on your own computer behind a free Cloudflare quick tunnel (development only, unreliable) |
| `../scripts/ws_client.py` | streams a video to `/ws` the way the phone does, to test a deployment |
| `../demo_app/backend/deploy_guard.py` | token check, production route list, stream limit |

## 1. Create the EC2 instance (AWS console)

1. **EC2 → Launch instance.**
2. **AMI:** Ubuntu Server 24.04 LTS, architecture **64-bit (x86)**.
   *Not ARM/Graviton*: MediaPipe 0.10.35 has no Linux ARM build, and `setup_vm.sh` refuses to run on ARM.
3. **Instance type** (sizing: MediaPipe heavy is about 11 frames/s per core, and one live user needs 15):

   | Type | vCPU / RAM | Live users at once (estimate) |
   |---|---|---|
   | `c7i.large`, `m7i-flex.large` (free tier) | 2 / 4-8 GB | 1, borderline |
   | **`c7i.xlarge`** | 4 / 8 GB | 1, comfortably (**start here**) |
   | `c7i.2xlarge` | 8 / 16 GB | about 3 |

   Free-tier micro instances (1 GB RAM) are too small. Measure with `ws_client.py` (step 5) before choosing a size.
4. **Key pair:** create one and download the `.pem` file.
5. **Network settings → Security group:**
   - SSH, port 22: **My IP** only
   - HTTP, port 80: anywhere (needed for the HTTPS certificate)
   - HTTPS, port 443: anywhere
6. **Storage:** 30 GB gp3.
7. Launch. Then **EC2 → Elastic IPs → Allocate → Associate** it with the instance, so the address (and the
   domain) survives stop/start.

**Domain:** either point a DNS **A record** (e.g. `coach.yourdomain.com`) at the Elastic IP, or use no domain.
Without one, the script uses `<elastic-ip-with-dashes>.sslip.io` (e.g. `3-110-20-5.sslip.io`), which resolves
to the IP and gets a real certificate.

AWS CLI equivalent (fill in the IDs; region e.g. `ap-south-1`, Mumbai):

```bash
aws ec2 create-security-group --group-name coach-vision --description "Coach Vision"
aws ec2 authorize-security-group-ingress --group-name coach-vision --protocol tcp --port 22  --cidr <your-ip>/32
aws ec2 authorize-security-group-ingress --group-name coach-vision --protocol tcp --port 80  --cidr 0.0.0.0/0
aws ec2 authorize-security-group-ingress --group-name coach-vision --protocol tcp --port 443 --cidr 0.0.0.0/0
aws ec2 run-instances --image-id <ubuntu-24.04-x86_64-ami> --instance-type c7i.xlarge --key-name <key> \
    --security-groups coach-vision --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3}'
aws ec2 allocate-address && aws ec2 associate-address --instance-id <i-...> --allocation-id <eipalloc-...>
```

## 2. Put the code on the server

```bash
chmod 400 coach-key.pem
ssh -i coach-key.pem ubuntu@<elastic-ip>
```

The repository is private. Use a GitHub token with read access to it (classic token with `repo` scope, from an
account that can read `rimsha-hue/fyp`). The token is used for the clone and the model download and is not
saved on the server:

```bash
read -rs GITHUB_TOKEN && export GITHUB_TOKEN          # paste the token, Enter (not shown, not in history)
sudo git -c "http.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" \
  clone -b production-deployed https://github.com/rimsha-hue/fyp.git /opt/coach-vision
# (git -c ... clone uses the token once; "git clone -c" would save it in the repo's config)
```

Clone into `/opt`: the service is not allowed to read home folders.

## 3. Install and start

```bash
sudo GITHUB_TOKEN="$GITHUB_TOKEN" bash /opt/coach-vision/recognition_module/deploy/setup_vm.sh
# with your own domain:
sudo GITHUB_TOKEN="$GITHUB_TOKEN" COACH_DOMAIN=coach.yourdomain.com bash /opt/coach-vision/recognition_module/deploy/setup_vm.sh
```

It takes about 5 to 10 minutes. On the first run it **prints a new API key once**; keep it. At the end it prints
the public addresses and checks `https://<domain>/healthz`.

No GitHub token on the server? Copy the three model files from a computer that has them, then run the script
without `GITHUB_TOKEN`:

```bash
scp -i coach-key.pem results/final_b1/final_b1_s*_last.pt models/pose_landmarker_heavy.task ubuntu@<ip>:/tmp/
# on the server:
sudo mv /tmp/final_b1_s*_last.pt /opt/coach-vision/recognition_module/results/final_b1/
sudo mv /tmp/pose_landmarker_heavy.task /opt/coach-vision/recognition_module/models/
```

(`setup_vm.sh` checks every file's SHA-256 either way.)

## 4. Settings: `/etc/coach-vision/coach.env`

```bash
sudo nano /etc/coach-vision/coach.env && sudo systemctl restart coach-vision
```

| Variable | Meaning |
|---|---|
| `COACH_API_KEYS` | static keys, comma-separated (testing, server-to-server). Created by the setup script |
| `SUPABASE_URL` | `https://<project>.supabase.co`: accept the app users' Supabase access tokens (JWT signing keys, RS256/ES256) |
| `SUPABASE_JWT_SECRET` | older Supabase projects (legacy HS256 secret) instead of `SUPABASE_URL` |
| `COACH_POSE_WORKERS` | MediaPipe instances shared by all connections. Set by the script to vCPUs - 2 (2 on a 2-vCPU instance) |
| `COACH_MAX_STREAMS` | live streams at once; more get HTTP 503 |
| `COACH_MAX_IN_FLIGHT` | frames a phone may have waiting for a reply (default in the template: 8). Frames/s = in-flight / (round trip + ~0.1 s), so a distant region needs more. The app must use the same number |
| `COACH_EXPOSE_DEMO_WS`, `COACH_REPS_R3B` | `1` and `1`: also serve `/ws/demo?reps=r3b` (rep counting) |
| `COACH_DOMAIN` | host name for HTTPS. After changing it, rerun `setup_vm.sh` (it rewrites the Caddy config) |

A request passes when **any** configured check accepts its token: an API key, or a valid, unexpired Supabase user
token (`aud` = `authenticated`).

## 5. Check it from your computer

```bash
curl https://<domain>/healthz
python scripts/ws_client.py --url wss://<domain>/ws --token <api-key> --video some_exercise.mp4 --in-flight 8
python scripts/ws_client.py --url wss://<domain>/ws --token <api-key> --video some_exercise.mp4 --in-flight 8 --fast --quiet
```

The last line prints frames per second. With **one** stream it should be well above 15. Run 2 or 3 at once to
find the real `COACH_MAX_STREAMS` for your instance size.

## 6. Day to day

| Task | Command |
|---|---|
| logs | `journalctl -u coach-vision -f` (HTTPS: `journalctl -u caddy -f`) |
| restart | `sudo systemctl restart coach-vision` |
| update code | `sudo GITHUB_TOKEN=... bash /opt/coach-vision/recognition_module/deploy/update.sh` |
| status | `systemctl status coach-vision caddy` |
| save money | stop the instance in the EC2 console when nobody uses it (the Elastic IP keeps the address; AWS bills public IPv4 addresses by the hour, also while stopped) |

## 7. Connecting the React Native app

Full message reference: `docs/RECOGNITION_API.md` sections 3 to 7.

**Live (`/ws`).** Send camera frames as JPEG (about 640x360, quality 70, at least 15 frames/s), each prefixed
with its capture time. Do not compute landmarks on the phone: the server must run the same MediaPipe model the
classifier was trained with.

```ts
const ws = new WebSocket(`wss://${HOST}/ws`, undefined, {
  headers: { Authorization: `Bearer ${session.access_token}` },   // Supabase token, or an API key
});
ws.binaryType = 'arraybuffer';

const MAX_IN_FLIGHT = 8;                // = the server's COACH_MAX_IN_FLIGHT
let inFlight = 0;                       // frames sent and not answered yet
function sendFrame(captureTimeSec: number, jpeg: Uint8Array) {
  if (ws.readyState !== WebSocket.OPEN || inFlight >= MAX_IN_FLIGHT) return;   // drop, never queue
  const buf = new Uint8Array(8 + jpeg.length);
  new DataView(buf.buffer).setFloat64(0, captureTimeSec, true);   // little-endian float64
  buf.set(jpeg, 8);
  ws.send(buf.buffer);
  inFlight++;
}

ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  switch (m.type) {
    case 'frame':       inFlight = Math.max(0, inFlight - 1); /* m.img / m.vis: skeleton to draw */ break;
    case 'recognition': /* m.status: warming | ok | uncertain | not_moving | no_body;
                           show m.voted_label + m.voted_conf when status === 'ok' */ break;
    case 'set':         /* m.kind open | close, m.label, m.t_start, m.reason */ break;
    case 'summary':     /* after {"type":"end"}: m.sets, m.model_version -> save to Supabase */ break;
    case 'error':       console.warn(m.message); break;
  }
};

// when the user presses Stop:
ws.send(JSON.stringify({ type: 'end' }));
```

- If your WebSocket cannot send headers, use `wss://${HOST}/ws?token=<token>` instead. The server removes the
  token before anything else sees it, and it writes no access log.
- A rejected handshake means: **401** bad or expired token (refresh the Supabase session and reconnect),
  **503** the server is full (`COACH_MAX_STREAMS`), **404** wrong path.
- Camera: `react-native-vision-camera` with a small native frame-processor plugin that resizes and JPEG-encodes
  each frame (`takePhoto` is too slow for 15 frames/s). Needs an Expo dev build, not Expo Go.
- The label lags the movement by 2 to 3 s (2 s window + vote): design the UI for that.

**Video upload (`/api/recognize`).**

```ts
const form = new FormData();
form.append('video', { uri: fileUri, name: 'set.mp4', type: 'video/mp4' } as any);
const res = await fetch(`https://${HOST}/api/recognize?events=false`, {
  method: 'POST', headers: { Authorization: `Bearer ${session.access_token}` }, body: form,
});
const out = await res.json();      // out.sets[]: label, label_conf, t_start, t_end
```

Uploads are limited to 200 MB (Caddy).

**Reps.** `/ws` gives recognition and sets but no rep count. The R3b counter exists only on the demo protocol
`/ws/demo?reps=r3b` (enable with `COACH_EXPOSE_DEMO_WS=1` and `COACH_REPS_R3B=1`; messages in
`docs/UI_HANDOFF_for_Ali.md`), which is marked demo-only. Adding reps to `/ws` is open work.

## Notes and limits

- **Licence:** the model files are CC BY-NC-SA 4.0, research and non-commercial use only.
- **Privacy:** frames are processed in memory and not stored. MediaPipe tries to send anonymous usage logs to
  Google (`docs/LIMITATIONS.md` item 14); check this before real users.
- **Capacity:** all streams share `COACH_POSE_WORKERS`. Too many streams lower everyone's frame rate, and at
  about 5 frames/s recognition degrades ("no body"). Keep `COACH_MAX_STREAMS` conservative.
- **Tested:** the token check, route list and stream limit (`tests/test_deploy_guard.py`); production mode end to
  end on macOS; the package install, start-up and a live `/ws` stream on Ubuntu 24.04 x86_64 (Docker).
  `setup_vm.sh` as a whole (systemd, Caddy, certificate) has not yet run on a real EC2 instance.
