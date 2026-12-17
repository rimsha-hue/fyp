// Coach Vision recognition test page (plain JS). Recognition only: no reps, no
// reference clip. Sends webcam / video-file frames to the same backend as the
// coaching demo (WebSocket /ws/demo) and shows what comes back. Nothing is stored
// on disk; the CSV log is built in the browser only when you press the button.
"use strict";

const $ = (id) => document.getElementById(id);
const pretty = (c) => (c ? c.replace(/_/g, " ").replace(/^./, (s) => s.toUpperCase()) : "");
const now = () => performance.now();
const PALETTE = ["#2ee6c5", "#6f8cff", "#f5b13d", "#ff6b6b", "#b78cff",
                 "#35d07f", "#ff9f5a", "#4cc3ff", "#e86fd0", "#c7d36b"];
const STATUS_TEXT = { ok: "ok", uncertain: "uncertain", not_moving: "not moving",
                      no_body: "no body", warming: "warming up", idle: "idle" };

const S = {
  cfg: null, ws: null, wsLost: false,
  source: "webcam", file: null, fileUrl: null, cam: null,
  running: false, setId: 0, threshold: 0.7,
  pending: new Map(), maxInflight: 2, lastSentT: -1,
  lastFrame: null, lastFrameWall: 0, latency: 0,
  frameT: [], camFrames: [], preds: [], log: [], color: {},
};

const MIN_POSE_FPS = 12;             // below: warning; frames get too far apart for the model ("no body")

const video = $("video"), overlay = $("overlay");
const grab = document.createElement("canvas");

// ------------------------------------------------------------------ setup
async function init() {
  S.cfg = await (await fetch("/api/config")).json();
  const c = S.cfg, m = c.reps_r3b || c.model;      // flag COACH_REPS_R3B: final_b1 + the new rep counter
  $("reps-card").classList.toggle("hidden", !c.reps_r3b);
  S.threshold = c.ui.threshold; S.maxInflight = c.stream.max_in_flight;
  $("thr").value = S.threshold; setThr();
  $("vote-n").textContent = c.stream.vote_size;
  c.classes.forEach((k, i) => (S.color[k] = PALETTE[i % PALETTE.length]));
  $("legend").innerHTML = c.classes.map((k) =>
    `<span><i class="sw" style="background:${S.color[k]}"></i>${pretty(k)}</span>`).join("") +
    `<span><i class="sw" style="background:#5b6a86"></i>not moving / no body</span>`;
  $("model-badge").textContent = `EfficientGCN-B0 · ${m.rule} · ${m.device}`;
  $("st-dev").textContent = m.device;
  $("foot").innerHTML =
    `Model: ${m.run_dir}/${m.checkpoints.join(" + ")} (${m.all_dev ? "trained on all dev clips" : "fold " + m.fold}), ` +
    `${m.window_frames}-frame windows at ${m.fps} fps, a prediction every ${c.stream.predict_every_s} s, ` +
    `label = majority of the last ${c.stream.vote_size}. Pose: MediaPipe ${c.pose.model} (training settings), pose[0].<br>` +
    `"Not moving" is a rule on joint speed (&lt; ${c.stream.not_moving.threshold} torso/s), not the model. ` +
    `"Uncertain" = voted confidence below the threshold.`;
  bindUI();
  connect();
  await useWebcam();
  renderPred(null);
  requestAnimationFrame(loop);
}

function bindUI() {
  for (const b of $("source-toggle").children) b.onclick = () => {
    if (S.running) stop();
    if (b.dataset.v === "file") $("file-input").click(); else useWebcam();
  };
  $("file-input").onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    S.file = f;
    $("file-name").textContent = f.name;
    useFile();
  };
  $("start-btn").onclick = start;
  $("stop-btn").onclick = stop;
  $("thr").oninput = (e) => { S.threshold = parseFloat(e.target.value); setThr(); send({ type: "threshold", value: S.threshold }); };
  $("speed").onchange = (e) => (video.playbackRate = parseFloat(e.target.value));
  $("csv-btn").onclick = downloadCsv;
  $("trace-btn").onclick = () => send({ type: "trace" });      // answer: onMessage "trace"
  video.addEventListener("ended", () => {
    if (S.source !== "file" || !S.running) return;
    if ($("loop").checked) { beginSet(); video.currentTime = 0; video.play().catch(() => {}); }
    else stop();
  });
}

function setThr() {
  $("thr-val").textContent = S.threshold.toFixed(2);
  $("conf-thr").style.left = (100 * S.threshold) + "%";
}

function showFileControls(on) { document.querySelectorAll(".file-only").forEach((el) => el.classList.toggle("hidden", !on)); }

async function useWebcam() {
  S.source = "webcam"; showFileControls(false);
  for (const x of $("source-toggle").children) x.classList.toggle("on", x.dataset.v === "webcam");
  if (!S.cam) {
    try {
      S.cam = await navigator.mediaDevices.getUserMedia(
        { video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false });
    } catch (e) {
      $("error").textContent = "Camera not available: " + e.message + ". You can still test a video file.";
      $("src-tag").textContent = "no camera";
      return;
    }
  }
  $("error").textContent = "";
  video.removeAttribute("src"); video.srcObject = S.cam; video.loop = false;
  video.classList.add("mirror");
  video.playbackRate = 1;
  $("src-tag").textContent = "Webcam (shown mirrored)";
  $("stage-empty").classList.add("hidden");
  video.play().catch(() => {});
}

function useFile() {
  S.source = "file"; showFileControls(true);
  for (const x of $("source-toggle").children) x.classList.toggle("on", x.dataset.v === "file");
  if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
  S.fileUrl = URL.createObjectURL(S.file);          // stays in the browser
  video.srcObject = null; video.src = S.fileUrl; video.loop = false;
  video.classList.remove("mirror");
  video.playbackRate = parseFloat($("speed").value);
  $("src-tag").textContent = "Video file: " + S.file.name;
  $("stage-empty").classList.add("hidden");
  video.pause(); video.currentTime = 0;
}

// ------------------------------------------------------------- socket
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws/demo${S.cfg.reps_r3b ? "?reps=r3b&trace=1" : ""}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  ws.onopen = () => {
    if (S.wsLost && S.running) { beginSet(); $("error").textContent = "Connection lost, run restarted."; }
    S.wsLost = false;
  };
  ws.onclose = () => { S.pending.clear(); S.wsLost = true; $("trace-btn").disabled = true; setTimeout(connect, 1000); };
  S.ws = ws;
}
function send(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }

// ------------------------------------------------------------- run control
function start() {
  if (S.source === "file" && !S.file) { $("error").textContent = "Choose a video file first."; return; }
  if (S.source === "webcam" && !S.cam) { $("error").textContent = "No camera available."; return; }
  $("error").textContent = "";
  S.preds = []; S.log = []; $("timeline").innerHTML = "";
  $("summary").textContent = "Running…"; $("summary").classList.add("muted");
  $("csv-btn").disabled = true; $("trace-btn").disabled = true;
  S.running = true;
  $("start-btn").disabled = true; $("stop-btn").disabled = false;
  $("live-dot").classList.remove("hidden");
  beginSet();
  if (S.source === "file") { video.currentTime = 0; video.playbackRate = parseFloat($("speed").value); video.play().catch(() => {}); }
}

// a new server-side set (fresh buffer + votes); also used when a video loops,
// because its timestamps go back to 0
function beginSet() {
  S.setId += 1; S.pending.clear(); S.lastSentT = -1; S.lastFrame = null;
  send({ type: "start", mode: "auto", target: null, source: S.source === "file" ? "upload" : "webcam",
         threshold: S.threshold, set_id: S.setId });
  send({ type: "go" });             // no countdown on the test page
  renderPred({ status: "warming" });
  S.frameT = []; $("fps-warn").classList.add("hidden");
  $("reps-new").textContent = "0"; $("reps-old").textContent = "0";
  $("reps-note").textContent = "New count so far; 0 or 1 is re-checked with the joint angle at Stop.";
}

// final counts of a run (flag COACH_REPS_R3B only)
function showReps(m) {
  const n = m.reps_new;
  $("reps-new").textContent = n.count; $("reps-old").textContent = m.reps;
  $("reps-note").textContent = "Final. New: " +
    (n.fallback === null ? `method A, ${n.sets} set(s) found.`
      : `method A found ${n.count_a}, joint-angle fallback found ${n.fallback}.`) +
    ` Old: ${m.exercise ? pretty(m.exercise) : "no exercise recognised"}.`;
}

function stop() {
  if (!S.running) return;
  S.running = false;
  $("start-btn").disabled = false; $("stop-btn").disabled = true;
  $("live-dot").classList.add("hidden");
  if (S.source === "file") video.pause();
  send({ type: "stop" });
  showSummary();
}

function pumpFrame() {
  const ws = S.ws;
  if (!S.running || !ws || ws.readyState !== 1) return;
  const t0 = now();
  for (const [t, sent] of S.pending) if (t0 - sent > 2000) S.pending.delete(t);   // lost frames
  if (S.pending.size >= S.maxInflight || video.readyState < 2) return;
  let t;
  if (S.source === "file") {
    if (video.paused) return;
    t = video.currentTime;                 // video time: correct motion speed at any playback rate
    if (t <= S.lastSentT) return;
  } else t = t0 / 1000;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  const sc = Math.min(1, 960 / vw);
  grab.width = Math.round(vw * sc); grab.height = Math.round(vh * sc);
  grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);   // unmirrored
  S.lastSentT = t; S.pending.set(t, t0);
  const sid = S.setId;
  grab.toBlob(async (blob) => {
    if (!blob) { S.pending.delete(t); return; }
    const jpg = new Uint8Array(await blob.arrayBuffer());
    const buf = new Uint8Array(12 + jpg.length);
    const dv = new DataView(buf.buffer);
    dv.setFloat64(0, t, true); dv.setUint32(8, sid, true);
    buf.set(jpg, 12);
    if (ws.readyState === 1) ws.send(buf); else S.pending.delete(t);
  }, "image/jpeg", 0.85);
}

function onMessage(m) {
  const current = m.set_id === undefined || m.set_id === S.setId;
  if (m.type === "frame") {
    if (S.pending.has(m.t)) { S.latency = now() - S.pending.get(m.t); S.pending.delete(m.t); }
    if (!current) return;
    S.lastFrame = m; S.lastFrameWall = now();
    if (S.running) showPoseFps(m.t);
    $("st-lat").textContent = S.latency.toFixed(0);
    if (S.running) $("reps-old").textContent = m.reps;
  } else if (m.type === "reps_new") {
    if (current && S.running) $("reps-new").textContent = m.count;
  } else if (m.type === "summary") {
    if (current && m.reps_new) { showReps(m); $("trace-btn").disabled = false; }
  } else if (m.type === "trace") {
    saveFile(JSON.stringify(m.trace), "application/json", `rep_trace_${runName()}_${m.trace.new.count}reps.json`);
  } else if (m.type === "pred") {
    if (current && S.running) onPred(m.pred, m.t);
  } else if (m.type === "error") {
    if (m.t !== undefined) S.pending.delete(m.t);
    $("error").textContent = m.message;
  }
  // the recognition summary is built by the page from the log; the server's is used for the rep counts only
}

// frames processed per second of video time over the last 3 s of THIS run (the server's pose_fps also averages over
// the pause between two runs); judged after the first 2 s
function showPoseFps(t) {
  const f = S.frameT;
  f.push(t); f.sort((a, b) => a - b);                    // two pose workers: frames can arrive out of order
  while (f[f.length - 1] - f[0] > 3) f.shift();
  const span = f[f.length - 1] - f[0];
  if (span <= 0) return;
  const fps = (f.length - 1) / span;
  $("st-pose").textContent = fps.toFixed(0);
  if (span < 2) return;
  const low = fps < MIN_POSE_FPS;
  $("fps-warn").classList.toggle("hidden", !low);
  if (low) $("fps-warn").textContent = `Pose is slow: ${fps.toFixed(1)} fps (needs ${MIN_POSE_FPS} or more). ` +
    "Recognition and reps are less reliable. Plug in the charger and close other tabs and apps.";
}

// ------------------------------------------------------------- predictions
function statusOf(p) {
  if (!p) return "idle";
  if (p.status === "ok") return p.not_sure ? "uncertain" : "ok";
  return p.status;                       // warming | not_moving | no_body
}

function onPred(p, t) {
  renderPred(p);
  const st = statusOf(p);
  if (st === "warming") return;
  S.preds.push(st);
  S.log.push({ t: t.toFixed(3), status: st, label: p.label || "", conf: p.conf ? p.conf.toFixed(4) : "",
               raw: p.raw || "", raw_p: p.raw_p ? p.raw_p.toFixed(4) : "",
               top3: (p.top3 || []).map((r) => `${r.label}:${r.p.toFixed(3)}`).join(" "),
               model_ms: p.model_ms ?? "", speed: p.speed != null ? p.speed.toFixed(3) : "" });
  const span = document.createElement("span");
  span.style.background = p.status === "ok" ? S.color[p.label] : "#5b6a86";
  if (st === "uncertain") span.style.opacity = "0.4";
  span.title = `${t.toFixed(1)} s · ${STATUS_TEXT[st]}${p.label ? " · " + pretty(p.label) + " " + Math.round(100 * p.conf) + "%" : ""}`;
  const tl = $("timeline");
  tl.appendChild(span);
  while (tl.children.length > 48) tl.removeChild(tl.firstChild);
}

function bar(r, i, small) {
  return `<div class="row${i === 0 && !small ? " first" : ""}"><span class="lab"><i class="sw" style="background:${S.color[r.label]}"></i>${pretty(r.label)}</span>` +
    `<span class="track"><span class="fill" style="width:${(100 * r.p).toFixed(1)}%;background:${S.color[r.label]}"></span>` +
    `<span class="thr" style="left:${100 * S.threshold}%"></span></span>` +
    `<span class="val">${(100 * r.p).toFixed(0)}%</span></div>`;
}

function renderPred(p) {
  const st = statusOf(p);
  const pill = $("status");
  pill.className = "pill s-" + st; pill.textContent = STATUS_TEXT[st];
  const lab = $("label"), conf = $("conf");
  $("st-motion").textContent = p && p.speed != null ? p.speed.toFixed(2) : "-";
  if (p && p.model_ms) $("st-model").textContent = p.model_ms.toFixed(1);
  if (!p || p.status !== "ok") {
    lab.textContent = st === "idle" ? "-" : st === "warming" ? "Collecting 2 s of movement…"
      : st === "not_moving" ? "Not moving" : "No body in view";
    lab.classList.add("muted");
    conf.textContent = st === "not_moving" && p.speed != null
      ? `rule, not the model: speed ${p.speed.toFixed(2)} < ${S.cfg.stream.not_moving.threshold}` : "";
    $("conf-fill").style.width = "0%";
    $("top3").innerHTML = ""; $("all").innerHTML = "";
    return;
  }
  lab.textContent = pretty(p.label);
  lab.classList.toggle("muted", !!p.not_sure);
  conf.textContent = `${(100 * p.conf).toFixed(0)}% confidence` +
    (p.not_sure ? " · below threshold" : p.stable ? "" : " · settling");
  $("conf-fill").style.width = (100 * p.conf).toFixed(1) + "%";
  $("conf-fill").style.background = p.not_sure ? "var(--amber)" : S.color[p.label];
  $("top3").innerHTML = p.top3.map((r, i) => bar(r, i)).join("");
  if (p.probs) $("all").innerHTML = [...p.probs].sort((a, b) => b.p - a.p).map((r, i) => bar(r, i, true)).join("");
}

// ------------------------------------------------------------- summary + log
function showSummary() {
  const el = $("summary");
  const n = S.log.length;
  if (!n) { el.textContent = "No predictions yet (a run needs at least 2 s of video)."; return; }
  const cnt = {}, stc = {};
  for (const r of S.log) {
    stc[r.status] = (stc[r.status] || 0) + 1;
    if (r.status === "ok") cnt[r.label] = (cnt[r.label] || 0) + 1;
  }
  const best = Object.entries(cnt).sort((a, b) => b[1] - a[1])[0];
  const pct = (k) => ((100 * (stc[k] || 0)) / n).toFixed(0) + "%";
  const ms = S.log.map((r) => parseFloat(r.model_ms)).filter((x) => x > 0);
  const avgMs = ms.length ? (ms.reduce((a, b) => a + b, 0) / ms.length).toFixed(1) : "-";
  el.classList.remove("muted");
  el.innerHTML =
    `Most frequent label: <b>${best ? pretty(best[0]) : "none"}</b>` +
    (best ? ` (${((100 * best[1]) / n).toFixed(0)}% of ${n} predictions)` : ` (${n} predictions)`) + "<br>" +
    `ok ${pct("ok")} · uncertain ${pct("uncertain")} · not moving ${pct("not_moving")} · no body ${pct("no_body")}<br>` +
    `Model time per prediction: ${avgMs} ms`;
  $("csv-btn").disabled = false;
}

function downloadCsv() {
  const cols = ["t", "status", "label", "conf", "raw", "raw_p", "top3", "model_ms", "speed"];
  const lines = [cols.join(",")].concat(S.log.map((r) => cols.map((c) => `"${String(r[c]).replace(/"/g, '""')}"`).join(",")));
  saveFile(lines.join("\n"), "text/csv", `recognition_log_${runName()}.csv`);
}

const runName = () => (S.source === "file" && S.file ? S.file.name.replace(/\.[^.]+$/, "") : "webcam");

function saveFile(text, type, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ------------------------------------------------------------- render loop
function containVideoMap(cv, vw, vh, mirror) {
  // the video uses object-fit: contain
  const W = cv.width, H = cv.height;
  if (!vw || !vh) return null;
  const s = Math.min(W / vw, H / vh);
  const ox = (W - vw * s) / 2, oy = (H - vh * s) / 2;
  return (x, y) => [ox + (mirror ? 1 - x : x) * vw * s, oy + y * vh * s];
}

function loop() {
  pumpFrame();
  const t = now();
  while (S.camFrames.length && t - S.camFrames[0] > 1000) S.camFrames.shift();
  $("st-cam").textContent = S.camFrames.length;
  CV_DRAW.sizeCanvas(overlay);
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const f = S.lastFrame;
  if ($("show-skel").checked && f && f.pose && t - S.lastFrameWall < 600) {
    const map = containVideoMap(overlay, video.videoWidth, video.videoHeight, S.source === "webcam");
    CV_DRAW.skeleton(ctx, f.pose, map);
  }
  requestAnimationFrame(loop);
}

if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  const tick = () => { S.camFrames.push(now()); video.requestVideoFrameCallback(tick); };
  video.requestVideoFrameCallback(tick);
}

init();
