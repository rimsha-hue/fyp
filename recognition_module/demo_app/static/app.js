// Coach Vision demo frontend (plain JS). Sends camera / uploaded-video frames to
// the backend over a WebSocket and draws what comes back. Nothing is stored.
"use strict";

const $ = (id) => document.getElementById(id);
const pretty = (c) => (c ? c.replace(/_/g, " ").replace(/^./, (s) => s.toUpperCase()) : "");
const now = () => performance.now();

const S = {
  cfg: null, ws: null,
  mode: "auto", target: null,        // exercise choice
  source: "webcam", file: null, fileUrl: null, camStream: null,
  phase: "start",                    // start | countdown | live | ending | end
  threshold: 0.7, setSeconds: 60, repTarget: 10,
  pending: new Map(), maxInflight: 2, lastSentT: -1,
  setId: 0, finishTimer: null, wsLost: false,   // setId: sent with 'start' and every frame
  lastFrame: null, lastFrameT: -1, lastPred: null,
  showArc: true, rightPane: "video",
  refClass: null, refSkel: {},
  goWall: 0, finishing: false,
  camFrames: [], latency: 0,
  noBodySince: null, nsCount: 0, mmCount: 0,
  banner: { until: 0, prio: 0, last: {} },
};

const userVideo = $("user-video"), userCanvas = $("user-canvas");
const refVideo = $("ref-video"), refCanvas = $("ref-canvas");
const grab = document.createElement("canvas");

// ------------------------------------------------------------------ setup
async function init() {
  S.cfg = await (await fetch("/api/config")).json();
  const c = S.cfg;
  S.threshold = c.ui.threshold; S.setSeconds = c.ui.set_seconds; S.repTarget = c.ui.rep_target;
  S.maxInflight = c.stream.max_in_flight;
  $("in-seconds").value = S.setSeconds; $("in-reps").value = S.repTarget;
  $("menu-thr").value = S.threshold; setThresholdLabel();
  $("device").textContent = c.model.device;
  $("model-info").innerHTML =
    `Model: EfficientGCN-B0, final A2 (${c.model.checkpoints.join(", ")}; <b>${c.model.rule}</b>). Window ${c.model.window_frames} frames at ${c.model.fps} fps, ` +
    `predictions every ${c.stream.predict_every_s} s, majority of ${c.stream.vote_size}.<br>` +
    `Pose: MediaPipe ${c.pose.model}, ${c.pose.running_mode}, num_poses ${c.pose.num_poses}, pose[0] (training settings).<br>` +
    `Reps are a joint-angle heuristic, not the model.`;
  buildChoices();
  bindUI();
  connect();
  await startCamera();
  requestAnimationFrame(loop);
}

function buildChoices() {
  const grid = $("choice-grid"), sel = $("menu-exercise");
  grid.innerHTML = ""; sel.innerHTML = "";
  const mk = (label, mode, target, cls) => {
    const b = document.createElement("button");
    b.textContent = label; b.dataset.mode = mode; b.dataset.target = target || "";
    if (cls) b.className = cls;
    b.onclick = () => setChoice(mode, target);
    grid.appendChild(b);
    const o = document.createElement("option");
    o.value = target || ""; o.textContent = label; sel.appendChild(o);
  };
  mk("Auto-detect", "auto", null, "auto");
  S.cfg.classes.forEach((c) => mk(pretty(c), "target", c));
  setChoice("auto", null);
}

function setChoice(mode, target) {
  S.mode = mode; S.target = target;
  for (const b of $("choice-grid").children)
    b.classList.toggle("on", b.dataset.mode === mode && (b.dataset.target || null) === (target || null));
  $("menu-exercise").value = target || "";
  $("exercise-caption").textContent = mode === "target" ? `Target: ${pretty(target)} | recognised` : "Recognised exercise";
  if (mode === "target") setReference(target);
}

function bindUI() {
  $("menu-btn").onclick = () => $("menu").classList.toggle("hidden");
  $("menu-close").onclick = () => $("menu").classList.add("hidden");
  $("menu-exercise").onchange = (e) => {
    const t = e.target.value || null;
    setChoice(t ? "target" : "auto", t);
    if (S.phase === "live" || S.phase === "countdown") beginSet();   // restart with the new choice
  };
  $("menu-thr").oninput = (e) => {
    S.threshold = parseFloat(e.target.value); setThresholdLabel();
    send({ type: "threshold", value: S.threshold });
  };
  for (const b of $("pane-toggle").children) b.onclick = () => {
    S.rightPane = b.dataset.v;
    for (const x of $("pane-toggle").children) x.classList.toggle("on", x === b);
    refCanvas.classList.toggle("hidden", S.rightPane !== "skeleton");
    refVideo.style.visibility = S.rightPane === "video" ? "visible" : "hidden";
  };
  $("menu-arc").onchange = (e) => (S.showArc = e.target.checked);
  for (const b of $("source-toggle").children) b.onclick = () => {
    for (const x of $("source-toggle").children) x.classList.toggle("on", x === b);
    S.source = b.dataset.v;
    if (S.source === "upload") $("file-input").click(); else useWebcam();
  };
  $("file-input").onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    S.file = f; $("file-name").textContent = f.name + " (processed in memory, not saved)";
    useUpload();
  };
  $("start-btn").onclick = () => {
    S.setSeconds = Math.max(10, parseInt($("in-seconds").value) || 60);
    S.repTarget = Math.max(1, parseInt($("in-reps").value) || 10);
    if (S.source === "upload" && !S.file) { $("start-error").textContent = "Choose a video file first."; return; }
    if (S.source === "webcam" && !S.camStream) { $("start-error").textContent = "No camera available."; return; }
    $("start-error").textContent = "";
    $("screen-start").classList.add("hidden");
    beginSet();
  };
  $("again-btn").onclick = toStart;
  userVideo.addEventListener("ended", () => { if (S.source === "upload") finish("Set complete"); });
  window.addEventListener("resize", () => {});
}

function setThresholdLabel() {
  const v = S.threshold.toFixed(2);
  $("menu-thr-val").textContent = v; $("thr-label").textContent = v;
}

// ------------------------------------------------------------- sources
async function startCamera() {
  try {
    S.camStream = await navigator.mediaDevices.getUserMedia(
      { video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false });
    useWebcam();
  } catch (e) {
    $("start-error").textContent = "Camera not available: " + e.message + " (you can still upload a video).";
  }
}

function useWebcam() {
  S.source = "webcam";
  if (!S.camStream) return;
  userVideo.srcObject = S.camStream; userVideo.removeAttribute("src");
  userVideo.loop = false;
  userVideo.classList.add("mirror");
  $("left-tag").textContent = "You (mirrored)";
  userVideo.play().catch(() => {});
}

function useUpload() {
  S.source = "upload";
  if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
  S.fileUrl = URL.createObjectURL(S.file);       // stays in the browser
  userVideo.srcObject = null; userVideo.src = S.fileUrl;
  userVideo.classList.remove("mirror");
  userVideo.loop = false;
  $("left-tag").textContent = "Uploaded video";
  userVideo.pause(); userVideo.currentTime = 0;
}

// ------------------------------------------------------------- socket
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws/demo`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  ws.onopen = () => {
    // The server keeps no state across connections: a set that was running is
    // gone on the server side, so restart it cleanly and say so (never continue
    // silently with an idle server session).
    if (S.wsLost && ["countdown", "live", "ending"].includes(S.phase)) {
      beginSet();
      banner("Connection lost, set restarted", "amber", 4000, 8, "conn", true);
    }
    S.wsLost = false;
  };
  ws.onclose = () => {
    S.pending.clear();
    S.wsLost = true;
    setTimeout(connect, 1000);
  };
  S.ws = ws;
}
function send(obj) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj)); }

function pumpFrame() {
  const ws = S.ws;
  if (!ws || ws.readyState !== 1 || S.phase === "end" || S.phase === "ending") return;
  const t0 = now();
  for (const [t, sent] of S.pending) if (t0 - sent > 2000) S.pending.delete(t);   // lost frames
  if (S.pending.size >= S.maxInflight || userVideo.readyState < 2) return;
  let t;
  if (S.source === "upload") {
    if (userVideo.paused) return;
    t = userVideo.currentTime;
    if (t <= S.lastSentT) return;
  } else {
    t = t0 / 1000;
  }
  const vw = userVideo.videoWidth, vh = userVideo.videoHeight;
  if (!vw) return;
  const sc = Math.min(1, 960 / vw);
  grab.width = Math.round(vw * sc); grab.height = Math.round(vh * sc);
  grab.getContext("2d").drawImage(userVideo, 0, 0, grab.width, grab.height);   // unmirrored
  S.lastSentT = t;
  S.pending.set(t, t0);
  const sid = S.setId;
  grab.toBlob(async (blob) => {
    if (!blob) { S.pending.delete(t); return; }
    const jpg = new Uint8Array(await blob.arrayBuffer());
    // header: float64 timestamp + uint32 set_id (little-endian), then the JPEG
    const buf = new Uint8Array(12 + jpg.length);
    const dv = new DataView(buf.buffer);
    dv.setFloat64(0, t, true);
    dv.setUint32(8, sid, true);
    buf.set(jpg, 12);
    if (ws.readyState === 1) ws.send(buf); else S.pending.delete(t);
  }, "image/jpeg", 0.85);
}

function onMessage(m) {
  const current = m.set_id === undefined || m.set_id === S.setId;   // ignore older sets
  if (m.type === "frame") {
    if (S.pending.has(m.t)) { S.latency = now() - S.pending.get(m.t); S.pending.delete(m.t); }
    if (!current) return;
    if (m.t >= S.lastFrameT) { S.lastFrame = m; S.lastFrameT = m.t; }
    $("fps-pose").textContent = m.pose_fps.toFixed(0);
    $("latency").textContent = S.latency.toFixed(0);
    onFrameState(m);
  } else if (m.type === "pred") {
    if (current) onPred(m.pred);
  } else if (m.type === "summary") {
    if (current) showSummary(m);
  } else if (m.type === "error") {
    if (m.t !== undefined) S.pending.delete(m.t);          // failed frame: free its slot
    banner(m.message, "amber", 4000, 2, "err");
  }
}

// ------------------------------------------------------------- set flow
function beginSet() {
  clearTimeout(S.finishTimer); S.finishTimer = null;      // a pending finish() must not end this set
  clearInterval(S.cdTimer);
  S.setId += 1; S.pending.clear();
  S.finishing = false; S.nsCount = 0; S.mmCount = 0; S.noBodySince = null;
  S.lastPred = null; S.lastSentT = -1; S.lastFrame = null; S.lastFrameT = -1;
  renderPred(null);
  $("reps-n").textContent = "0"; $("reps-target").textContent = S.repTarget;
  if (S.mode === "auto") setReference(null);
  send({ type: "start", mode: S.mode, target: S.target, source: S.source, threshold: S.threshold,
         set_id: S.setId });
  if (S.source === "upload") { userVideo.pause(); userVideo.currentTime = 0; }
  S.phase = "countdown";
  $("timer-value").textContent = S.source === "upload" ? "0" : S.setSeconds;
  let n = 3;
  const cd = $("countdown");
  cd.classList.remove("hidden"); cd.textContent = n;
  banner("Hold still, starting", "neutral", 3000, 3, "start", true);
  clearInterval(S.cdTimer);
  S.cdTimer = setInterval(() => {
    n -= 1;
    if (n > 0) { cd.textContent = n; return; }
    clearInterval(S.cdTimer);
    cd.classList.add("hidden");
    S.phase = "live"; S.goWall = now();
    send({ type: "go" });
    if (S.source === "upload") userVideo.play().catch(() => {});
  }, 1000);
}

function finish(msg) {
  if (S.phase !== "live" || S.finishing) return;
  S.finishing = true;
  banner(msg || "Set complete", "green", 3000, 9, "done", true);
  const sid = S.setId;
  clearTimeout(S.finishTimer);
  S.finishTimer = setTimeout(() => {
    S.finishTimer = null;
    if (sid !== S.setId || S.phase !== "live") return;    // set was restarted meanwhile
    S.phase = "ending";
    if (S.source === "upload") userVideo.pause();
    send({ type: "stop" });
  }, 1200);
}

function showSummary(m) {
  S.phase = "end";
  $("sum-ex").textContent = m.exercise ? pretty(m.exercise) : "Not recognised";
  $("sum-reps").textContent = m.reps;
  $("sum-time").textContent = m.seconds.toFixed(1) + " s";
  $("sum-pct-label").textContent = m.pct_basis === "target"
    ? "Windows labelled as the target" : "Windows with the majority label";
  $("sum-pct").textContent = m.pct_windows == null ? "-" : `${m.pct_windows}% of ${m.predictions}`;
  $("sum-ns").textContent = m.not_sure_pct + "%";
  $("sum-nm").textContent = m.not_moving_pct + "%";
  $("screen-end").classList.remove("hidden");
}

function toStart() {
  $("screen-end").classList.add("hidden");
  $("screen-start").classList.remove("hidden");
  S.phase = "start";
  send({ type: "idle" });
  if (S.source === "upload" && S.file) { userVideo.pause(); userVideo.currentTime = 0; }
  $("timer-value").textContent = S.setSeconds;
}

// ------------------------------------------------------------- live state
function onFrameState(m) {
  // reps
  const rn = $("reps-n");
  if (rn.textContent !== String(m.reps)) rn.textContent = m.reps;
  if (m.rep_event) {
    const r = document.querySelector(".reps");
    r.classList.add("bump"); setTimeout(() => r.classList.remove("bump"), 350);
    if (S.phase === "live" && m.reps >= S.repTarget) finish("Set complete");
  }
  if (S.phase !== "live" && S.phase !== "countdown") return;
  // whole body visible?
  if (!m.full_body) {
    if (S.noBodySince === null) S.noBodySince = now();
    if (now() - S.noBodySince > 1500)
      banner("Step back so your whole body is visible", "amber", 3000, 2, "body");
  } else S.noBodySince = null;
}

function onPred(p) {
  S.lastPred = p;
  renderPred(p);
  if (p.status !== "ok") return;
  if (S.mode === "auto" && p.stable) setReference(p.label);
  if (S.phase !== "live") return;
  S.nsCount = p.not_sure ? S.nsCount + 1 : 0;
  S.mmCount = p.mismatch ? S.mmCount + 1 : 0;
  if (S.nsCount >= 2) banner("Not sure which exercise", "amber", 3000, 1, "ns");
  else if (S.mmCount >= 2) banner(`Looks like ${pretty(p.label)}`, "amber", 3000, 1, "mm");
  renderForm(p.form);
}

function renderPred(p) {
  const name = $("exercise-name"), conf = $("exercise-conf");
  $("motion").textContent = p && p.speed != null ? p.speed.toFixed(2) : "-";
  if (!p || p.status !== "ok") {
    name.textContent = !p || p.status === "warming" ? "Warming up"
      : p.status === "not_moving" ? "Not moving" : "No body in view";
    name.classList.add("muted");
    // "Not moving" is a rule on joint speed, not a model output; say so on screen
    conf.textContent = p && p.status === "not_moving"
      ? `rule, not the model: speed ${p.speed.toFixed(2)} < ${S.cfg.stream.not_moving.threshold}` : "";
    conf.classList.add("muted");
    $("top3").innerHTML = "";
    return;
  }
  if (p.not_sure) {
    name.textContent = "Not sure"; name.classList.add("muted");
    conf.textContent = `best guess ${pretty(p.label)} ${(100 * p.conf).toFixed(0)}%`;
    conf.classList.add("muted");
  } else {
    name.textContent = pretty(p.label); name.classList.remove("muted");
    conf.textContent = `${(100 * p.conf).toFixed(0)}% confidence${p.stable ? "" : " (settling)"}`;
    conf.classList.remove("muted");
  }
  const thr = 100 * S.threshold;
  $("top3").innerHTML = p.top3.map((r, i) =>
    `<div class="row${i === 0 ? " first" : ""}"><span class="lab">${pretty(r.label)}</span>` +
    `<span class="track"><span class="fill" style="width:${(100 * r.p).toFixed(1)}%"></span>` +
    `<span class="thr" style="left:${thr}%"></span></span>` +
    `<span class="val">${(100 * r.p).toFixed(0)}%</span></div>`).join("");
}

// HOOK (not implemented yet): form score %, red body parts, cues.
// `form` is always null for now; see backend/form_hooks.py for the expected shape.
function renderForm(form) { /* intentionally empty */ }

// ------------------------------------------------------------- banners
// one short sentence, ~3 s; higher prio replaces lower; same key at most every 6 s
function banner(text, kind, ms, prio, key, force) {
  const b = S.banner, t = now();
  if (!force && b.last[key] && t - b.last[key] < 6000) return;
  if (t < b.until && prio < b.prio) return;
  b.last[key] = t; b.until = t + ms; b.prio = prio;
  const el = $("banner");
  el.className = "banner" + (kind === "amber" ? " amber" : kind === "green" ? " green" : "");
  el.textContent = text;
  clearTimeout(b.timer);
  b.timer = setTimeout(() => el.classList.add("hidden"), ms);
}

// ------------------------------------------------------------- reference pane
async function setReference(cls) {
  if (cls === S.refClass) return;
  S.refClass = cls;
  const has = cls && S.cfg.references[cls];
  $("ref-empty").classList.toggle("hidden", !!has);
  if (!has) {
    refVideo.removeAttribute("src"); refVideo.load();
    $("ref-tag").textContent = "Reference";
    $("ref-empty").textContent = cls ? "No reference clip for this exercise"
      : "The reference appears once an exercise is recognised";
    return;
  }
  refVideo.src = `/ref/${cls}/video`;
  refVideo.play().catch(() => {});
  $("ref-tag").textContent = `Reference: ${pretty(cls)} (dev clip ${S.cfg.references[cls].name.split("/")[1]})`;
  if (!S.refSkel[cls]) S.refSkel[cls] = await (await fetch(`/ref/${cls}/skeleton`)).json();
}

// ------------------------------------------------------------- render loop
function loop() {
  pumpFrame();
  const t = now();
  while (S.camFrames.length && t - S.camFrames[0] > 1000) S.camFrames.shift();

  // timer
  if (S.phase === "live") {
    if (S.source === "upload") {
      $("timer-value").textContent = Math.floor(userVideo.currentTime);
    } else {
      const left = Math.max(0, S.setSeconds - (t - S.goWall) / 1000);
      $("timer-value").textContent = Math.ceil(left);
      $("timer").classList.toggle("low", left <= 5);
      if (left <= 0) finish("Set complete");
    }
  }

  // left pane: user + skeleton (only what the backend sent)
  CV_DRAW.sizeCanvas(userCanvas);
  const ctx = userCanvas.getContext("2d");
  ctx.clearRect(0, 0, userCanvas.width, userCanvas.height);
  const f = S.lastFrame;
  if (f && f.pose && t - S.lastFrameWall() < 600) {
    const map = CV_DRAW.coverMap(userCanvas, userVideo.videoWidth, userVideo.videoHeight, S.source === "webcam");
    CV_DRAW.skeleton(ctx, f.pose, map);
    if (S.showArc && f.angle && f.angle.arc) CV_DRAW.angleArc(ctx, f.pose, f.angle.idx, f.angle.value, map, "#2ee6c5");
  }

  // right pane: skeleton-only reference
  if (S.rightPane === "skeleton") {
    CV_DRAW.sizeCanvas(refCanvas);
    const rc = refCanvas.getContext("2d");
    rc.clearRect(0, 0, refCanvas.width, refCanvas.height);
    const sk = S.refClass && S.refSkel[S.refClass];
    if (sk && refVideo.videoWidth) {
      const i = Math.min(sk.frames.length - 1, Math.floor(refVideo.currentTime * sk.fps));
      const pose = sk.frames[Math.max(0, i)];
      if (pose) CV_DRAW.skeleton(rc, pose, CV_DRAW.containMap(refCanvas, refVideo.videoWidth, refVideo.videoHeight),
        { bone: "rgba(46,230,197,0.95)", joint: "#e8eefb" });
    }
  }
  $("fps-cam").textContent = S.camFrames.length;
  requestAnimationFrame(loop);
}
// camera / video fps = decoded video frames per second (not render-loop ticks)
function countVideoFrames() {
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return;
  const tick = () => { S.camFrames.push(now()); userVideo.requestVideoFrameCallback(tick); };
  userVideo.requestVideoFrameCallback(tick);
}
countVideoFrames();

// wall-clock time the last frame message arrived (hide stale skeletons)
S.lastFrameWall = (() => { let w = 0, last = null; return () => {
  if (S.lastFrame !== last) { last = S.lastFrame; w = now(); } return w; }; })();

init();
