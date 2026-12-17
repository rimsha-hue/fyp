// Coach Vision demo frontend (plain JS). Sends camera / uploaded-video frames to
// the backend over a WebSocket and draws what comes back. No image is stored; the
// server keeps a run log (labels, times, counts) per finished set.
"use strict";

const $ = (id) => document.getElementById(id);
const pretty = (c) => (c ? c.replace(/_/g, " ").replace(/^./, (s) => s.toUpperCase()) : "");
const now = () => performance.now();

const S = {
  cfg: null, ws: null,
  mode: "auto", target: null,        // exercise choice
  source: "webcam", file: null, fileUrl: null, camStream: null,
  phase: "start",                    // start | countdown | live | ending | end
  threshold: 0.7, setSeconds: 60, repTarget: 10, countdown: 10,
  pending: new Map(), maxInflight: 2, lastSentT: -1,
  setId: 0, finishTimer: null, wsLost: false,   // setId: sent with 'start' and every frame
  lastFrame: null, lastFrameT: -1, lastPred: null, steady: CV_DRAW.steady(),
  showArc: true, rightPane: "video",
  refClass: null, refSkel: {}, refBlob: {},     // refBlob: clips preloaded while the votes build up
  setOpen: false,                    // the set's exercise is recognised, reps count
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
  const c = S.cfg, m = c.reps_r3b || c.model;      // flag COACH_REPS_R3B: final_b1 + the R3b rep counter
  for (const id of ["reps-tag", "sum-reps-note"]) $(id).classList.toggle("hidden", !!c.reps_r3b);
  for (const id of ["reps-old-line", "sum-old-row"]) $(id).classList.toggle("hidden", !c.reps_r3b || c.reps_cycles);   // the old counter does not run then
  S.threshold = c.ui.threshold; S.setSeconds = c.ui.set_seconds; S.repTarget = c.ui.rep_target;
  S.maxInflight = c.stream.max_in_flight;
  $("in-seconds").value = S.setSeconds; $("in-reps").value = S.repTarget;
  $("menu-thr").value = S.threshold; setThresholdLabel();
  $("device").textContent = m.device;
  $("model-info").innerHTML =
    `Model: EfficientGCN-B0, ${m.mode.replace("_", " ")} (${m.checkpoints.join(", ")}; <b>${m.rule}</b>). Window ${m.window_frames} frames at ${m.fps} fps, ` +
    `predictions every ${c.stream.predict_every_s} s, majority of ${c.stream.vote_size}.<br>` +
    `Pose: MediaPipe ${c.pose.model}, ${c.pose.running_mode}, num_poses ${c.pose.num_poses}, pose[0] (training settings).<br>` +
    (c.reps_r3b ? `Reps: R3b counter (model features + joint-angle fallback), frozen on trimmed clips; live use is not validated.` +
        (c.reps_gate ? ` 5 s rule on (demo only): a rep under 20° counts only within 5 s of a bigger one, and the set ends after 5 s without one.` : "")
      : `Reps are a joint-angle heuristic, not the model.`);
  if (c.reps_cycles) $("model-info").innerHTML += `<br>Shown count: full-cycle counter (the exercise's own joint, there and back).`;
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
    S.file = f; $("file-name").textContent = f.name + " (the video is not saved)";
    useUpload();
  };
  $("start-btn").onclick = () => {
    S.setSeconds = Math.max(10, parseInt($("in-seconds").value) || 60);
    S.repTarget = Math.max(1, parseInt($("in-reps").value) || 10);
    S.countdown = parseInt($("in-countdown").value);
    if (S.source === "upload" && !S.file) { $("start-error").textContent = "Choose a video file first."; return; }
    if (S.source === "webcam" && !S.camStream) { $("start-error").textContent = "No camera available."; return; }
    $("start-error").textContent = "";
    $("screen-start").classList.add("hidden");
    beginSet();
  };
  $("again-btn").onclick = toStart;
  $("stop-btn").onclick = stopNow;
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
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/demo${S.cfg.reps_r3b ? "?reps=r3b" : ""}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  ws.onopen = () => {
    // The server keeps no state across connections: a set that was running is
    // gone on the server side, so restart it cleanly and say so (never continue
    // silently with an idle server session).
    if (S.wsLost && S.phase === "ending") noSummary();     // the set is over: show its numbers, do not start a new one
    else if (S.wsLost && ["countdown", "live"].includes(S.phase)) {
      beginSet();
      banner("Connected, set restarted", "amber", 4000, 8, "conn", true);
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
// false = not connected, nothing was sent
function send(obj) {
  if (!S.ws || S.ws.readyState !== 1) return false;
  S.ws.send(JSON.stringify(obj));
  return true;
}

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
  const sc = Math.min(1, 640 / vw);          // pose cost grows with frame size; at >640 px fps drops below the 0.2 s gap limit -> "no body"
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
  if (m.type === "set_open") {
    if (current) onSetOpen(m);
  } else if (m.type === "idle_end") {                     // flag COACH_REPS_GATE
    if (current) finish("Set complete: no rep for 5 s");
  } else if (m.type === "curl") {
    if (current) onCurl(m);
  } else if (m.type === "reps_new") {
    if (current && !S.curl) showReps(m.count);          // form on: the big number is the valid full reps (onCurl)
  } else if (m.type === "frame") {
    if (S.pending.has(m.t)) { S.latency = now() - S.pending.get(m.t); S.pending.delete(m.t); }
    if (!current) return;
    if (m.t >= S.lastFrameT) {
      m.pose = S.steady(m.pose, m.t, m.img_size[0] / m.img_size[1]);      // drawing only
      S.lastFrame = m; S.lastFrameT = m.t;
    }
    $("fps-pose").textContent = m.pose_fps.toFixed(0);
    $("latency").textContent = S.latency.toFixed(0);
    onFrameState(m);
  } else if (m.type === "pred") {
    if (current) onPred(m.pred);
  } else if (m.type === "summary") {
    if (current) showSummary(m);
  } else if (m.type === "need_start") {                   // the server never got this set's start: begin it again
    if (current && ["countdown", "live"].includes(S.phase)) { beginSet(); banner("Set restarted", "amber", 4000, 8, "conn", true); }
  } else if (m.type === "summary_failed") {
    if (current) noSummary();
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
  S.curl = null; clearTimeout(S.endTimer); S.fix = null; S.live = null;
  $("curl-block").classList.toggle("hidden", !S.cfg.form_rules);          // the analysis is there from the first second
  $("curl-title").textContent = "Rep analysis"; $("curl-reps").innerHTML = "";
  $("curl-counts").textContent = "Every finished rep appears here: full, half or with a form fault.";
  for (const id of ["curl-elbow", "curl-lean"]) $(id).getContext("2d").clearRect(0, 0, $(id).width, $(id).height);
  const ff = $("form-feedback"); ff.textContent = S.cfg.form_rules ? "Do a full rep: the result appears here" : "Form check is off (COACH_FORM=1)";
  ff.className = "form-feedback muted";
  S.lastPred = null; S.lastSentT = -1; S.lastFrame = null; S.lastFrameT = -1;
  renderPred(null);
  $("reps-old").textContent = "0"; $("reps-n").textContent = "0"; $("reps-target").textContent = S.repTarget;
  if (S.mode === "auto") setReference(null);
  const started = send({ type: "start", mode: S.mode, target: S.target, source: S.source, threshold: S.threshold,
                         set_id: S.setId, log: true });
  if (!started) S.wsLost = true;                          // not connected yet: onopen starts this set again
  if (S.source === "upload") { userVideo.pause(); userVideo.currentTime = 0; }
  S.phase = "countdown"; S.setOpen = false;
  $("timer-value").textContent = S.source === "upload" ? "0" : S.setSeconds;
  // time to walk into position; nothing is counted before "go". An uploaded video waits for "go" to play: 3 s is enough
  let n = S.source === "upload" ? 3 : S.countdown;
  const cd = $("countdown");
  cd.classList.remove("hidden"); cd.textContent = n;
  const say = () => {
    if (n === 3) banner("Hold still, starting", "neutral", 3000, 3, "start", true);
    else if (n > 3) banner("Get into position", "neutral", 1500, 1, "start", true);
  };
  say();
  clearInterval(S.cdTimer);
  S.cdTimer = setInterval(() => {
    n -= 1;
    if (n > 0) { cd.textContent = n; say(); return; }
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
  const last = S.fix && now() < S.fix.until ? ` ${S.fix.text}` : "";                 // do not cover the last rep's cue
  banner((msg || "Set complete") + (last ? "." + last : ""), last ? "amber" : "green", 3000, 9, "done", true);
  const sid = S.setId;
  clearTimeout(S.finishTimer);
  S.finishTimer = setTimeout(() => {
    S.finishTimer = null;
    if (sid !== S.setId || S.phase !== "live") return;    // set was restarted meanwhile
    S.phase = "ending";
    endSet();
  }, 2000);                                              // time to judge the last return
}

// Stop button: ends a live set at once; in the countdown it goes back to the start screen
function stopNow() {
  if (S.phase === "countdown") {
    clearInterval(S.cdTimer);
    $("countdown").classList.add("hidden");
    toStart();
  } else if (S.phase === "live") {
    clearTimeout(S.finishTimer); S.finishTimer = null;
    S.finishing = true;
    endSet();
  }
}

// ask for the summary; if none comes, show what the page knows instead of waiting for ever
function endSet() {
  S.phase = "ending";
  if (S.source === "upload") userVideo.pause();
  banner("Preparing your report", "neutral", 8000, 9, "end", true);
  send({ type: "stop" });
  clearTimeout(S.endTimer);
  S.endTimer = setTimeout(noSummary, 8000);
}
function noSummary() {
  if (S.phase !== "ending") return;
  const c = S.curl && S.curl.counts;
  showSummary({ exercise: S.curl ? S.curl.exercise : S.target, reps: c ? fullReps(c) : Number($("reps-n").textContent) || 0, curl: S.curl, log: null,
                seconds: (now() - S.goWall) / 1000, pct_basis: "", pct_windows: null, not_sure_pct: "-", not_moving_pct: "-" });
  banner("The server did not send a report. These are the numbers on this page.", "amber", 8000, 9, "end2", true);
}

function showSummary(m) {
  S.phase = "end"; clearTimeout(S.endTimer);
  const hc = m.curl && m.curl.counts;
  for (const id of ["sum-half-row", "sum-fault-row"]) $(id).classList.toggle("hidden", !hc);
  if (hc) { $("sum-half").textContent = hc.partial; $("sum-fault").textContent = hc.form_failed; }
  $("sum-ex").textContent = m.exercise ? pretty(m.exercise) : "Not recognised";
  const n = m.reps_new;                                  // R3b: final count, incl. the short-clip check at the end
  $("sum-reps").textContent = n ? n.count : m.reps;
  $("sum-old").textContent = m.reps;
  $("sum-r3b-row").classList.toggle("hidden", S.cfg.reps_cycles || !(n && "count_r3b" in n));   // else in the log only
  if (n && "count_r3b" in n) $("sum-r3b").textContent = n.count_r3b;
  const cr = m.curl && m.curl.html;
  $("curl-report").classList.toggle("hidden", !cr);
  if (cr) { $("curl-frame").src = `/api/curl_report/${m.curl.html}`; $("curl-dl").href = `/api/curl_report/${m.curl.html}`; }
  $("log-btn").classList.toggle("hidden", !m.log);
  if (m.log) $("log-btn").href = `/api/run_log/${m.log}`;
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
  if (detecting()) {
    if (!S.lastPred) renderPred(null);
    const pct = Math.round(100 * m.detect.progress);
    $("detect-fill").style.width = pct + "%"; $("detect-bar").setAttribute("aria-valuenow", pct);
  }
  // with the R3b counter on, the big number comes from its own messages (reps_new)
  if (m.curl) onCurl(m.curl);
  if (S.cfg.reps_r3b) $("reps-old").textContent = m.reps; else if (!S.curl) showReps(m.reps);
  if (S.phase !== "live" && S.phase !== "countdown") return;
  if (m.form) renderForm(m.form);
  if (m.cue) showCue(m.cue);
  // whole body visible?
  if (!m.full_body) {
    if (S.noBodySince === null) S.noBodySince = now();
    if (now() - S.noBodySince > 1500)
      banner("Step back so your whole body is visible", "amber", 3000, 2, "body");
  } else S.noBodySince = null;
}

function showReps(n) {
  const rn = $("reps-n"), was = Number(rn.textContent);
  if (n === was) return;
  rn.textContent = n;
  if (n < was) return;
  const r = document.querySelector(".reps");
  r.classList.add("bump"); setTimeout(() => r.classList.remove("bump"), 350);
  if (S.phase === "live" && n >= S.repTarget) finish("Set complete");
}

// from the first frame of a run until its set opens
const detecting = () => !S.setOpen && (S.phase === "countdown" || S.phase === "live");

// the count is set here too: reps done before the set opened must not wait for the next rep
function onSetOpen(m) {
  S.setOpen = true;
  showReps(m.reps);
  if (S.mode === "auto") setReference(m.label);
  renderPred(S.lastPred);
}

function onPred(p) {
  S.lastPred = p;
  renderPred(p);
  if (p.status !== "ok") return;
  if (S.mode === "auto" && p.stable) setReference(p.label);
  else if (S.mode === "auto" && detecting()) preloadReference(p.top3[0].label);
  if (S.phase !== "live") return;
  S.nsCount = p.not_sure ? S.nsCount + 1 : 0;
  S.mmCount = p.mismatch ? S.mmCount + 1 : 0;
  if (p.why) banner("Not one of the 10 exercises", "amber", 3000, 1, "why");
  else if (S.nsCount >= 2) banner("Not sure which exercise", "amber", 3000, 1, "ns");
  else if (S.mmCount >= 2) banner(`Looks like ${pretty(p.label)}`, "amber", 3000, 1, "mm");
  renderForm(p.form);
}

function renderPred(p) {
  const name = $("exercise-name"), conf = $("exercise-conf");
  $("motion").textContent = p && p.speed != null ? p.speed.toFixed(2) : "-";
  $("detect-bar").classList.toggle("hidden", !detecting());
  name.classList.toggle("detecting", detecting());
  if (detecting()) {
    name.textContent = "Detecting exercise…"; name.classList.add("muted"); conf.classList.add("muted");
    conf.textContent = !p || p.status === "warming" ? "" : p.status === "not_moving" ? "not moving yet"
      : p.status === "no_body" ? "no body in view" : `best guess ${pretty(p.label)} ${(100 * p.conf).toFixed(0)}%`;
    renderTop3(p && p.status === "ok" ? p.top3 : []);
    return;
  }
  if (!p || p.status !== "ok") {
    name.textContent = !p || p.status === "warming" ? "Warming up"
      : p.status === "not_moving" ? "Not moving" : "No body in view";
    name.classList.add("muted");
    // "Not moving" is a rule on joint speed, not a model output; say so on screen
    conf.textContent = p && p.status === "not_moving"
      ? `rule, not the model: speed ${p.speed.toFixed(2)} < ${S.cfg.stream.not_moving.threshold}` : "";
    conf.classList.add("muted");
    renderTop3([]);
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
  renderTop3(p.top3);
}

function renderTop3(rows) {
  const thr = 100 * S.threshold;
  $("top3").innerHTML = rows.map((r, i) =>
    `<div class="row${i === 0 ? " first" : ""}"><span class="lab">${pretty(r.label)}</span>` +
    `<span class="track"><span class="fill" style="width:${(100 * r.p).toFixed(1)}%"></span>` +
    `<span class="thr" style="left:${thr}%"></span></span>` +
    `<span class="val">${(100 * r.p).toFixed(0)}%</span></div>`).join("");
}

// result of the last finished rep; cue texts come from the server (rules.yaml)
function renderForm(form) {
  if (S.curl || !form || !Array.isArray(form.rules)) return;      // with rep records: renderRep
  const el = $("form-feedback"), cues = S.cfg.form_cues || {};
  el.classList.remove("muted", "pass", "fail");
  const failed = form.rules.filter(([, status]) => status === "fail");
  const judged = form.rules.filter(([, status]) => status !== "not_assessable");
  if (failed.length) {
    el.innerHTML = `<small>Rep ${form.rep_idx}</small>` + failed.map(([id]) => `<div>${cues[id] || id}</div>`).join("");
    el.classList.add("fail");
  } else if (!judged.length) {
    el.textContent = "Form not checked: body not clear enough, or turn to the recommended side"; el.classList.add("muted");
  } else {
    el.textContent = `Rep ${form.rep_idx}: no issue seen`; el.classList.add("pass");
  }
}
// one fault, as soon as it is certain; every fault of the report is shown once per rep
function showCue(c) {
  const text = c.text + (c.trial ? " (trial)" : "");
  S.fix = { joints: c.joints || [], until: now() + 3500, text: `Rep ${c.rep_idx}: ${text}` };      // joints drawn red
  if (!S.live || S.live.idx !== c.rep_idx) S.live = { idx: c.rep_idx, cues: [] };
  S.live.cues.push(text);
  renderRep();
  if (S.finishing) banner(`Set complete. ${S.fix.text}`, "amber", 3500, 9, "done", true);
  else banner(text, "amber", 3500, 5, `cue-${c.id}-${c.rep_idx}`, true);
}

// form panel: the rep going on, else the last finished one, always the same verdict as the list and the report
function renderRep() {
  const el = $("form-feedback"), m = S.curl, r = m && m.reps[m.reps.length - 1];
  let cls = "muted", head = "", lines = [], note = [];
  if (S.live && (!r || S.live.idx > r.idx)) { cls = "fail"; head = `Rep ${S.live.idx}`; lines = S.live.cues; }
  else if (r) {
    head = `Rep ${r.idx}`;
    const name = (k) => (m.info.cues[k] || k) + (m.info.trial.includes(k) ? " (trial)" : "");
    const st = Object.entries(r.checks);
    note = st.filter(([, v]) => v.logged && v.status === "fail").map(([k]) => m.info.cues[k] || k);
    if (r.failed.length) { cls = "fail"; lines = r.failed.map(name); if (r.type === "partial") head += ": wrong range, not counted"; }
    else if (r.type === "unverified" || !st.some(([, v]) => v.status === "pass")) lines = ["Not checked: body not clear enough, or turn to the recommended side"];
    else { cls = "pass"; lines = ["No issue seen"]; }
  } else return;
  el.className = `form-feedback ${cls}`;
  el.innerHTML = `<small>${head}</small>` + lines.map((x) => `<div>${x}</div>`).join("") +
    (note.length ? `<small>Also noted, not validated: ${note.join(", ")}</small>` : "");
}

// ------------------------------------------------------------- curl set (final per-rep results)
const CURL_LABEL = {valid_full: "Full", form_failed: "Form fault", partial: "Wrong range, not counted", unverified: "Not checked"};
const fullReps = (c) => c.valid_full + c.form_failed + c.unverified;      // a half rep is never counted
function onCurl(m) {
  S.curl = m;
  $("curl-block").classList.remove("hidden");
  $("curl-title").textContent = m.info.title + " reps";
  const c = m.counts;
  showReps(fullReps(c));
  $("curl-counts").innerHTML = `<b>${c.valid_full}</b> clean &middot; <b>${c.form_failed}</b> form fault &middot; ` +
    `<b>${c.partial}</b> wrong range (not counted)` + (c.unverified ? ` &middot; <b>${c.unverified}</b> not checked` : "");
  const last = m.reps.slice(-4).reverse().map(r => {
    const why = (r.failed || []).map(k => (m.info.cues[k] || k) + (r.checks[k].own ? ` (${Math.round(r.checks[k].value)}°, your straight arm ${Math.round(r.checks[k].own)}°)` : "")).join(", ");
    return `<li class="${r.type}">#${r.idx} ${CURL_LABEL[r.type]} &middot; ${r.duration}s` +
      `${r.rom != null ? ` &middot; ROM ${r.rom}&deg;` : ""}${why ? ` &middot; ${why}` : ""}</li>`;
  }).join("");
  renderRep();
  const no = (m.refused || []).slice(-1)[0];
  $("curl-reps").innerHTML = last + (no ? `<li class="unverified">Last movement not counted: ${no.why.replace(/ \(.*/, "")}</li>` : "");
  if (m.series) drawCurlChart($("curl-elbow"), m.series.t, m.series.main, m.info.main_lines.map(l => l.v), m.reps);
  if (m.series) drawCurlChart($("curl-lean"), m.series.t, m.series.second, m.info.second_lines.map(l => l.v), m.reps);
  $("curl-elbow").title = m.info.main; $("curl-lean").title = m.info.second;
}
function drawCurlChart(cv, t, y, lines, reps) {
  const g = cv.getContext("2d"), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  const pts = t.map((x, i) => [x, y[i]]).filter(p => p[1] !== null);
  if (pts.length < 2) return;
  const vals = pts.map(p => p[1]).concat(lines), lo = Math.min(...vals) - 5, hi = Math.max(...vals) + 5;
  const t1 = pts[pts.length - 1][0], t0 = Math.max(pts[0][0], t1 - 30);       // last 30 s live
  const X = v => (v - t0) / Math.max(t1 - t0, 1e-6) * W, Y = v => (hi - v) / (hi - lo) * (H - 4) + 2;
  g.strokeStyle = "#c0392b"; g.setLineDash([4, 3]);
  for (const v of lines) { g.beginPath(); g.moveTo(0, Y(v)); g.lineTo(W, Y(v)); g.stroke(); }
  g.setLineDash([]); g.strokeStyle = "#ff3b30"; g.lineWidth = 2;        // upright red line = rep with a fault
  for (const r of reps) {
    const x = r.peak ?? (r.start + r.end) / 2;
    if ((r.failed || []).length && x >= t0) { g.beginPath(); g.moveTo(X(x), 0); g.lineTo(X(x), H); g.stroke(); }
  }
  g.lineWidth = 1; g.strokeStyle = "#6aa2ff"; g.beginPath();
  pts.filter(p => p[0] >= t0).forEach((p, i) => i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])));
  g.stroke();
}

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
// fetch the likely clip early, so it plays at once when the set opens
async function preloadReference(cls) {
  if (!S.cfg.references[cls] || cls in S.refBlob) return;
  S.refBlob[cls] = null;                                 // on its way
  try {
    const r = await fetch(`/ref/${cls}/video`);
    if (!r.ok) throw new Error(r.status);
    S.refBlob[cls] = URL.createObjectURL(await r.blob());
  } catch (e) { delete S.refBlob[cls]; }                 // setReference then loads it the normal way
}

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
  refVideo.src = S.refBlob[cls] || `/ref/${cls}/video`;
  refVideo.play().catch(() => {});
  $("ref-tag").textContent = `Reference: ${pretty(cls)} (dev clip ${S.cfg.references[cls].name.split("/")[1]})`;
  if (!S.refSkel[cls]) S.refSkel[cls] = await (await fetch(`/ref/${cls}/skeleton`)).json();
}

// ------------------------------------------------------------- render loop
function loop() {
  pumpFrame();
  const t = now();
  while (S.camFrames.length && t - S.camFrames[0] > 1000) S.camFrames.shift();

  $("stop-btn").disabled = S.phase !== "live" && S.phase !== "countdown";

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
    if (S.fix && t < S.fix.until) CV_DRAW.marks(ctx, f.pose, S.fix.joints, map, "#ff3b30");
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
