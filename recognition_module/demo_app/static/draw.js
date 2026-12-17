// Canvas drawing for Coach Vision. The browser only DRAWS what the backend sends
// (MediaPipe runs in Python with the training settings).
"use strict";

const CV_DRAW = (() => {
  // MediaPipe body connections (face omitted; nose drawn as a head dot)
  const BONES = [
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
    [11, 23], [12, 24], [23, 24],
    [23, 25], [25, 27], [24, 26], [26, 28],
    [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32],
    [15, 17], [15, 19], [17, 19], [16, 18], [16, 20], [18, 20], [15, 21], [16, 22],
  ];
  const JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
  const MIN_VIS = 0.5;

  function sizeCanvas(cv) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    return dpr;
  }

  // mapping of normalised image coords -> canvas pixels for object-fit: cover
  function coverMap(cv, srcW, srcH, mirror) {
    const W = cv.width, H = cv.height;
    if (!srcW || !srcH) return null;
    const s = Math.max(W / srcW, H / srcH);
    const ox = (W - srcW * s) / 2, oy = (H - srcH * s) / 2;
    return (x, y) => [ox + (mirror ? 1 - x : x) * srcW * s, oy + y * srcH * s];
  }

  // same for object-fit: contain (skeleton-only reference view), with a margin
  function containMap(cv, srcW, srcH, margin = 0.06) {
    const W = cv.width, H = cv.height;
    if (!srcW || !srcH) return null;
    const s = Math.min(W / srcW, H / srcH) * (1 - 2 * margin);
    const ox = (W - srcW * s) / 2, oy = (H - srcH * s) / 2;
    return (x, y) => [ox + x * srcW * s, oy + y * srcH * s];
  }

  function visible(pose, i) { return pose.show ? pose.show[i] : pose.vis[i] >= MIN_VIS; }

  // Steadies the drawn skeleton only; counting and form checks run in the backend on the raw points. From the side the far
  // arm and leg are hidden, and the pose model misplaces them for single frames. Per joint:
  //  - a jump too fast for a body is held back until it has lasted HOLD s
  //  - One Euro filter: strong smoothing at rest, little delay in a movement
  //  - visibility is averaged; shown from 0.6, hidden below 0.4, so it does not flicker around one limit
  //  - left and right swapped from one frame to the next (legs or arms over each other): swapped back
  const HOLD = 0.3, REACH = 0.2, SPEED = 2.5, CUT = 1.2, BETA = 4;      // REACH in trunk lengths, SPEED in trunk lengths/s
  const LIMBS = [[13, 15, 17, 19, 21], [25, 27, 29, 31]];                // left points; the right one is the next number
  function steady() {
    let last = null;
    return (pose, t, aspect) => {
      if (!pose) return pose;
      const dt = last ? t - last.t : 0, P = pose.img, k = aspect || 1;
      const gap = (a, b) => Math.hypot((a[0] - b[0]) * k, a[1] - b[1]);
      const mid = (a, b) => [(P[a][0] + P[b][0]) / 2, (P[a][1] + P[b][1]) / 2];
      const trunk = Math.max(gap(mid(11, 12), mid(23, 24)), 0.05);
      if (!last || dt <= 0 || dt > 0.6) {
        last = { t, trunk, j: P.map((p, i) => ({ p: [...p], v: 0, raw: p, since: null, vis: pose.vis[i], show: pose.vis[i] >= MIN_VIS })) };
      } else {
        last.t = t; last.trunk += 0.2 * (trunk - last.trunk);
        const size = last.trunk, al = (cut) => 1 / (1 + 1 / (2 * Math.PI * cut * dt));
        const from = P.map((_, i) => i);
        for (const limb of LIMBS) {
          const far = (o) => limb.reduce((d, i) => d + gap(P[i + o], last.j[i].raw) + gap(P[i + 1 - o], last.j[i + 1].raw), 0);
          if (far(1) < 0.6 * far(0)) for (const i of limb) { from[i] = i + 1; from[i + 1] = i; }
        }
        last.j.forEach((s, i) => {
          const raw = P[from[i]];
          s.vis += al(1.5) * (pose.vis[from[i]] - s.vis);
          s.show = s.show ? s.vis >= 0.4 : s.vis >= 0.6;
          if (gap(raw, s.raw) > (REACH + SPEED * dt) * size) {
            if (s.since === null) s.since = t;
            if (t - s.since < HOLD) return;                // keep the last good place
            s.v = 0.5;                                     // it stayed there: glide over, the body really is there
          } else {
            s.v += al(1) * (gap(raw, s.raw) / size / dt - s.v);
            const a = al(CUT + BETA * s.v);
            s.p = [s.p[0] + a * (raw[0] - s.p[0]), s.p[1] + a * (raw[1] - s.p[1])];
          }
          s.raw = raw; s.since = null;
        });
      }
      return { ...pose, img: last.j.map(s => [...s.p]), show: last.j.map(s => s.show) };
    };
  }

  // both sides of the named joints, for "fix this" marks
  const IDX = { shoulder: [11, 12], elbow: [13, 14], wrist: [15, 16], hip: [23, 24], knee: [25, 26], ankle: [27, 28] };
  function marks(ctx, pose, names, map, color) {
    if (!pose || !map) return;
    const r = 13 * (window.devicePixelRatio || 1);
    ctx.save();
    ctx.lineWidth = r / 3; ctx.strokeStyle = color; ctx.fillStyle = color + "55";
    for (const n of names) for (const i of IDX[n] || []) {
      if (!visible(pose, i)) continue;
      const [x, y] = map(pose.img[i][0], pose.img[i][1]);
      ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
    ctx.restore();
  }

  function skeleton(ctx, pose, map, opt = {}) {
    if (!pose || !map) return;
    const dpr = window.devicePixelRatio || 1;
    const bone = opt.bone || "rgba(240,246,255,0.92)";
    const lw = (opt.width || 5) * dpr;
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = bone;
    ctx.lineWidth = lw;
    ctx.shadowColor = "rgba(0,0,0,0.45)";
    ctx.shadowBlur = 6 * dpr;
    // spine (mid-shoulder -> mid-hip) like the model's body graph
    const mid = (a, b) => [(pose.img[a][0] + pose.img[b][0]) / 2, (pose.img[a][1] + pose.img[b][1]) / 2];
    const segs = BONES.map(([a, b]) => [a, b, pose.img[a], pose.img[b]]);
    if ([11, 12, 23, 24].every(i => visible(pose, i))) segs.push([11, 23, mid(11, 12), mid(23, 24)]);
    for (const [a, b, pa, pb] of segs) {
      if (!visible(pose, a) || !visible(pose, b)) continue;
      const [x1, y1] = map(pa[0], pa[1]), [x2, y2] = map(pb[0], pb[1]);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }
    ctx.shadowBlur = 0;
    for (const i of JOINTS) {
      if (!visible(pose, i)) continue;              // hide joints with visibility < 0.5
      const [x, y] = map(pose.img[i][0], pose.img[i][1]);
      const r = (i === 0 ? 7 : 4.5) * dpr;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = opt.joint || "#ffffff"; ctx.fill();
      ctx.lineWidth = 2 * dpr; ctx.strokeStyle = "rgba(11,18,32,0.85)"; ctx.stroke();
    }
    ctx.restore();
  }

  // angle arc at joint idx[1] between bones to idx[0] and idx[2]; degrees from backend (3D)
  function angleArc(ctx, pose, idx, deg, map, color) {
    if (!pose || !map || !idx || idx.some(i => !visible(pose, i))) return;
    const dpr = window.devicePixelRatio || 1;
    const [a, b, c] = idx.map(i => map(pose.img[i][0], pose.img[i][1]));
    let t1 = Math.atan2(a[1] - b[1], a[0] - b[0]);
    let t2 = Math.atan2(c[1] - b[1], c[0] - b[0]);
    let d = t2 - t1;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    const r = 38 * dpr;
    ctx.save();
    ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.arc(b[0], b[1], r, t1, t1 + d, d < 0); ctx.closePath();
    ctx.fillStyle = color + "40"; ctx.fill();
    ctx.beginPath(); ctx.arc(b[0], b[1], r, t1, t1 + d, d < 0);
    ctx.lineWidth = 3 * dpr; ctx.strokeStyle = color; ctx.stroke();
    // label on the outside of the arc
    const tm = t1 + d / 2 + Math.PI;
    const lx = b[0] + Math.cos(tm) * (r + 26 * dpr), ly = b[1] + Math.sin(tm) * (r + 26 * dpr);
    const txt = Math.round(deg) + "°";
    ctx.font = `800 ${18 * dpr}px "Segoe UI", system-ui, sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const w = ctx.measureText(txt).width + 14 * dpr;
    ctx.fillStyle = "rgba(11,18,32,0.85)";
    ctx.beginPath(); ctx.roundRect(lx - w / 2, ly - 14 * dpr, w, 28 * dpr, 8 * dpr); ctx.fill();
    ctx.fillStyle = color; ctx.fillText(txt, lx, ly + 1);
    ctx.restore();
  }

  return { marks, steady, sizeCanvas, coverMap, containMap, skeleton, angleArc };
})();
if (typeof module !== "undefined") module.exports = CV_DRAW;      // node test
