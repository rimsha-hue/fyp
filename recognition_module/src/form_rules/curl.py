"""Bicep-curl per-rep grading from derived per-frame metrics (no landmarks are stored).

Thresholds are the provisional rules.yaml values (BC1 elbow drift, BC2 trunk sway, BC3 range); not coach-certified.
Views: "front_oblique" (engine front + diagonal) and "side". Checks whose joints are not visible are not_assessable.

The same pipeline also grades squats and push-ups (rules.yaml SQ1-3 / PU1-2, same engine measures, same thresholds):
the depth check (SQ1 / PU2) plays the role of BC3 (partial when depth is not reached), the other checks decide form_failed.

Rep types: valid_full | form_failed (full ROM, BC1/BC2 fail) | partial (BC3 range not reached) | unverified.
"""
from __future__ import annotations

import math

import numpy as np

from src.form_rules.engine import FormRuleEngine, MIN_VISIBILITY, _load_rules
from src.research.skeleton_layout import MP

MIN_SAMPLES = 5          # elbow samples a rep needs to be graded
MIN_SHARE = 0.6          # share of the rep's frames in which a check's joints must be visible
NAN = float("nan")
COLS = ("t", "eL", "eR", "uL", "uR", "lean", "zL", "zR", "span",
        "kL", "kR", "ratio", "bL", "bR", "lzL", "lzR", "pL", "pR", "stance", "fL", "fR", "tr")           # knee angles, knee/ankle ratio, body line, leg z, knee past toe, stance width, elbow flare
CURL, SQUAT, PUSHUP = "barbell_biceps_curl", "squat", "push_up"
MIN_MOVEMENT = 20.0      # degrees of the main joint a squat / push-up rep must cover (engine MIN_MOVEMENT_DEG)


def _cfg() -> dict:
    return _load_rules()["exercise"]["barbell_biceps_curl"]


def curl_view(span: float) -> str:
    """Shoulder span in the image -> engine view -> curl view."""
    if not math.isfinite(span):
        return "not_assessable"
    if span <= 0.04:
        return "side"
    return "front_oblique"          # engine "diagonal" (0.04-0.15) and "front" (>= 0.15)


def frame_row(t: float, present: bool, world, vis, img) -> tuple:
    """One frame -> derived numbers (NaN where a joint is not visible)."""
    if not present or world is None or vis is None:
        return (t,) + (NAN,) * (len(COLS) - 1)
    world, vis = np.asarray(world, float), np.asarray(vis, float)
    out = [t]
    elbow, upper, z = [], [], []
    for side in ("left", "right"):
        a = FormRuleEngine.angle(world, vis, f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
        elbow.append(NAN if a is None else a)
        u = NAN
        if min(vis[MP[f"{side}_shoulder"]], vis[MP[f"{side}_elbow"]], vis[MP[f"{side}_hip"]]) >= MIN_VISIBILITY:
            arm = world[MP[f"{side}_elbow"]] - world[MP[f"{side}_shoulder"]]
            trunk = world[MP[f"{side}_hip"]] - world[MP[f"{side}_shoulder"]]
            na, nt = np.linalg.norm(arm), np.linalg.norm(trunk)
            if na > 1e-6 and nt > 1e-6:
                u = float(np.degrees(np.arccos(np.clip(np.dot(arm, trunk) / (na * nt), -1, 1))))
        upper.append(u)
        zs = [world[MP[f"{side}_{n}"], 2] for n in ("shoulder", "elbow", "wrist")
              if vis[MP[f"{side}_{n}"]] >= MIN_VISIBILITY]
        z.append(float(np.mean(zs)) if zs else NAN)
    lean = FormRuleEngine.trunk_lean(world, vis)
    span = NAN
    if img is not None and min(vis[MP["left_shoulder"]], vis[MP["right_shoulder"]]) >= MIN_VISIBILITY:
        img = np.asarray(img, float)
        span = abs(float(img[MP["left_shoulder"], 0]) - float(img[MP["right_shoulder"], 0]))
    knee, body, lz = [], [], []
    for side in ("left", "right"):
        k = FormRuleEngine.angle(world, vis, f"{side}_hip", f"{side}_knee", f"{side}_ankle")
        knee.append(NAN if k is None else k)
        b = NAN
        need = (vis[MP["left_shoulder"]], vis[MP["right_shoulder"]], vis[MP["left_hip"]], vis[MP["right_hip"]],
                vis[MP[f"{side}_ankle"]])
        if min(need) >= MIN_VISIBILITY:
            sh = (world[MP["left_shoulder"]] + world[MP["right_shoulder"]]) / 2
            hip = (world[MP["left_hip"]] + world[MP["right_hip"]]) / 2
            u, v = sh - hip, world[MP[f"{side}_ankle"]] - hip
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu > 1e-6 and nv > 1e-6:
                b = float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1, 1))))
        body.append(b)
        zs = [world[MP[f"{side}_{n}"], 2] for n in ("hip", "knee", "ankle") if vis[MP[f"{side}_{n}"]] >= MIN_VISIBILITY]
        lz.append(float(np.mean(zs)) if zs else NAN)
    past = [FormRuleEngine.knee_past_toe(world, vis, sd) for sd in ("left", "right")]
    flare = [FormRuleEngine.elbow_flare(world, vis, sd) for sd in ("left", "right")]
    stance = FormRuleEngine.stance_ratio(world, vis)
    nn = lambda v: NAN if v is None else v      # noqa: E731
    ratio = FormRuleEngine._knee_ankle_ratio(world, vis, None if img is None else np.asarray(img, float))
    return (t, elbow[0], elbow[1], upper[0], upper[1], NAN if lean is None else lean, z[0], z[1], span,
            knee[0], knee[1], NAN if ratio is None else ratio, body[0], body[1], lz[0], lz[1],
            nn(past[0]), nn(past[1]), nn(stance), nn(flare[0]), nn(flare[1]),
            nn(FormRuleEngine.torso_ratio(None if img is None else np.asarray(img, float), vis)))


def near_side(a: np.ndarray, legs: bool = False) -> str:
    """Arm (or leg) nearer the camera (smaller z) over the given rows; left on a tie / no data."""
    zl, zr = (a[:, 14], a[:, 15]) if legs else (a[:, 6], a[:, 7])
    l = float(np.nanmedian(zl)) if np.isfinite(zl).any() else 1e9
    r = float(np.nanmedian(zr)) if np.isfinite(zr).any() else 1e9
    return "left" if l <= r else "right"


def smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
    """k-frame running median (NaN-aware), so one bad frame cannot fail a rep (form_rules_for_mudassir.md, section 2)."""
    n, h = len(v), k // 2
    out = np.full(n, np.nan)
    for i in range(n):
        w = v[max(0, i - h):i + h + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmedian(w)
    return out


def _chk(status: str, value, thr) -> dict:
    return {"status": status, "value": None if value is None else round(float(value), 1), "threshold": thr}


def grade_rep(a: np.ndarray, side: str, cfg: dict | None = None) -> dict:
    """a = rows (COLS) inside one rep. -> metrics + checks + type."""
    cfg = cfg or _cfg()
    n = len(a)
    e = smooth(a[:, 1 if side == "left" else 2])
    u = smooth(a[:, 3 if side == "left" else 4])
    lean = smooth(a[:, 5])
    span = a[:, 8]
    view = curl_view(float(np.nanmedian(span))) if np.isfinite(span).any() else "not_assessable"
    ok = lambda v: n > 0 and np.isfinite(v).sum() / n >= MIN_SHARE   # noqa: E731
    out = {"view": view, "side": side, "top": None, "bottom": None, "rom": None,
           "checks": {"BC1": _chk("not_assessable", None, cfg["BC1"]["threshold"]),
                      "BC2": _chk("not_assessable", None, cfg["BC2"]["threshold"]),
                      "BC3": _chk("not_assessable", None, cfg["BC3"]["threshold_top"]),
                      "BC4": _chk("not_assessable", None, cfg["BC4"]["threshold"])}}
    if view == "not_assessable" or np.isfinite(e).sum() < MIN_SAMPLES or not ok(e):
        out["type"] = "unverified"
        return out
    top, bottom = float(np.nanmin(e)), float(np.nanmax(e))
    out.update(top=round(top, 1), bottom=round(bottom, 1), rom=round(bottom - top, 1))
    up = top <= cfg["BC3"]["threshold_top"]
    down = bottom >= cfg["BC4"]["threshold"]
    out["checks"]["BC3"] = _chk("pass" if up else "fail", top, cfg["BC3"]["threshold_top"])
    out["checks"]["BC4"] = _chk("pass" if down else "fail", bottom, cfg["BC4"]["threshold"])
    full = up and down
    if ok(u):
        v = float(np.nanpercentile(u, 90))
        out["checks"]["BC1"] = _chk("fail" if v > cfg["BC1"]["threshold"] else "pass", v, cfg["BC1"]["threshold"])
    front = FormRuleEngine.swing_equivalent(smooth(a[:, 21])) if view == "front_oblique" and float(np.nanmedian(span)) >= 0.15 else None
    if front is not None:                      # front view: swing = torso foreshortening (depth is unreliable there)
        out["checks"]["BC2"] = _chk("fail" if front > cfg["BC2"]["threshold_front"] else "pass", front,
                                    cfg["BC2"]["threshold_front"])
    elif ok(lean) and np.isfinite(lean).sum() >= 3:
        v = float(np.nanmax(lean) - np.nanmin(lean))
        out["checks"]["BC2"] = _chk("fail" if v > cfg["BC2"]["threshold"] else "pass", v, cfg["BC2"]["threshold"])
    failed = [k for k in ("BC1", "BC2") if out["checks"][k]["status"] == "fail"]
    out["type"] = "partial" if not full else "form_failed" if failed else "valid_full"
    out["failed"] = failed + [k for k, ok_ in (("BC3", up), ("BC4", down)) if not ok_]
    return out


def raw_view(span: float) -> str:
    if not math.isfinite(span):
        return "not_assessable"
    return "front" if span >= 0.15 else "side" if span <= 0.04 else "diagonal"


def _finish(out: dict, depth_check: str, others: list) -> dict:
    """Depth reached -> valid / form_failed; not reached -> partial (form results kept)."""
    c = out["checks"]
    if c[depth_check]["status"] == "not_assessable":
        out["type"] = "unverified"
        return out
    failed = [k for k in others if c[k]["status"] == "fail"]
    reached = c[depth_check]["status"] == "pass"
    out["type"] = "partial" if not reached else "form_failed" if failed else "valid_full"
    out["failed"] = failed + ([] if reached else [depth_check])
    return out


def _bottom_median(v: np.ndarray, i: int) -> float:
    w = v[max(0, i - 1):i + 2]
    return float(np.nanmedian(w)) if np.isfinite(w).any() else NAN


def grade_squat(a: np.ndarray, side: str, cfg: dict) -> dict:
    n = len(a)
    k = smooth(a[:, 9 if side == "left" else 10])
    lean, ratio = smooth(a[:, 5]), smooth(a[:, 11])
    view = raw_view(float(np.nanmedian(a[:, 8]))) if n and np.isfinite(a[:, 8]).any() else "not_assessable"
    out = {"view": view, "side": side, "top": None, "bottom": None, "rom": None,
           "checks": {**{c: _chk("not_assessable", None, cfg[c]["threshold"]) for c in ("SQ1", "SQ2", "SQ3", "SQ4")},
                      "SQ5": _chk("not_assessable", None, f"{cfg['SQ5']['threshold_low']}-{cfg['SQ5']['threshold_high']}")}}
    if view == "not_assessable" or np.isfinite(k).sum() < MIN_SAMPLES or np.isfinite(k).sum() / max(n, 1) < MIN_SHARE:
        out["type"] = "unverified"
        return out
    lo, hi = float(np.nanmin(k)), float(np.nanmax(k))
    out.update(top=round(lo, 1), bottom=round(hi, 1), rom=round(hi - lo, 1))
    if hi - lo < MIN_MOVEMENT:
        out["type"] = "unverified"
        return out
    bi = int(np.nanargmin(k))
    out["checks"]["SQ1"] = _chk("fail" if lo > cfg["SQ1"]["threshold"] else "pass", lo, cfg["SQ1"]["threshold"])
    r = _bottom_median(ratio, bi)
    if view == "front" and math.isfinite(r):
        out["checks"]["SQ2"] = _chk("fail" if r < cfg["SQ2"]["threshold"] else "pass", r, cfg["SQ2"]["threshold"])
        out["checks"]["SQ2"]["value"] = round(r, 2)
    ln = _bottom_median(lean, bi)
    if view == "side" and math.isfinite(ln):
        out["checks"]["SQ3"] = _chk("fail" if ln > cfg["SQ3"]["threshold"] else "pass", ln, cfg["SQ3"]["threshold"])
    past = _bottom_median(smooth(a[:, 17 if side == "right" else 16]), bi)
    if view in ("side", "diagonal") and math.isfinite(past):
        out["checks"]["SQ4"] = _chk("fail" if past > cfg["SQ4"]["threshold"] else "pass", past, cfg["SQ4"]["threshold"])
        out["checks"]["SQ4"]["value"] = round(past, 2)
    st = a[:, 18]
    if view in ("front", "diagonal") and np.isfinite(st).sum() / max(n, 1) >= MIN_SHARE:
        v = float(np.nanmedian(st))
        ok = cfg["SQ5"]["threshold_low"] <= v <= cfg["SQ5"]["threshold_high"]
        out["checks"]["SQ5"] = _chk("pass" if ok else "fail", v, out["checks"]["SQ5"]["threshold"])
        out["checks"]["SQ5"]["value"] = round(v, 2)
    return _finish(out, "SQ1", ["SQ2", "SQ3", "SQ4", "SQ5"])


def grade_pushup(a: np.ndarray, side: str, cfg: dict) -> dict:
    n = len(a)
    e = smooth(a[:, 1 if side == "left" else 2])
    body = smooth(a[:, 12 if side == "left" else 13])
    view = raw_view(float(np.nanmedian(a[:, 8]))) if n and np.isfinite(a[:, 8]).any() else "not_assessable"
    out = {"view": view, "side": side, "top": None, "bottom": None, "rom": None,
           "checks": {c: _chk("not_assessable", None, cfg[c]["threshold"]) for c in ("PU1", "PU2", "PU3")}}
    if view == "not_assessable" or np.isfinite(e).sum() < MIN_SAMPLES or np.isfinite(e).sum() / max(n, 1) < MIN_SHARE:
        out["type"] = "unverified"
        return out
    lo, hi = float(np.nanmin(e)), float(np.nanmax(e))
    out.update(top=round(lo, 1), bottom=round(hi, 1), rom=round(hi - lo, 1))
    if hi - lo < MIN_MOVEMENT:
        out["type"] = "unverified"
        return out
    if view in ("side", "diagonal"):
        out["checks"]["PU2"] = _chk("fail" if lo > cfg["PU2"]["threshold"] else "pass", lo, cfg["PU2"]["threshold"])
    if view == "side" and np.isfinite(body).sum() / max(n, 1) >= MIN_SHARE:
        v = float(np.nanpercentile(body, 10))
        out["checks"]["PU1"] = _chk("fail" if v < cfg["PU1"]["threshold"] else "pass", v, cfg["PU1"]["threshold"])
    flare = _bottom_median(smooth(a[:, 20 if side == "right" else 19]), int(np.nanargmin(e)))
    if math.isfinite(flare):
        out["checks"]["PU3"] = _chk("fail" if flare > cfg["PU3"]["threshold"] else "pass", flare, cfg["PU3"]["threshold"])
    return _finish(out, "PU2", ["PU1", "PU3"])


def _rules(exercise: str) -> dict:
    return _load_rules()["exercise"][exercise]


def describe(exercise: str, cfg: dict) -> dict:
    """Series labels, threshold lines and the rule text the page and the report show."""
    if exercise == SQUAT:
        return {"title": "Squat", "main": "Knee angle", "second": "Trunk lean from vertical",
                "main_lines": [{"v": cfg["SQ1"]["threshold"], "label": "depth limit"}],
                "second_lines": [{"v": cfg["SQ3"]["threshold"], "label": "lean limit (side view, at bottom)"}],
                "rules": f"depth: knee &le; {cfg['SQ1']['threshold']:.0f}&deg; at the bottom; knees out: knee/ankle distance &ge; "
                         f"{cfg['SQ2']['threshold']:.2f} (front view); chest up: trunk lean &le; {cfg['SQ3']['threshold']:.0f}&deg; (side view); knees past toes: "
                         f"knee ahead of toe &le; {cfg['SQ4']['threshold']:.2f} of shin length (side/diagonal); stance width {cfg['SQ5']['threshold_low']}-{cfg['SQ5']['threshold_high']} x shoulder width (front/diagonal)"}
    if exercise == PUSHUP:
        return {"title": "Push-up", "main": "Elbow angle", "second": "Body line (shoulder-hip-ankle)",
                "main_lines": [{"v": cfg["PU2"]["threshold"], "label": "depth limit"}],
                "second_lines": [{"v": cfg["PU1"]["threshold"], "label": "straight-body limit"}],
                "rules": f"depth: elbow &le; {cfg['PU2']['threshold']:.0f}&deg; at the bottom; straight body: shoulder-hip-ankle angle "
                         f"&ge; {cfg['PU1']['threshold']:.0f}&deg; (side view); elbows tucked: upper arm to torso &le; {cfg['PU3']['threshold']:.0f}&deg; at the bottom (about 45&deg; is good, 90&deg; is flared)"}
    return {"title": "Bicep curl", "main": "Elbow angle", "second": "Trunk lean from vertical",
            "main_lines": [{"v": cfg["BC3"]["threshold_top"], "label": "top (full range)"},
                           {"v": cfg["BC4"]["threshold"], "label": "bottom (full range)"}],
            "second_lines": [],
            "rules": f"elbow drift &gt; {cfg['BC1']['threshold']:.0f}&deg;, trunk swing (range inside a rep) &gt; {cfg['BC2']['threshold']:.0f}&deg;, "
                     f"curl to the top = elbow &le; {cfg['BC3']['threshold_top']:.0f}&deg;, lower enough = elbow &ge; {cfg['BC4']['threshold']:.0f}&deg;; "
                     f"in front view swing is read from torso foreshortening (limit {cfg['BC2']['threshold_front']:.0f}&deg; equivalent)"}


class CurlSet:
    """Everything one curl set needs: derived frame rows, rep records (regraded idempotently), report."""

    def __init__(self):
        self.rows: list = []
        self.reps: list = []            # [(start, peak|None, end)] as last given
        self.records: list = []
        self.final_count: int | None = None
        self.exercise = CURL
        self._sig = None

    def add_frame(self, t, present, world, vis, img) -> None:
        self.rows.append(frame_row(float(t), present, world, vis, img))

    def set_reps(self, reps: list, final_count: int | None = None) -> bool:
        """Replace the rep list (recounts/replacements overwrite, never add). True if anything changed."""
        reps = [(float(s), None if p is None else float(p), float(e)) for s, p, e in reps]
        sig = (tuple(reps), final_count, len(self.rows) if final_count is not None else 0)
        if sig == self._sig:
            return False
        self._sig, self.reps, self.final_count = sig, reps, final_count
        self.regrade()
        return True

    def _arr(self) -> np.ndarray:
        n = len(COLS)
        return np.array([tuple(r) + (NAN,) * (n - len(r)) for r in self.rows], float).reshape(-1, n)

    def side(self, a: np.ndarray | None = None) -> str:
        a = self._arr() if a is None else a
        return near_side(a, legs=self.exercise == SQUAT) if len(a) else "left"

    def regrade(self) -> None:
        a = self._arr()
        a = a[np.argsort(a[:, 0], kind="stable")]       # frames can arrive out of order
        side = self.side(a)
        recs = []
        for i, (s, p, e) in enumerate(self.reps, 1):
            w = a[(a[:, 0] >= s) & (a[:, 0] <= e)] if len(a) else a
            if self.exercise == SQUAT:
                g, ecol = grade_squat(w, side, _rules(SQUAT)), (w[:, 9 if side == "left" else 10] if len(w) else w)
            elif self.exercise == PUSHUP:
                g, ecol = grade_pushup(w, side, _rules(PUSHUP)), (w[:, 1 if side == "left" else 2] if len(w) else w)
            else:
                g, ecol = grade_rep(w, side), (w[:, 1 if side == "left" else 2] if len(w) else w)
            if p is None and len(w) and np.isfinite(ecol).any():
                p = float(w[int(np.nanargmin(ecol)), 0])
            recs.append({"idx": i, "start": round(s, 2), "peak": None if p is None else round(p, 2),
                         "end": round(e, 2), "duration": round(e - s, 2), **g})
        self.records = recs

    def counts(self) -> dict:
        c = {"valid_full": 0, "form_failed": 0, "partial": 0, "unverified": 0}
        for r in self.records:
            c[r["type"]] += 1
        if self.final_count is not None:               # fallback-only counts have no rep boundaries
            c["unverified"] += max(0, self.final_count - len(self.records))
        return c

    def series(self, hz: float = 5.0) -> dict:
        a = self._arr()
        if not len(a):
            return {"t": [], "main": [], "second": []}
        side, left = self.side(a), self.side(a) == "left"
        a = a[np.argsort(a[:, 0], kind="stable")]
        keep, last = [], -1e9
        for i, t in enumerate(a[:, 0]):
            if t - last >= 1.0 / hz:
                keep.append(i)
                last = t
        a = a[keep]
        if self.exercise == SQUAT:
            main, second = a[:, 9 if left else 10], a[:, 5]
        elif self.exercise == PUSHUP:
            main, second = a[:, 1 if left else 2], a[:, 12 if left else 13]
        else:
            main, second = a[:, 1 if left else 2], a[:, 5]
        num = lambda v: [None if not math.isfinite(x) else round(float(x), 1) for x in v]   # noqa: E731
        return {"t": [round(float(x), 2) for x in a[:, 0]], "main": num(main), "second": num(second)}

    def snapshot(self, with_series: bool = True) -> dict:
        d = [r["duration"] for r in self.records]
        rules = _rules(self.exercise)
        cues = {k: v["cue"] for k, v in rules.items()}
        out = {"exercise": self.exercise, "counts": self.counts(), "reps": self.records, "side": self.side(),
               "durations": {"avg": round(float(np.mean(d)), 2) if d else None,
                             "fastest": min(d) if d else None, "slowest": max(d) if d else None},
               "info": {**describe(self.exercise, rules), "cues": cues, "provisional": True}}
        if with_series:
            out["series"] = self.series()
        return out
