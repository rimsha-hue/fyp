"""One set of one exercise: per-rep grading from derived per-frame numbers (no landmarks are stored), counts, report data.

All 10 exercises go through src/form_rules/grade.py; checks and limits: rules.yaml (provisional, not coach-certified).
Rep types: valid_full | form_failed (full range, a form check fails) | partial (full range not reached) | unverified.
The file keeps its old name because the curl set came first.
"""
from __future__ import annotations

import math

import numpy as np

from src.form_rules.engine import FormRuleEngine, MIN_VISIBILITY, _load_rules
from src.form_rules.grade import LEGS, MAIN, grade, known_at
from src.form_rules.measures import NAMES, empty_row, measure
from src.research.skeleton_layout import MP

NAN = float("nan")
COLS = ("t", "eL", "eR", "uL", "uR", "lean", "zL", "zR", "span",
        "kL", "kR", "ratio", "bL", "bR", "lzL", "lzR", "pL", "pR", "stance", "fL", "fR", "tr")           # knee angles, knee/ankle ratio, body line, leg z, knee past toe, stance width, elbow flare
BASE = len(COLS)
COLS = COLS + tuple(f"m_{n}" for n in NAMES)              # + every number of measures.py
_OLD = {"elbow_l": "eL", "elbow_r": "eR", "upper_l": "uL", "upper_r": "uR", "lean": "lean", "knee_l": "kL", "knee_r": "kR",
        "leg_l": "bL", "leg_r": "bR", "past_l": "pL", "past_r": "pR", "flare_l": "fL", "flare_r": "fR", "span": "span",
        "ratio": "ratio", "stance": "stance", "tr": "tr"}
COL = {**{n: BASE + i for i, n in enumerate(NAMES)}, **{n: COLS.index(o) for n, o in _OLD.items()}}     # name -> column
CURL, SQUAT, PUSHUP = "barbell_biceps_curl", "squat", "push_up"
TITLES = {"barbell_biceps_curl": "Bicep curl", "chest_fly_machine": "Chest fly machine", "deadlift": "Deadlift",
          "lateral_raise": "Lateral raise", "leg_raises": "Leg raises", "pull_up": "Pull-up", "push_up": "Push-up", "squat": "Squat",
          "tricep_dips": "Tricep dips", "tricep_pushdown": "Tricep pushdown"}
JOINT = {"elbow": "Elbow angle", "upper": "Upper arm to trunk", "c_arms": "Angle between the arms", "knee": "Knee angle",
         "hip": "Hip angle"}


def frame_row(t: float, present: bool, world, vis, img, aspect: float | None = None) -> tuple:
    """One frame -> derived numbers (NaN where a joint is not visible)."""
    if not present or world is None or vis is None:
        return (t,) + (NAN,) * (BASE - 1) + empty_row(t)
    world, vis = np.asarray(world, float), np.asarray(vis, float)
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
            nn(FormRuleEngine.torso_ratio(None if img is None else np.asarray(img, float), vis))) + measure(t, True, world, vis, img, aspect)


def near_side(a: np.ndarray, legs: bool = False) -> str:
    """Arm (or leg) nearer the camera (smaller z) over the given rows; left on a tie / no data."""
    zl, zr = (a[:, 14], a[:, 15]) if legs else (a[:, 6], a[:, 7])
    l = float(np.nanmedian(zl)) if np.isfinite(zl).any() else 1e9
    r = float(np.nanmedian(zr)) if np.isfinite(zr).any() else 1e9
    return "left" if l <= r else "right"


def _rules(exercise: str) -> dict:
    return _load_rules()["exercise"][exercise]


def describe(exercise: str, cfg: dict) -> dict:
    """Series labels, threshold lines and the rule text the page and the report show."""
    name, _ = MAIN[exercise]
    lines, text, body = [], [], exercise == PUSHUP
    second = [{"v": cfg["PU1"]["limit"], "label": "straight-body limit"}] if body else []
    for k, c in cfg.items():
        lim = f"{c['low']:g} to {c['high']:g}" if "low" in c else f"{'at most' if c['fails'] == 'above' else 'at least'} {c['limit']:.3g}"
        text.append(f"{k} {c['cue']}: {c['measure'].replace('_', ' ')} {lim}" + {"logged": " (logged only)", "trial": " (trial)"}.get(c.get("status"), ""))
        if c.get("status") == "logged" or "limit" not in c:
            continue
        line = {"v": c["limit"], "label": c["cue"].lower()}
        if (c["role"] == "range" and c["measure"].startswith(name)) or (name == "upper" and c["measure"] == "arm_height"):
            lines.append(line)
        elif c["measure"] == "lean_at_bottom" and not body:
            second.append({**line, "label": line["label"] + " (side view, at the bottom)"})
    return {"title": TITLES[exercise], "main": JOINT[name], "second": "Body line (shoulder-hip-ankle)" if body else "Trunk lean from vertical",
            "main_lines": lines, "second_lines": second,
            "rules": "; ".join(text)}


class CurlSet:
    """Everything one curl set needs: derived frame rows, rep records (regraded idempotently), report."""

    def __init__(self):
        self.rows: list = []
        self.reps: list = []            # [(start, peak|None, end)] as last given
        self.records: list = []
        self.final_count: int | None = None
        self.exercise = CURL
        self.arm: str | None = None     # "left" / "right": the side the rep counter follows; None = the side nearer the camera
        self._sig = None
        self._buf, self._n = np.full((256, len(COLS)), np.nan), 0
        self._graded: dict = {}         # (start, peak, end, side, exercise) -> record, so that only new reps are graded

    def add_frame(self, t, present, world, vis, img, aspect=None) -> tuple:
        """-> the frame's numbers of measures.py (for the rep counter)."""
        self.rows.append(frame_row(float(t), present, world, vis, img, aspect))
        return self.rows[-1][BASE:]

    def set_reps(self, reps: list, final_count: int | None = None) -> bool:
        """Replace the rep list (recounts/replacements overwrite, never add). True if anything changed."""
        # a rep may carry a 4th value: CycleCounter.returned, where its return ended
        reps = [(float(r[0]), None if r[1] is None else float(r[1]), float(r[2]), r[3] if len(r) > 3 else None) for r in reps]
        sig = (tuple(reps), final_count, len(self.rows) if final_count is not None else 0, self.arm, self.exercise)
        if sig == self._sig:
            return False
        self._sig, self.reps, self.final_count = sig, reps, final_count
        self.regrade()
        return True

    def _arr(self) -> np.ndarray:
        """All rows so far. Only the new ones are converted."""
        if len(self.rows) > len(self._buf):
            self._buf = np.concatenate([self._buf, np.full((len(self.rows) + 256, len(COLS)), np.nan)])
        for i in range(self._n, len(self.rows)):
            self._buf[i, :len(self.rows[i])] = self.rows[i]
        self._n = len(self.rows)
        return self._buf[:self._n]

    def side(self, a: np.ndarray | None = None) -> str:
        if self.arm:
            return self.arm
        a = self._arr() if a is None else a
        return near_side(a, legs=self.exercise in LEGS) if len(a) else "left"

    def _main(self, a: np.ndarray, side: str) -> np.ndarray:
        name, _ = MAIN[self.exercise]
        return a[:, COL[name if name in COL else f"{name}_{side[0]}"]]

    def _usual(self, recs: list) -> dict:
        """{(check, view): median of the earlier reps that passed it}, for the checks with `rise`."""
        out: dict = {}
        for k in (k for k, c in _rules(self.exercise).items() if "rise" in c):
            for r in recs:
                if r["checks"][k]["status"] == "pass":
                    out.setdefault((k, r["view"]), []).append(r["checks"][k]["value"])
        return {k: float(np.median(v)) for k, v in out.items()}

    def regrade(self) -> None:
        a = self._arr()
        a = a[np.argsort(a[:, 0], kind="stable")]       # frames can arrive out of order
        side = self.side(a)
        recs = []
        for i, (s, p, e, back) in enumerate(self.reps, 1):
            usual = self._usual(recs)
            key = (s, p, e, back, side, self.exercise, tuple(sorted(usual.items())))
            if key in self._graded:
                recs.append({**self._graded[key], "idx": i})
                continue
            w = a[(a[:, 0] >= s) & (a[:, 0] <= e)] if len(a) else a
            g = grade(self.exercise, w, side, COL, _rules(self.exercise), back, usual)
            if self.exercise == CURL and g["view"] in ("front", "diagonal"):
                g["view"] = "front_oblique"
            if p is None and len(w):
                name, end = MAIN[self.exercise]
                v = self._main(w, side) * (-1 if end == "min" else 1)
                if np.isfinite(v).any():
                    p = float(w[int(np.nanargmax(v)), 0])
            recs.append({"idx": i, "start": round(s, 2), "peak": None if p is None else round(p, 2),
                         "end": round(e, 2), "duration": round(e - s, 2), **g})
            self._graded[key] = recs[-1]
        self.records = recs

    def peek(self, start: float, peak: float, end: float) -> list:
        """Failed checks of a rep that is still going on, only those that are final at its peak."""
        rules = {k: c for k, c in _rules(self.exercise).items() if known_at(self.exercise, c) == "peak"}
        a = self._arr()
        if not rules or not len(a):
            return []
        a = a[np.searchsorted(a[:, 0], start - 1.0):]
        a = a[np.argsort(a[:, 0], kind="stable")]
        return grade(self.exercise, a[(a[:, 0] >= start) & (a[:, 0] <= end)], self.side(), COL, rules, usual=self._usual(self.records))["failed"]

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
        main = self._main(a, side)
        second = a[:, COL["leg_l" if left else "leg_r"]] if self.exercise == PUSHUP else a[:, COL["lean"]]
        num = lambda v: [None if not math.isfinite(x) else round(float(x), 1) for x in v]   # noqa: E731
        return {"t": [round(float(x), 2) for x in a[:, 0]], "main": num(main), "second": num(second)}

    def snapshot(self, with_series: bool = True) -> dict:
        d = [r["duration"] for r in self.records]
        rules = _rules(self.exercise)
        cues = {k: v["cue"] for k, v in rules.items()}
        out = {"exercise": self.exercise, "counts": self.counts(), "reps": self.records, "side": self.side(),
               "durations": {"avg": round(float(np.mean(d)), 2) if d else None,
                             "fastest": min(d) if d else None, "slowest": max(d) if d else None},
               "info": {**describe(self.exercise, rules), "cues": cues, "provisional": True,
                        "trial": [k for k, v in rules.items() if v.get("status") == "trial"],
                        "logged": [k for k, v in rules.items() if v.get("status") == "logged"]}}
        own = {k for k, v in rules.items() if "own" in v}
        if self.records and out["info"]["main_lines"]:         # the line this set was judged by, not the general one
            for line in out["info"]["main_lines"]:
                for k in own:
                    th = self.records[-1]["checks"][k]["threshold"]
                    if line["label"] == cues[k].lower() and isinstance(th, (int, float)):
                        line["v"] = th
        if with_series:
            out["series"] = self.series()
        return out
