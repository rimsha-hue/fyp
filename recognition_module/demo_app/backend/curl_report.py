"""Self-contained HTML report of one set (summary cards, main-joint and trunk charts against their
thresholds, per-rep table). Derived numbers only: no video, no landmarks. Thresholds are provisional, not coach-certified.
Saved next to the run logs; the page shows it in a frame and offers it as a download."""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

from demo_app.backend import REPO

DIR = REPO / "workdir/run_logs"
NAME = re.compile(r"curl_report_[0-9]{8}_[0-9]{6}_[0-9]{6}\.html")
LABEL = {"valid_full": "Valid full", "form_failed": "Full, form fault", "partial": "Wrong range (not counted)", "unverified": "Not checked"}
COLOR = {"valid_full": "#2e9e5b", "form_failed": "#d98a00", "partial": "#7a869a", "unverified": "#b0b8c4"}


def chart(title: str, t: list, y: list, reps: list, lines: list, unit: str = "deg") -> str:
    """Inline SVG line chart; `lines` = [(value, label)] thresholds; rep spans shaded by type;
    a red upright line with the rep number at every rep with a form fault."""
    W, H, L, B = 640, 190, 40, 22
    pts = [(a, b) for a, b in zip(t, y) if b is not None]
    if len(pts) < 2:
        return f"<h3>{title}</h3><p class=m>No data</p>"
    t0, t1 = pts[0][0], pts[-1][0]
    vals = [b for _, b in pts] + [v for v, _ in lines]
    lo, hi = min(vals) - 5, max(vals) + 5
    X = lambda v: L + (v - t0) / max(t1 - t0, 1e-6) * (W - L - 8)      # noqa: E731
    Y = lambda v: 8 + (hi - v) / max(hi - lo, 1e-6) * (H - B - 8)      # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}">']
    for r in reps:
        o.append(f'<rect x="{X(r["start"]):.1f}" y="8" width="{max(X(r["end"]) - X(r["start"]), 1):.1f}" '
                 f'height="{H - B - 8}" fill="{COLOR[r["type"]]}" opacity=".16"/>')
    for r in reps:
        if r.get("failed"):
            x = X(r["peak"] if r.get("peak") is not None else (r["start"] + r["end"]) / 2)
            o.append(f'<line class="flag" x1="{x:.1f}" x2="{x:.1f}" y1="8" y2="{H - B}" stroke="#e02020" stroke-width="1.8"/>'
                     f'<text x="{x + 3:.1f}" y="{H - B - 4}" font-size="10" font-weight="600" fill="#e02020">#{r["idx"]}</text>')
    for v, lab in lines:
        o.append(f'<line x1="{L}" x2="{W - 8}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#c0392b" stroke-dasharray="5 4"/>'
                 f'<text x="{W - 10}" y="{Y(v) - 3:.1f}" font-size="10" text-anchor="end" fill="#c0392b">{lab} {v:.0f}</text>')
    o.append(f'<polyline fill="none" stroke="#2457c5" stroke-width="1.6" points="'
             + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts) + '"/>')
    o.append(f'<line x1="{L}" x2="{L}" y1="8" y2="{H - B}" stroke="#999"/><line x1="{L}" x2="{W - 8}" y1="{H - B}" y2="{H - B}" stroke="#999"/>')
    o.append(f'<text x="4" y="14" font-size="10" fill="#555">{hi:.0f}{unit}</text><text x="4" y="{H - B}" font-size="10" fill="#555">{lo:.0f}</text>')
    o.append(f'<text x="{L}" y="{H - 6}" font-size="10" fill="#555">{t0:.0f}s</text><text x="{W - 8}" y="{H - 6}" font-size="10" text-anchor="end" fill="#555">{t1:.0f}s</text></svg>')
    return f"<h3>{title}</h3>" + "".join(o)


def render(c: dict, meta: dict | None = None) -> str:
    n, info, d = c["counts"], c["info"], c["durations"]
    cue = info["cues"]
    cards = "".join(f'<div class=card><b>{n[k]}</b><span>{LABEL[k]}</span></div>' for k in LABEL)
    fmt = lambda v: "-" if v is None else f"{v:g}"      # noqa: E731
    cards += (f'<div class=card><b>{fmt(d["avg"])} s</b><span>Average rep</span></div>'
              f'<div class=card><b>{fmt(d["fastest"])} / {fmt(d["slowest"])} s</b><span>Fastest / slowest</span></div>')
    s = c.get("series") or {"t": [], "main": [], "second": []}
    rows = []
    for r in c["reps"]:
        trial = set(info.get("trial", []))
        short = {k: f" ({v['value']:.0f}\u00b0, your straight arm {v['own']:.0f}\u00b0)" for k, v in r["checks"].items() if v.get("own")}
        failed = ", ".join(cue.get(k, k) + short.get(k, "") + (" (trial)" if k in trial else "") for k in r.get("failed", [])) or ("-" if r["type"] != "unverified" else "not enough data")
        na = [k for k, v in r["checks"].items() if v["status"] == "not_assessable"]
        noted = [cue.get(k, k) for k, v in r["checks"].items() if v.get("logged") and v["status"] == "fail"]
        if noted:
            failed += f" [noted, not validated: {', '.join(noted)}]"
        rows.append(f'<tr class="{r["type"]}"><td>{r["idx"]}</td><td>{LABEL[r["type"]]}</td><td>{r["duration"]:g}</td>'
                    f'<td>{fmt(r["top"])} / {fmt(r["bottom"])}</td><td>{fmt(r["rom"])}</td><td>{html.escape(failed)}</td>'
                    f'<td>{r["view"].replace("_", "-")}</td><td>{", ".join(na) or "-"}</td></tr>')
    extra = n["unverified"] - sum(1 for r in c["reps"] if r["type"] == "unverified")
    if extra > 0:
        rows.append(f'<tr class=unverified><td>+{extra}</td><td>Unverified</td><td colspan=6>counted by the angle fallback, no rep boundaries, so not form-checked</td></tr>')
    lines = lambda ls: [(x["v"], x["label"]) for x in ls]      # noqa: E731
    elbow = chart(info["main"] + " (shaded = rep, by type; red line = rep with a fault, see the table)", s["t"], s["main"], c["reps"], lines(info["main_lines"]))
    lean = chart(info["second"], s["t"], s["second"], c["reps"], lines(info["second_lines"]))
    when = (meta or {}).get("saved") or datetime.now().isoformat(timespec="seconds")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{info["title"]} set report</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px;color:#1d2433;max-width:760px}}h1{{font-size:20px;margin:0 0 4px}}h3{{font-size:14px;margin:18px 0 4px}}
.m{{color:#667}}.cards{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}}.card{{background:#f3f5f9;border-radius:8px;padding:8px 12px;min-width:92px}}
.card b{{display:block;font-size:20px}}.card span{{font-size:12px;color:#556}}table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{border-bottom:1px solid #e1e5ec;padding:4px 6px;text-align:left}}tr.valid_full td:nth-child(2){{color:#2e9e5b;font-weight:600}}
tr.form_failed td:nth-child(2){{color:#d98a00;font-weight:600}}tr.partial td:nth-child(2){{color:#7a869a;font-weight:600}}</style></head><body>
<h1>{info["title"]} set report</h1><p class=m>{html.escape(when)}. Thresholds are provisional experimental values, not coach-certified: {info["rules"]}.
Valid reps reach the depth/range limit and pass every assessable check; a rep that clearly misses it (too short, or a lateral raise above the shoulders) is not counted. Lowering is judged against your own straight arm in this set. Derived numbers only; no video or landmarks are stored.</p>
<div class=cards>{cards}</div>{elbow}{lean}
<h3>Reps</h3><table><tr><th>#</th><th>Type</th><th>Duration (s)</th><th>Min / max joint angle (&deg;)</th><th>ROM (&deg;)</th><th>Failed checks</th><th>View</th><th>Not assessable</th></tr>{"".join(rows)}</table>
</body></html>"""


def save(summary: dict) -> str:
    DIR.mkdir(parents=True, exist_ok=True)
    name = f"curl_report_{datetime.now():%Y%m%d_%H%M%S_%f}.html"
    (DIR / name).write_text(render(summary["curl"]), encoding="utf-8")
    return name


def find(name: str) -> Path | None:
    p = DIR / name
    return p if NAME.fullmatch(name) and p.is_file() else None
