"""Red lines on the set graphs (limits, faulty reps) and the steadied drawing of the skeleton."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from demo_app.backend.curl_report import chart
from src.form_rules.curl import _rules, describe

ROOT = Path(__file__).resolve().parents[1]


def test_limits_drawn_on_the_graphs():
    d = {e: describe(e, _rules(e)) for e in ("squat", "lateral_raise", "push_up", "barbell_biceps_curl")}
    assert [x["v"] for x in d["squat"]["second_lines"]] == [_rules("squat")["SQ3"]["limit"]]
    assert [x["v"] for x in d["lateral_raise"]["main_lines"]] == [_rules("lateral_raise")["LR1"]["limit"]]
    assert len(d["push_up"]["second_lines"]) == 1 and len(d["barbell_biceps_curl"]["main_lines"]) == 2


def test_faulty_reps_get_a_red_line():
    reps = [{"idx": 1, "start": 0, "peak": 1, "end": 2, "type": "valid_full", "failed": []},
            {"idx": 2, "start": 2, "peak": 3, "end": 4, "type": "form_failed", "failed": ["SQ5"]}]
    svg = chart("x", [0, 1, 2, 3, 4], [170, 90, 170, 90, 170], reps, [])
    assert svg.count('class="flag"') == 1 and "#2</text>" in svg


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_skeleton_steady():
    js = """
const D = require(process.argv[1]), f = D.steady(), out = {};
const at = (x) => { const p = Array.from({length: 33}, () => [0.5, 0.5]);
  p[11] = [0.45, 0.2]; p[12] = [0.55, 0.2]; p[23] = [0.45, 0.5]; p[24] = [0.55, 0.5]; p[25] = [x, 0.7]; p[26] = [0.8, 0.7]; return p; };
const go = (i, x, v) => f({img: at(x), vis: Array(33).fill(v)}, i / 15, 1);
for (let i = 0; i < 10; i++) go(i, 0.45, 0.9);
out.spike = go(10, 0.1, 0.9).img[25][0];                 // one bad frame
out.after = go(11, 0.45, 0.9).img[25][0];
let p; for (let i = 12; i < 30; i++) p = go(i, 0.1, 0.9);   // it stays there
out.moved = p.img[25][0];
out.flick = go(30, 0.1, 0.45).show[25];
console.log(JSON.stringify(out));"""
    r = subprocess.run(["node", "-e", js, str(ROOT / "demo_app/static/draw.js")], capture_output=True, text=True, check=True)
    o = json.loads(r.stdout)
    assert abs(o["spike"] - 0.45) < 0.01 and abs(o["after"] - 0.45) < 0.01
    assert abs(o["moved"] - 0.1) < 0.02 and o["flick"] is True
