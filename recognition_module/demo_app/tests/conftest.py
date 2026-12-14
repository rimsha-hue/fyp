import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Every test module here runs the real models on local dev data (skeletons, frames, videos), which
# is not shipped. Without it, the modules are not collected (they read files at import time).
NEEDS = [REPO / "results/final_b1/final_b1_s0_last.pt", REPO / "results/final_b1/final_b1_s1_last.pt",
         REPO / "results/final_a2/final_a2_s0_last.pt", REPO / "results/final_a2/final_a2_s1_last.pt",
         REPO / "models/pose_landmarker_heavy.task", REPO / "data/processed/skeletons_v2_dev_v3",
         REPO / "data/processed/frames", REPO / "data/raw/videos"]
MISSING = [str(p.relative_to(REPO)) for p in NEEDS if not p.exists()]
collect_ignore = ["test_app_ws.py", "test_parity.py", "test_final_a2_parity.py", "test_not_moving.py",
                  "test_session.py"] if MISSING else []
if MISSING:
    print(f"\n[demo_app/tests] skipped: missing {', '.join(MISSING)} (see docs/SETUP.md)")
