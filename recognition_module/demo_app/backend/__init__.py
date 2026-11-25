"""Coach Vision live demo backend. Importing this package puts the repo root on
sys.path so the training modules (src.research.*, src.pipeline.*) can be reused."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "demo_app"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
