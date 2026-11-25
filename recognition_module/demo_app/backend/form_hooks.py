"""HOOK for later: form score %, body parts to highlight, form cues.

NOT implemented in this demo. The session calls `FORM_SCORER.score(...)` on
every prediction and puts the result in the "form" field of the WebSocket
message (currently always null). The frontend has a matching no-op hook
(`renderForm` in static/app.js) that would colour bones red and show cues.

To add form scoring later, implement a class with the same `score` signature
and assign it to FORM_SCORER. Expected return value:
    {"score": 0-100,
     "bad_joints": [MediaPipe landmark indices to draw red],
     "cue": "one short sentence"}
"""
from __future__ import annotations

import numpy as np


class FormScorer:
    def score(self, exercise: str | None, window: np.ndarray | None,
              world: np.ndarray | None) -> dict | None:
        """exercise: recognised/target class; window: the model input window
        (3, 4, T, V, 1) or None; world: latest (33, 3) world landmarks."""
        return None


FORM_SCORER = FormScorer()
