"""Feature-gated rule-based form hook for the live demo."""
from __future__ import annotations

import os

import numpy as np

from src.form_rules.engine import FormRuleEngine
from src.live.contracts import FormResult


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def form_flag_on() -> bool:
    return _on("COACH_FORM")


def cycles_flag_on() -> bool:
    """COACH_REPS_CYCLES=0 goes back to the earlier counters. Default on."""
    return os.environ.get("COACH_REPS_CYCLES", "1").strip().lower() not in ("0", "false", "no", "off")


class FormScorer:
    def score(self, exercise: str | None, window: np.ndarray | None,
              world: np.ndarray | None) -> dict | None:
        """exercise: recognised/target class; window: the model input window
        (3, 4, T, V, 1) or None; world: latest (33, 3) world landmarks."""
        return None

    def score_rep(self, set_id: int, rep_idx: int, exercise: str | None,
                  frames: list, recognition_status: str = "ok",
                  recognition_confidence: float = 1.0) -> dict | None:
        return None

    def score_live(self, set_id: int, exercise: str | None,
                   frames: list, recognition_status: str = "ok",
                   recognition_confidence: float = 1.0) -> dict | None:
        return None


class RuleFormScorer(FormScorer):
    def __init__(self):
        self.engine = FormRuleEngine()

    def score_rep(self, set_id: int, rep_idx: int, exercise: str | None,
                  frames: list, recognition_status: str = "ok",
                  recognition_confidence: float = 1.0) -> dict | None:
        if exercise not in self.engine.rules:
            return None
        rules = self.engine.evaluate_rep(
            exercise,
            frames,
            recognition_status=recognition_status,
            recognition_confidence=recognition_confidence,
        )
        if not rules:
            return None
        return FormResult(set_id=set_id, rep_idx=rep_idx, rules=rules).to_json()

    def score_live(self, set_id: int, exercise: str | None,
                   frames: list, recognition_status: str = "ok",
                   recognition_confidence: float = 1.0) -> dict | None:
        if exercise not in self.engine.rules:
            return None
        rules = self.engine.evaluate_rep(
            exercise,
            frames,
            recognition_status=recognition_status,
            recognition_confidence=recognition_confidence,
        )
        if not rules:
            return None
        return FormResult(set_id=set_id, rep_idx=0, rules=rules).to_json()


FORM_SCORER = RuleFormScorer() if _on("COACH_FORM") else FormScorer()
