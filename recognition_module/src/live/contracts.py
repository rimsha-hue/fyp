"""Messages between recognition (Rimsha), the rep counters / form rules (Mudassir) and the app (Ali).

Design note rep_counting_design.md v2, section 5. All times are the capture time of the frame, in seconds.

    FrameSample(t, present, world[33,3], img[33,2], vis[33])                  every frame
    FeatureSample(t, feat[C], model_version)                                  per GCN time step (~7.5 Hz)
    RecognitionEvent(t, window=(t0,t1), status, raw_label, probs[10],
                     voted_label, voted_conf, stable, model_version)          every 0.5 s
    SetEvent(kind, set_id, t, label, label_conf, t_start, reason, periodicity)
    RepEvent(set_id, rep_idx, t_start, t_peak, t_end, method, confidence, partial, recount)
    FormResult(set_id, rep_idx, rules=[(rule_id, "pass"|"fail"|"not_assessable", value)])

Every class has to_json() -> dict (JSON-safe: numpy -> lists, floats rounded to 4 decimals, NaN -> null,
plus a "type" field) and from_json(dict) -> instance. A trace file (scripts/export_trace.py) is one
to_json() dict per line.

Every counter (A, A-raw, B, D) implements RepCounterBase, so swapping counters is one config line.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, Optional

import numpy as np

DECIMALS = 4
RECOGNITION_STATUS = ("ok", "uncertain", "not_moving", "no_body", "warming")
SET_KINDS = ("open", "relabel", "close")
RULE_STATUS = ("pass", "fail", "not_assessable")


def jsonable(v: Any) -> Any:
    """numpy / float -> plain JSON values: arrays -> nested lists, floats rounded, NaN/inf -> None."""
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return round(f, DECIMALS) if math.isfinite(f) else None
    return v


def _array(v, shape=None) -> Optional[np.ndarray]:
    """JSON list -> float32 array (None entries -> NaN); None stays None."""
    if v is None:
        return None
    a = np.array(v, dtype=object)
    a = np.where(a == None, np.nan, a).astype(np.float32)   # noqa: E711 (element-wise)
    if shape is not None and a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    return a


def _float(v) -> float:
    return float("nan") if v is None else float(v)


class _Message:
    TYPE: ClassVar[str] = ""

    def to_json(self) -> dict:
        d = {"type": self.TYPE}
        for f in fields(self):
            d[f.name] = jsonable(getattr(self, f.name))
        return d

    @classmethod
    def _check_type(cls, d: dict) -> dict:
        t = d.get("type", cls.TYPE)
        if t != cls.TYPE:
            raise ValueError(f"{cls.__name__}.from_json got type {t!r}")
        return d


@dataclass
class FrameSample(_Message):
    TYPE: ClassVar[str] = "frame"
    t: float
    present: bool
    world: Optional[np.ndarray] = None    # (33, 3) MediaPipe world landmarks, metres
    img: Optional[np.ndarray] = None      # (33, 2) normalised image x, y
    vis: Optional[np.ndarray] = None      # (33,) visibility

    @classmethod
    def from_json(cls, d: dict) -> "FrameSample":
        d = cls._check_type(d)
        return cls(t=_float(d["t"]), present=bool(d["present"]),
                   world=_array(d.get("world"), (33, 3)), img=_array(d.get("img"), (33, 2)),
                   vis=_array(d.get("vis"), (33,)))


@dataclass
class FeatureSample(_Message):
    TYPE: ClassVar[str] = "feature"
    t: float
    feat: np.ndarray                      # (C,) GCN feature of one time step
    model_version: str = ""

    @classmethod
    def from_json(cls, d: dict) -> "FeatureSample":
        d = cls._check_type(d)
        return cls(t=_float(d["t"]), feat=_array(d["feat"]), model_version=str(d.get("model_version", "")))


@dataclass
class RecognitionEvent(_Message):
    TYPE: ClassVar[str] = "recognition"
    t: float
    window: tuple                         # (t0, t1) of the classified window
    status: str                           # one of RECOGNITION_STATUS
    raw_label: Optional[str] = None
    probs: Optional[np.ndarray] = None    # (num_classes,) of this window (None unless status ok/uncertain)
    voted_label: Optional[str] = None
    voted_conf: float = 0.0
    stable: bool = False
    model_version: str = ""

    def __post_init__(self):
        if self.status not in RECOGNITION_STATUS:
            raise ValueError(f"status {self.status!r} not in {RECOGNITION_STATUS}")

    @classmethod
    def from_json(cls, d: dict) -> "RecognitionEvent":
        d = cls._check_type(d)
        return cls(t=_float(d["t"]), window=tuple(_float(x) for x in d["window"]), status=d["status"],
                   raw_label=d.get("raw_label"), probs=_array(d.get("probs")),
                   voted_label=d.get("voted_label"), voted_conf=_float(d.get("voted_conf", 0.0)),
                   stable=bool(d.get("stable", False)), model_version=str(d.get("model_version", "")))


@dataclass
class SetEvent(_Message):
    TYPE: ClassVar[str] = "set"
    kind: str                             # one of SET_KINDS
    set_id: int
    t: float
    label: Optional[str] = None
    label_conf: float = 0.0
    t_start: float = float("nan")
    reason: str = ""
    periodicity: float = float("nan")

    def __post_init__(self):
        if self.kind not in SET_KINDS:
            raise ValueError(f"kind {self.kind!r} not in {SET_KINDS}")

    @classmethod
    def from_json(cls, d: dict) -> "SetEvent":
        d = cls._check_type(d)
        return cls(kind=d["kind"], set_id=int(d["set_id"]), t=_float(d["t"]), label=d.get("label"),
                   label_conf=_float(d.get("label_conf", 0.0)), t_start=_float(d.get("t_start")),
                   reason=str(d.get("reason", "")), periodicity=_float(d.get("periodicity")))


@dataclass
class RepEvent(_Message):
    TYPE: ClassVar[str] = "rep"
    set_id: int
    rep_idx: int
    t_start: float
    t_peak: float
    t_end: float
    method: str
    confidence: float = float("nan")
    partial: bool = False
    recount: bool = False                 # True = replaces an earlier event with the same rep_idx

    @classmethod
    def from_json(cls, d: dict) -> "RepEvent":
        d = cls._check_type(d)
        return cls(set_id=int(d["set_id"]), rep_idx=int(d["rep_idx"]), t_start=_float(d["t_start"]),
                   t_peak=_float(d["t_peak"]), t_end=_float(d["t_end"]), method=str(d["method"]),
                   confidence=_float(d.get("confidence")), partial=bool(d.get("partial", False)),
                   recount=bool(d.get("recount", False)))


@dataclass
class FormResult(_Message):
    TYPE: ClassVar[str] = "form"
    set_id: int
    rep_idx: int
    rules: list = field(default_factory=list)   # [(rule_id, status, value)]

    def __post_init__(self):
        self.rules = [tuple(r) for r in self.rules]
        for r in self.rules:
            if len(r) != 3 or r[1] not in RULE_STATUS:
                raise ValueError(f"bad rule entry {r!r}")

    @classmethod
    def from_json(cls, d: dict) -> "FormResult":
        d = cls._check_type(d)
        return cls(set_id=int(d["set_id"]), rep_idx=int(d["rep_idx"]),
                   rules=[(str(a), str(b), None if c is None else float(c)) for a, b, c in d["rules"]])


MESSAGE_TYPES = {c.TYPE: c for c in (FrameSample, FeatureSample, RecognitionEvent, SetEvent, RepEvent,
                                     FormResult)}


def from_json(d: dict):
    """Any message dict (with its "type") -> the matching instance."""
    return MESSAGE_TYPES[d["type"]].from_json(d)


class RepCounterBase(abc.ABC):
    """Interface of every rep counter (A, A-raw, B, D).

    start(set_event, history): a set was opened; `history` = the samples buffered since the set's t_start
        (FrameSample / FeatureSample, oldest first), so reps done before the label settled are not lost.
        Reps found in the history are returned by the next step() call.
    step(samples): new samples since the last call -> newly confirmed (or recounted) RepEvents.
    close(): the set ended -> any last RepEvents (e.g. a final rep confirmed only by the end of the set).
    """

    name: str = "base"

    @abc.abstractmethod
    def start(self, set_event: SetEvent, history: list) -> None:
        ...

    @abc.abstractmethod
    def step(self, samples: list) -> list:
        ...

    @abc.abstractmethod
    def close(self) -> list:
        ...
