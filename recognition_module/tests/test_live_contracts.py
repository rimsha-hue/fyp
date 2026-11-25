"""Round trip (to_json -> JSON text -> from_json) for every message of src/live/contracts.py."""
import json

import numpy as np
import pytest

from src.live.contracts import (FeatureSample, FormResult, FrameSample, RecognitionEvent, RepCounterBase,
                                RepEvent, SetEvent, from_json)

rng = np.random.default_rng(0)


def roundtrip(msg):
    d = msg.to_json()
    text = json.dumps(d, allow_nan=False)            # strict JSON: no NaN, no numpy
    back = type(msg).from_json(json.loads(text))
    assert back.to_json() == d                        # stable after one rounding
    assert type(from_json(json.loads(text))) is type(msg)
    return back


def test_frame_sample():
    world = rng.normal(size=(33, 3)).astype(np.float32)
    world[5] = np.nan
    m = FrameSample(t=1.23456789, present=True, world=world, img=rng.random((33, 2)), vis=rng.random(33))
    b = roundtrip(m)
    assert b.t == 1.2346 and b.present
    assert np.isnan(b.world[5]).all()
    np.testing.assert_allclose(b.world[:5], world[:5], atol=6e-5)
    np.testing.assert_allclose(b.img, m.img, atol=6e-5)
    assert b.vis.shape == (33,)


def test_frame_sample_no_body():
    b = roundtrip(FrameSample(t=0.5, present=False))
    assert not b.present and b.world is None and b.img is None and b.vis is None


def test_feature_sample():
    f = rng.normal(size=128).astype(np.float32)
    b = roundtrip(FeatureSample(t=2.0, feat=f, model_version="final_a2:4bd0704b:6aa30435"))
    assert b.feat.shape == (128,) and b.model_version.startswith("final_a2:")
    np.testing.assert_allclose(b.feat, f, atol=6e-5)


def test_recognition_event():
    p = rng.random(10)
    p /= p.sum()
    b = roundtrip(RecognitionEvent(t=3.0, window=(1.0, 3.0), status="ok", raw_label="squat", probs=p,
                                   voted_label="squat", voted_conf=0.912345, stable=True, model_version="x"))
    assert b.window == (1.0, 3.0) and b.voted_conf == 0.9123 and b.stable
    np.testing.assert_allclose(b.probs, p, atol=6e-5)
    b2 = roundtrip(RecognitionEvent(t=3.5, window=(1.5, 3.5), status="no_body"))
    assert b2.probs is None and b2.raw_label is None
    with pytest.raises(ValueError):
        RecognitionEvent(t=0, window=(0, 0), status="maybe")


def test_set_event():
    b = roundtrip(SetEvent(kind="open", set_id=1, t=4.0, label="squat", label_conf=0.8, t_start=1.5,
                           reason="stable_label", periodicity=0.66667))
    assert b.kind == "open" and b.periodicity == 0.6667
    b2 = roundtrip(SetEvent(kind="close", set_id=1, t=9.0))
    assert np.isnan(b2.t_start) and np.isnan(b2.periodicity)
    with pytest.raises(ValueError):
        SetEvent(kind="pause", set_id=1, t=0)


def test_rep_event():
    b = roundtrip(RepEvent(set_id=1, rep_idx=3, t_start=4.1, t_peak=4.9, t_end=5.6, method="A",
                           confidence=0.7, partial=False, recount=True))
    assert (b.rep_idx, b.method, b.recount) == (3, "A", True)


def test_form_result():
    b = roundtrip(FormResult(set_id=1, rep_idx=3, rules=[("knee_valgus", "pass", 0.12345),
                                                        ("depth", "not_assessable", None)]))
    assert b.rules == [("knee_valgus", "pass", 0.1235), ("depth", "not_assessable", None)]
    with pytest.raises(ValueError):
        FormResult(set_id=1, rep_idx=0, rules=[("x", "ok", 1.0)])


def test_counter_base_is_abstract():
    with pytest.raises(TypeError):
        RepCounterBase()

    class Dummy(RepCounterBase):
        def start(self, set_event, history):
            self.n = 0

        def step(self, samples):
            return []

        def close(self):
            return []

    d = Dummy()
    d.start(SetEvent(kind="open", set_id=0, t=0.0), [])
    assert d.step([]) == [] and d.close() == []
