import numpy as np

from src.research.crop import (cut, fill_gaps, landmark_boxes, pick_pose, smooth_boxes,
                               square_crop, to_frame)


def test_square_crop_margin_gives_two_thirds():
    x0, y0, s = square_crop(np.array([100.0, 200.0, 40.0, 120.0]), margin=0.25)
    assert s == 180.0 and (x0, y0) == (10.0, 110.0)
    assert abs(120 / s - 2 / 3) < 1e-9


def test_fill_gaps_interpolates_and_holds_ends():
    x = np.array([[np.nan], [1.0], [np.nan], [3.0], [np.nan]])
    assert fill_gaps(x)[:, 0].tolist() == [1.0, 1.0, 2.0, 3.0, 3.0]


def test_smooth_boxes_removes_single_frame_spike():
    b = np.tile([50.0, 50.0, 20.0, 60.0], (31, 1))
    b[15] = [400.0, 400.0, 300.0, 300.0]
    assert np.allclose(smooth_boxes(b), b[0])


def test_landmark_boxes_pixels_and_absent():
    xy = np.array([[[0.1, 0.2], [0.3, 0.6]], [[0, 0], [0, 0]]], np.float32)
    b = landmark_boxes(xy, np.array([True, False]), W=100, H=200)
    assert np.allclose(b[0], [20, 80, 20, 80]) and np.isnan(b[1]).all()


def test_cut_and_to_frame_roundtrip_with_padding():
    W, H = 64, 48
    frame = np.zeros((H, W, 3), np.uint8)
    frame[30, 10] = 255                          # one marked pixel at (x=10, y=30)
    x0, y0, s = -8.0, 20.0, 40.0                 # crop partly outside the frame (left, bottom)
    c = cut(frame, x0, y0, s, out_size=40)       # no resize: 1 crop px = 1 frame px
    assert c.shape == (40, 40, 3)
    ys, xs = np.nonzero(c[..., 0])
    assert len(xs) == 1
    p = np.array([[(xs[0] + 0.5) / 40, (ys[0] + 0.5) / 40, 0.1]])
    back = to_frame(p, x0, y0, s, W, H)
    assert abs(back[0, 0] * W - 10.5) < 1e-6 and abs(back[0, 1] * H - 30.5) < 1e-6
    assert abs(back[0, 2] - 0.1 * 40 / W) < 1e-9


def test_pick_pose_prefers_centre():
    a = np.array([[0.0, 0.0], [0.2, 0.2]])
    b = np.array([[0.4, 0.3], [0.6, 0.7]])
    assert pick_pose([a, b]) == 1
