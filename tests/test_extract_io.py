import cv2
import numpy as np

from strokesense.pose.extract import load_npz, read_video, save_npz, select_person


def test_read_video_and_npz_roundtrip(tmp_path):
    p = tmp_path / "clip.avi"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 18.0, (64, 48))
    for i in range(12):
        wr.write(np.full((48, 64, 3), i * 10, np.uint8))
    wr.release()
    v = read_video(p)
    assert len(v.frames) == 12 and (v.width, v.height) == (64, 48)
    assert abs(v.fps - 18.0) < 0.5
    res = {"kp": np.random.rand(12, 17, 3).astype(np.float32), "box": np.zeros((12, 4), np.float32)}
    out = tmp_path / "kp" / "x.npz"
    save_npz(out, res, v, "rtmpose", "raw/clip.avi", 123)
    z = load_npz(out)
    np.testing.assert_array_equal(z["kp"], res["kp"])
    assert str(z["estimator"]) == "rtmpose" and int(z["src_size"]) == 123
    assert not list(out.parent.glob("*.tmp.npz"))


def test_select_person_prefers_largest_then_tracks_overlap():
    big, small = [0, 0, 100, 200], [300, 0, 340, 60]
    first = select_person(np.array([small, big]), None)
    assert list(first) == big
    # next frame the feeder (small) is bigger than a partly-detected hitter, but overlap wins
    hitter_shifted, feeder_big = [5, 5, 60, 150], [300, 0, 450, 300]
    nxt = select_person(np.array([feeder_big, hitter_shifted]), first)
    assert list(nxt) == hitter_shifted
    assert select_person(np.zeros((0, 4)), first) is None
