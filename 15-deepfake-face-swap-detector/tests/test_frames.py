import cv2
import numpy as np
import pytest

from extract_frames import extract_frames


def make_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("OpenCV video writer codec unavailable")
    for value in (40, 80, 120, 160, 200):
        writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    writer.release()


def test_extract_frames(tmp_path):
    video = tmp_path / "sample.avi"
    make_video(video)
    paths = extract_frames(video, tmp_path / "frames", frame_interval=2)
    assert len(paths) == 3
    assert all(path.is_file() for path in paths)


def test_extract_frames_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "missing.avi", tmp_path / "out")


def test_extract_frames_invalid_interval(tmp_path):
    video = tmp_path / "sample.avi"
    make_video(video)
    with pytest.raises(ValueError):
        extract_frames(video, tmp_path / "frames", frame_interval=0)
