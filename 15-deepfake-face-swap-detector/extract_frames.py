"""Extract sampled frames from a video into an output directory."""
import argparse
from pathlib import Path

import cv2


def extract_frames(video_path: str | Path, output_dir: str | Path,
                   frame_interval: int = 15, max_frames: int = 500) -> list[Path]:
    video_path, output_dir = Path(video_path), Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if frame_interval <= 0 or max_frames <= 0:
        raise ValueError("frame_interval and max_frames must be positive")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    saved, index = [], 0
    try:
        while len(saved) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % frame_interval == 0:
                destination = output_dir / f"frame_{index:08d}.jpg"
                if not cv2.imwrite(str(destination), frame):
                    raise OSError(f"Could not write frame: {destination}")
                saved.append(destination)
            index += 1
    finally:
        capture.release()
    if not saved:
        raise ValueError(f"No frames extracted from: {video_path}")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()
    paths = extract_frames(args.video, args.output, args.interval, args.max_frames)
    print(f"Extracted {len(paths)} frames to {args.output}")
