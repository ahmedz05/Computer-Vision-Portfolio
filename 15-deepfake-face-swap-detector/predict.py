import argparse
import json

from deepfake_detector.recognition import load_detector, predict_image, predict_video


def main():
    parser = argparse.ArgumentParser(description="Predict whether an image or video is manipulated")
    parser.add_argument("input", help="Path to an image or video")
    parser.add_argument("--checkpoint", default="models/deepfake_mobilenetv3.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frame-interval", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=100)
    args = parser.parse_args()
    model, device, _ = load_detector(args.checkpoint, args.device)
    suffix = __import__("pathlib").Path(args.input).suffix.lower()
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if suffix in video_extensions:
        result = predict_video(model, args.input, device, args.frame_interval, args.max_frames)
    else:
        result = predict_image(model, args.input, device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
