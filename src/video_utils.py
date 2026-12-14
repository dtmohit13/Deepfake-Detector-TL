"""Video helpers: reading a video and extracting frames."""

import os
import cv2


def extract_frames(video_path, every_seconds=1.0):
    """Keep one frame every `every_seconds`. Returns ([(frame_number, BGR frame), ...], fps)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps * every_seconds))

    frames = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            frames.append((index, frame))
        index += 1

    cap.release()
    return frames, fps


def save_frames(frames, out_dir, prefix="frame"):
    """Save (frame_number, BGR frame) pairs as JPEG files. Returns the list of saved paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for index, frame in frames:
        path = os.path.join(out_dir, f"{prefix}_{index:05d}.jpg")
        cv2.imwrite(path, frame)
        paths.append(path)
    return paths