# Deepfake Detector: Face Extraction Foundation

Work by Mohit Kumar (dtmohit13) for the Tinkering Lab Deepfake Detection project.
The final goal is a web app that takes an image or short video and predicts
Real or AI-Manipulated with a confidence score, using pre-trained models.
This document tracks what has been built so far and is updated after each stage.

## Pipeline

Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images

## Progress

- [x] Image basics: load, BGR to RGB, resize, crop, tensor conversion
- [x] Video: read video properties, extract one frame every N seconds, save frames
- [ ] Face detection with MediaPipe (boxes, crop, save, handle "no face")
- [ ] Testing on multiple images and videos

## Libraries

- OpenCV: reading images and videos, colour conversion, resizing, saving files
- NumPy: images are stored as NumPy arrays
- Matplotlib: displaying images in notebooks
- MediaPipe: face detection (upcoming)
- PyTorch: only used for the tensor conversion, imported inside the function
  so the rest of the code runs without it

## Project structure

- `src/image_utils.py`: load_image, bgr_to_rgb, resize_image, crop_image, image_to_tensor
- `src/video_utils.py`: extract_frames, save_frames
- `notebooks/`: Colab notebooks (experiments)
- `app/`: web app (upcoming)
- `data/`: local test images and videos (not committed)
- `outputs/`: generated results

## Setup

```bash
git clone https://github.com/dtmohit13/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/deepfake-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to run

Put a test video at `data/sample_video.mp4`, then run from the project folder:

```bash
python -c "from src.video_utils import extract_frames, save_frames; frames, fps = extract_frames('data/sample_video.mp4'); save_frames(frames, 'outputs/frames')"
```

This keeps one frame per second and saves them as JPEG files in `outputs/frames/`.

## Notes

- OpenCV loads images as BGR; models and Matplotlib expect RGB, so we convert.
- Frames are sampled by time (every N seconds), not by a fixed frame count,
  so the spacing is the same for videos with different frame rates.