# Deepfake Detector: Face Extraction Foundation

Work by dtmohit13 for the Tinkering Lab Deepfake Detection project.
The final goal is a web app that takes an image or short video and predicts
Real or AI-Manipulated with a confidence score, using pre-trained models.
This document tracks what has been built so far and is updated after each stage.

## Pipeline

Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images

## Progress

- [x] Image basics: load, BGR to RGB, resize, crop, tensor conversion
- [x] Video: read video properties, extract one frame every N seconds, save frames
- [x] Face detector selection (MediaPipe, SCRFD and RetinaFace compared). Final choice: RetinaFace
- [x] Face cropping with margin and "no face" handling (src/face_utils.py)
- [ ] Testing on multiple images and videos

## Face detector selection

Test data: WIDER FACE validation set (3226 images, 39123 labelled faces). A detected box counts as correct when it matches a labelled face by IoU. "Big" faces are 40 px or more in height (the 40 px limit is my own choice, not a standard). The dataset is not redistributed.

### MediaPipe (dropped)

Tested on the first 100 validation images. It found only 54.6% of big faces at its best setting (threshold 0.1, with 1768 wrong boxes), and 33.0% at 0.5. RetinaFace on the same run found 89.0% of big faces at 0.9. Dropped because it misses too many big faces at every threshold. Evidence: terminal output of that run (not saved as a file). In that output the speed column shows 0.00 for MediaPipe, which looks like a timing error, so MediaPipe speed is unknown.

### SCRFD vs RetinaFace (all 3226 images)

| Detector | Threshold | Big faces found | All faces found | Wrong boxes | Sec/img |
|---|---|---|---|---|---|
| SCRFD | 0.5 | 89.5% | 65.7% | 1259 | 0.18 |
| SCRFD | 0.6 | 84.7% | 56.7% | 437 | 0.18 |
| SCRFD | 0.9 | 3.7% | 1.2% | 0 | 0.18 |
| RetinaFace | 0.5 | 93.9% | 67.1% | 2017 | 0.50 |
| RetinaFace | 0.9 | 90.5% | 56.7% | 541 | 0.50 |

SCRFD at 0.1 found 95.1% of big faces but made 68944 wrong boxes. SCRFD is about 3x faster, but its recall collapses above 0.6. SCRFD was run at 1280x1280 input size. "Wrong boxes" is overstated, because real faces missing from the labels count as wrong.

### 2x upscaling test (RetinaFace, 100 random images, 1167 faces)

| Mode | Threshold | Big faces | Small faces | Wrong boxes |
|---|---|---|---|---|
| normal | 0.9 | 89.7% | 44.8% | 13 |
| 2x | 0.9 | 89.4% | 51.4% | 13 |

Speed test on 20 random images: normal 0.42 s per image, 2x 0.43 s per image. The 100-image table's speed column showed 0.44 s for both modes, so upscaling costs almost no extra time.

### Decision

RetinaFace, threshold 0.8, with 2x upscaling before detection. The comparison tables above only cover thresholds 0.5 and 0.9, so 0.8 was not benchmarked. The "about 90% of big faces" figure was measured at 0.9. RetinaFace finds far fewer wrong boxes than SCRFD, which matters because every wrong box would be sent to the classifier as a non-face. Limits: tested on WIDER FACE only, not on deepfake frames. RetinaFace still misses about half of the small faces. SCRFD's pretrained models are non-commercial research only. The RetinaFace weights licence is not checked yet. SCRFD and MediaPipe were removed from the project. Terminal output is the only record of these results.

## Face cropping

`src/face_utils.py` detects faces and crops them with a 20% margin around each box (detector boxes cut the forehead). If no face is found, it retries once with a 25% black border added around the image, which helps close-up faces. Known limit: the retry runs only when zero faces are found.

## Libraries

- OpenCV: reading images and videos, colour conversion, resizing, saving files
- NumPy: images are stored as NumPy arrays
- Matplotlib: displaying images in notebooks
- retina-face: face detection (RetinaFace)
- PyTorch: only used for the tensor conversion, imported inside the function
  so the rest of the code runs without it

## Project structure

- `src/image_utils.py`: load_image, bgr_to_rgb, resize_image, crop_image, image_to_tensor
- `src/video_utils.py`: extract_frames, save_frames
- `src/wider_utils.py`: read_wider_labels
- `src/eval_utils.py`: iou, match
- `src/detectors.py`: make_retinaface (THRESHOLD 0.8, UPSCALE 2)
- `src/face_utils.py`: crop_faces, add_margin (MARGIN 0.20)
- `notebooks/`: Colab notebooks (experiments)
- `app/`: web app (upcoming)
- `data/`: local test images and videos (not committed)
- `outputs/`: generated results (not committed)

## Setup

```bash
git clone https://github.com/dtmohit13/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/26114056-MohitKumar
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