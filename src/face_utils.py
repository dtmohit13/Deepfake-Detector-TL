import cv2
from src.detectors import make_retinaface, UPSCALE

MARGIN = 0.20
PAD = 0.25

_detect = make_retinaface()


def _run(img_bgr, scale):
    big = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC)
    boxes = []
    for x, y, w, h, s in _detect(big):
        boxes.append((x / scale, y / scale, w / scale, h / scale, s))
    return boxes


def _run_padded(img_bgr, pad=PAD):
    p = int(pad * img_bgr.shape[1])
    padded = cv2.copyMakeBorder(img_bgr, p, p, p, p,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    boxes = []
    for x, y, w, h, s in _detect(padded):
        boxes.append((x - p, y - p, w, h, s))
    return boxes


def detect_faces(img_bgr):
    boxes = _run(img_bgr, UPSCALE)
    if not boxes:
        boxes = _run_padded(img_bgr)
    return boxes


def add_margin(box, img_shape, margin=MARGIN):
    x, y, w, h = box
    height, width = img_shape[:2]
    x1 = max(0, int(x - margin * w))
    y1 = max(0, int(y - margin * h))
    x2 = min(width, int(x + w + margin * w))
    y2 = min(height, int(y + h + margin * h))
    return x1, y1, x2, y2


def crop_faces(img_bgr, margin=MARGIN):
    results = []
    for x, y, w, h, score in detect_faces(img_bgr):
        x1, y1, x2, y2 = add_margin((x, y, w, h), img_bgr.shape, margin)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = img_bgr[y1:y2, x1:x2]
        results.append((crop, (int(x), int(y), int(w), int(h)), score))
    return results