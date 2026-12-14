import cv2
import mediapipe as mp
from insightface.app import FaceAnalysis
from retinaface import RetinaFace

LOW = 0.05


def make_scrfd():
    app = FaceAnalysis(name="buffalo_l", root="models/insightface",
                       providers=["CPUExecutionProvider"],
                       allowed_modules=["detection"])
    app.prepare(ctx_id=0, det_thresh=LOW, det_size=(1280, 1280))

    def detect(img):
        out = []
        for f in app.get(img):
            x1, y1, x2, y2 = f.bbox
            out.append((x1, y1, x2 - x1, y2 - y1, float(f.det_score)))
        return out
    return detect


def make_retinaface():
    def detect(img):
        res = RetinaFace.detect_faces(img, threshold=LOW)
        out = []
        if isinstance(res, dict):
            for f in res.values():
                x1, y1, x2, y2 = f["facial_area"]
                out.append((x1, y1, x2 - x1, y2 - y1, float(f["score"])))
        return out
    return detect


def make_mediapipe():
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="models/blaze_face_full_range.tflite"),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=LOW,
    )
    detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        out = []
        for d in res.detections:
            b = d.bounding_box
            out.append((b.origin_x, b.origin_y, b.width, b.height, d.categories[0].score))
        return out
    return detect