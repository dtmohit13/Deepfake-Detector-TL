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