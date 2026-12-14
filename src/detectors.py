from retinaface import RetinaFace

THRESHOLD = 0.9
UPSCALE = 2


def make_retinaface(threshold=THRESHOLD):
    def detect(img):
        res = RetinaFace.detect_faces(img, threshold=threshold)
        out = []
        if isinstance(res, dict):
            for f in res.values():
                x1, y1, x2, y2 = f["facial_area"]
                out.append((x1, y1, x2 - x1, y2 - y1, float(f["score"])))
        return out
    return detect