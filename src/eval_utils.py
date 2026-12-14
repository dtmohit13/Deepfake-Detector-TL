def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

def match(gt, preds, thr=0.5):
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4])
    taken = set()
    result = [None] * len(preds)
    for i in order:
        best, best_iou = None, thr
        for j, g in enumerate(gt):
            if j in taken:
                continue
            v = iou(preds[i][:4], g)
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            taken.add(best)
            result[i] = best
    return result