def read_wider_labels(label_path):
    labels = {}
    with open(label_path) as f:
        lines = [line.strip() for line in f if line.strip()]
    i = 0
    while i < len(lines):
        image_path = lines[i]
        n_faces = int(lines[i + 1])
        i += 2
        boxes = []
        for _ in range(max(n_faces, 1)):
            x, y, w, h, blur, expr, illum, invalid, occl, pose = map(int, lines[i].split())
            i += 1
            if n_faces > 0 and invalid == 0:
                boxes.append((x, y, w, h))
        labels[image_path] = boxes
    return labels