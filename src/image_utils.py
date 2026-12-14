"""Basic image helpers: loading, colour conversion, resizing, cropping, tensors."""

import cv2

def load_image(path):
    """Read an image from disk. Returns a BGR NumPy array (height, width, 3)."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image

def bgr_to_rgb(image):
    """OpenCV loads BGR; models and Matplotlib expect RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def resize_image(image, size=(224, 224)):
    """Resize to size = (width, height)."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

def crop_image(image, x1, y1, x2, y2):
    """Crop a rectangle. NumPy order is [rows (y), columns (x)]."""
    return image[y1:y2, x1:x2]

def image_to_tensor(image_rgb):
    """RGB uint8 array (H, W, 3) -> float tensor (1, 3, H, W), values 0 to 1."""
    import torch  # imported here so this file works without PyTorch installed

    tensor = torch.from_numpy(image_rgb).float() / 255.0
    return tensor.permute(2, 0, 1).unsqueeze(0)