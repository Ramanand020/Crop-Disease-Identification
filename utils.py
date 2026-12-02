import cv2
import numpy as np
from PIL import Image

from config import MODEL_INPUT_SHAPE


def preprocess_image(image: Image.Image):
    """
    Prepare a PIL image for the disease model.

    The model (see train.py / Colab notebook) contains its own rescaling layer,
    so it expects RAW RGB pixel values in 0-255, shape [1, 224, 224, 3].
    Do NOT convert to BGR, blur, or divide by 255 here - any of those makes the
    input different from what the model saw during training.
    """
    img = image.convert("RGB").resize(MODEL_INPUT_SHAPE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)  # RGB, 0-255
    return np.expand_dims(arr, axis=0)


def validate_image_quality(image: Image.Image) -> tuple[bool, str]:
    """
    Basic checks: brightness, blur, and green/yellow plant colour dominance.
    Returns (True, "Valid") or (False, "reason").
    """
    img_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    mean_brightness = np.mean(gray)
    if mean_brightness < 30:
        return False, "Image is too dark. Please upload a better lit photo."
    if mean_brightness > 225:
        return False, "Image is overexposed (too bright). Please adjust lighting."

    if cv2.Laplacian(gray, cv2.CV_64F).var() < 50:
        return False, "Image is too blurry. Please upload a clear, focused photo."

    img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    green_mask = cv2.inRange(img_hsv, np.array([25, 40, 40]), np.array([90, 255, 255]))
    yellow_mask = cv2.inRange(img_hsv, np.array([15, 50, 50]), np.array([30, 255, 255]))
    total_pixels = img_array.shape[0] * img_array.shape[1]
    if total_pixels == 0:
        return False, "Invalid image size."

    ratio = (np.sum(green_mask > 0) + np.sum(yellow_mask > 0)) / total_pixels
    if ratio < 0.35:
        return False, "Image lacks dominant green plant structure. Focus on a single leaf."
    return True, "Valid"


def check_image(image: Image.Image):
    """
    Returns (blocking_error_or_None, [warnings]).
    Only a nearly black / nearly white image is blocked. Blur and low green
    coverage are warnings; the model's own confidence decides the rest.
    """
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mean_b = float(np.mean(gray))
    if mean_b < 20:
        return "Image is too dark. Please upload a better lit photo.", []
    if mean_b > 240:
        return "Image is overexposed. Please adjust lighting.", []

    warnings = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 15:
        warnings.append("Image looks blurry - results may be less reliable.")
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, np.array([25, 40, 40]), np.array([90, 255, 255]))
    yellow = cv2.inRange(hsv, np.array([15, 50, 50]), np.array([30, 255, 255]))
    ratio = (np.sum(green > 0) + np.sum(yellow > 0)) / (arr.shape[0] * arr.shape[1])
    if ratio < 0.15:
        warnings.append("Little green plant area detected - make sure the photo shows a leaf close-up.")
    return None, warnings