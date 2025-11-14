import cv2
import numpy as np

# Target size used in training for detection + classification
IMG_SIZE = 224


def load_image_from_path(path: str) -> np.ndarray:
    """
    Load an image from disk as RGB.

    Returns
    -------
    image : np.ndarray
        Shape (H, W, 3), dtype uint8, RGB order.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def prepare_for_detection(rgb_image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for the TensorFlow detection model.

    - Convert to grayscale
    - Resize to 224x224

    Returns
    -------
    gray_resized : np.ndarray
        Shape (224, 224), dtype uint8.
        The detection model itself contains a Rescaling(1./255) layer,
        so values can remain in [0, 255].
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("Expected RGB image with shape (H, W, 3).")

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray_resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return gray_resized


def prepare_for_classification(rgb_image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for the PyTorch classification model.

    - Ensure RGB
    - Resize to 224x224

    Returns
    -------
    img_resized : np.ndarray
        Shape (224, 224, 3), dtype uint8.
        The classification inference code will normalize to [0, 1].
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("Expected RGB image with shape (H, W, 3).")

    img_resized = cv2.resize(rgb_image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img_resized
