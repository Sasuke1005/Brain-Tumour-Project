import numpy as np


def run_segmentation(image: np.ndarray) -> np.ndarray:
    """
    Placeholder segmentation function.

    For now, returns a zero mask with the same height/width as the input.
    When you provide the real segmentation model, we will replace this.
    """
    if image.ndim == 3:
        h, w = image.shape[:2]
    else:
        raise ValueError("Expected image with 3 dimensions (H, W, C).")

    return np.zeros((h, w), dtype=np.uint8)
