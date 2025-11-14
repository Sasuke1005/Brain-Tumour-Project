import os
import numpy as np
import tensorflow as tf

# Adjust extension if your file is .keras instead of .h5
MODEL_PATH = os.path.join("models", "detection", "tumor_detection_model.h5")

_det_model = tf.keras.models.load_model(MODEL_PATH)


def run_detection(image: np.ndarray) -> float:
    """
    Run tumor detection on a single image.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W) or (H, W, C). Values in [0, 255] or [0, 1].

    Returns
    -------
    prob_tumor : float
        Probability that tumor is present (0.0 – 1.0).
    """
    x = image.astype("float32")

    if x.max() > 1.0:
        x = x / 255.0

    # If grayscale, add channel dimension
    if x.ndim == 2:
        x = np.expand_dims(x, axis=-1)

    # Add batch dimension: (1, H, W, C)
    x = np.expand_dims(x, axis=0)

    preds = _det_model.predict(x)
    # Assuming model outputs a single sigmoid unit
    prob_tumor = float(preds[0][0])
    return prob_tumor
