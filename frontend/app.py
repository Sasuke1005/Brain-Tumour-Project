import sys
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------
# Add project root to PYTHONPATH so "backend" can be imported
# ----------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from backend.pipeline import full_pipeline_from_array  # noqa: E402

# ----------------------------------------------------------------------
# Local helper: load uploaded file as RGB numpy array
# ----------------------------------------------------------------------
def load_image_from_streamlit(file) -> np.ndarray:
    """
    Convert an uploaded file from st.file_uploader into an RGB numpy array.

    Returns
    -------
    img_rgb : np.ndarray
        Shape (H, W, 3), dtype uint8.
    """
    img = Image.open(file).convert("RGB")
    return np.array(img)


# ----------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Brain Tumor Analysis", layout="wide")

st.title("Brain Tumor Detection, Classification & Segmentation")

st.markdown(
    """
Upload a brain MRI image. The backend will:

1. **Detect** whether a tumor is present.  
2. If present, **classify** the tumor type.  
3. **Segment** the tumor region and overlay it on the MRI.
"""
)

uploaded_file = st.file_uploader(
    "Upload MRI image (PNG/JPG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # Convert upload to numpy RGB image
    img_rgb = load_image_from_streamlit(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Original Image")
        st.image(img_rgb, caption="Uploaded MRI", use_container_width=True)

    with st.spinner("Running AI models..."):
        result = full_pipeline_from_array(img_rgb)

    has_tumor = result["has_tumor"]
    detection_prob = result["detection_prob"]
    predicted_label = result["predicted_label"]
    class_probs = result["class_probs"]
    overlay = result["overlay_image"]
    mask = result["segmentation_mask"]

    with col2:
        st.subheader("Overlay (Tumor Region)")
        st.image(
            overlay,
            caption="Tumor region highlighted (if detected)",
            use_container_width=True,
        )

    st.markdown("---")
    st.subheader("Detection Result")

    if has_tumor:
        st.success(f"Tumor detected (probability = {detection_prob:.3f})")
    else:
        st.info(f"No tumor detected (probability = {detection_prob:.3f})")

    # ------------------------------------------------------------------
    # Classification section
    # ------------------------------------------------------------------
    st.subheader("Classification")
    if has_tumor:
        # Only show classification info if a tumor was detected
        st.write(f"**Predicted tumor type:** `{predicted_label}`")

        if class_probs is not None:
            st.write("Class probabilities:")
            prob_items = list(class_probs.items())
            labels = [k for k, _ in prob_items]
            values = [v for _, v in prob_items]

    # Build a DataFrame: one row per class
            df_probs = pd.DataFrame({
                "class": labels,
                "probability": values,
            })

    # Option 1: use class as index and let Streamlit use the index for x-axis
            st.bar_chart(df_probs.set_index("class"))

    # (Alternative Option if you prefer explicit x/y arguments:)
    # st.bar_chart(df_probs, x="class", y="probability")
        else:
            st.write("Class probabilities not available.")
    else:
        st.write("No tumor detected, so classification and class probabilities were skipped.")


    # ------------------------------------------------------------------
    # Segmentation section
    # ------------------------------------------------------------------
    st.subheader("Segmentation Details")
    if mask is None:
        st.write("Segmentation was skipped because no tumor was detected.")
    else:
        st.write(
            "Segmentation mask is applied in the overlay image above. "
            "White/green region corresponds to the predicted tumor."
        )
        # If you ever want to show the raw mask:
        # st.image((mask * 255).astype('uint8'),
        #          caption='Raw Segmentation Mask',
        #          use_container_width=True)

else:
    st.info("Please upload an MRI image to start the analysis.")
