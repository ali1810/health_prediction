"""
Streamlit front-end for the same models (this is what the hosted demo runs).

Kept alongside app.py because the two are deployed differently: Flask behind
gunicorn, Streamlit on Streamlit Community Cloud. Both use the same inference
code in src/cae.py and the same settings in src/config.py, so they cannot drift
apart.

Run:  streamlit run app2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))
import cae                                        # noqa: E402
from config import ORGANS, DISCLAIMER            # noqa: E402

INPUT_SIZE = 48


@st.cache_resource
def get_model(organ: str):
    return cae.load_model(BASE_DIR / ORGANS[organ]["checkpoint"])


def score(image_rgb: np.ndarray, model) -> float:
    """PIL hands us RGB, so the conversion is RGB2LAB here and BGR2LAB in app.py."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    lab = cv2.resize(lab, (INPUT_SIZE, INPUT_SIZE)).astype("float32") / 255.0
    return float(cae.reconstruction_error(model, lab[None, ...])[0])


def main() -> None:
    st.set_page_config(page_title="Cancer Image Anomaly Detection")
    st.title("Cancer Image Anomaly Detection")
    st.warning(DISCLAIMER)

    organ = st.sidebar.selectbox("Tissue type", list(ORGANS))
    threshold = ORGANS[organ]["threshold"]
    st.sidebar.caption(
        f"Threshold for {organ}: {threshold:g}. Inherited from the original project; "
        "not derived from any evaluation in this repository."
    )

    uploaded = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload an image to score it.")
        return

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input", use_container_width=True)
    if not st.button("Score this image"):
        return

    mse = score(np.array(image), get_model(organ))
    anomalous = mse > threshold
    ratio = mse / threshold if threshold else float("nan")

    (st.error if anomalous else st.success)(f"{'Anomalous' if anomalous else 'Normal'}")
    left, middle, right = st.columns(3)
    left.metric("Reconstruction MSE", f"{mse:.6f}")
    middle.metric("Threshold", f"{threshold:.6f}")
    right.metric("Error / threshold", f"{ratio:.2f}")
    if 0.8 < ratio < 1.25:
        st.caption("This was a marginal call: the error sits close to the threshold.")


if __name__ == "__main__":
    main()
