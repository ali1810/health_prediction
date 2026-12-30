"""
Image preprocessing, replicating exactly what the deployed app does.

This matters more than it looks. The models were trained on images converted to
CIE Lab by OpenCV and then divided by 255, not on RGB. Feeding RGB to them
produces reconstruction errors that are not comparable to the thresholds the
app uses, so any evaluation has to use the same pipeline.

OpenCV's 8-bit Lab encoding is L in [0,255] (L* scaled by 255/100) and a,b in
[0,255] (offset by 128). Dividing by 255 therefore maps all three channels into
[0,1] without being a perceptually meaningful normalisation; it is simply what
the original pipeline did, and it is reproduced here for fidelity.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 48


def load_image(path: str | Path) -> np.ndarray | None:
    """Read one image and return a (48, 48, 3) float array in [0, 1], or None."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab = cv2.resize(lab, (INPUT_SIZE, INPUT_SIZE))
    return lab.astype("float32") / 255.0


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_folder(folder: str | Path, limit: int | None = None):
    """Load every image under `folder`. Returns (batch, paths, n_unreadable)."""
    folder = Path(folder)
    paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        and "_mask" not in p.name.lower()        # BUSI ships segmentation masks alongside
    )
    if limit:
        paths = paths[:limit]
    images, kept, bad = [], [], 0
    for p in paths:
        arr = load_image(p)
        if arr is None:
            bad += 1
            continue
        images.append(arr)
        kept.append(p)
    if not images:
        return np.empty((0, INPUT_SIZE, INPUT_SIZE, 3), dtype="float32"), [], bad
    return np.stack(images), kept, bad
