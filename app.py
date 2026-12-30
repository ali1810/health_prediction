"""
Flask front-end for the cancer-image anomaly detectors.

Each organ has its own convolutional autoencoder. An image is reconstructed and
the mean squared error between input and reconstruction is compared against a
per-organ threshold: a large error means the image does not look like the data
the model was trained to reproduce, and is reported as anomalous.

The reconstruction error and the threshold are both shown to the user, because
a bare "Anomalous"/"Normal" label hides how close a call it was.

Run locally:   python app.py
Run deployed:  gunicorn app:app        (see Procfile)
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, session, url_for
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import cae                                   # noqa: E402
from preprocess import load_image            # noqa: E402
from config import (ORGANS, ALLOWED_SUFFIXES, MAX_UPLOAD_BYTES, DISCLAIMER)  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
# Needed only to remember the selected organ between requests.
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)


@lru_cache(maxsize=len(ORGANS))
def get_model(organ: str):
    """Load a checkpoint once and keep it; loading per request was the old behaviour."""
    return cae.load_model(BASE_DIR / ORGANS[organ]["checkpoint"])


def selected_organ() -> str:
    organ = session.get("organ")
    return organ if organ in ORGANS else next(iter(ORGANS))


def reap_old_results(max_age_seconds: int = 3600) -> None:
    """Delete annotated outputs older than an hour.

    The original code emptied the whole upload directory on every request, which
    raced between concurrent users and could delete a file another request was
    still serving. Ageing files out instead is safe under concurrency.
    """
    if not UPLOAD_DIR.exists():
        return
    cutoff = time.time() - max_age_seconds
    for path in UPLOAD_DIR.glob("*_result.png"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def annotate(image: np.ndarray, label: str, is_anomalous: bool) -> np.ndarray:
    out = image.copy()
    if max(out.shape[:2]) > 512:                       # keep the output a sane size
        scale = 512 / max(out.shape[:2])
        out = cv2.resize(out, (int(out.shape[1] * scale), int(out.shape[0] * scale)))
    colour = (0, 0, 255) if is_anomalous else (0, 170, 0)   # BGR
    # Scale the caption to the image, so it is neither clipped on a small image
    # nor a speck on a large one.
    width = out.shape[1]
    scale = max(0.4, min(1.4, width / 420))
    thickness = max(1, round(scale * 2))
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if text_w > width - 16:                             # still too wide: shrink to fit
        scale *= (width - 16) / text_w
        thickness = max(1, round(scale * 2))
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    origin = (8, text_h + 10)
    # Dark plate behind the text so it stays readable on a light image.
    cv2.rectangle(out, (0, 0), (text_w + 16, text_h + 18), (0, 0, 0), -1)
    cv2.putText(out, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)
    return out


@app.route("/", methods=["GET"])
def index():
    return render_template("sub.html", organs=list(ORGANS),
                           selected=selected_organ(), disclaimer=DISCLAIMER)


@app.route("/select", methods=["POST"])
def select():
    choice = request.form.get("comp_select")
    if choice in ORGANS:
        session["organ"] = choice
        message = f"Selected: {choice}"
    else:
        message = "Please choose one of the listed options."
    return render_template("sub.html", organs=list(ORGANS), selected=selected_organ(),
                           message=message, disclaimer=DISCLAIMER)


@app.route("/upload_file", methods=["GET", "POST"])
def upload_file():
    organ = selected_organ()
    if request.method != "POST":
        return render_template("upload_file.html", organ=organ, disclaimer=DISCLAIMER)

    upload = request.files.get("file_name")
    if upload is None or not upload.filename:
        return render_template("upload_file.html", organ=organ,
                               error="No file was chosen.", disclaimer=DISCLAIMER)

    # secure_filename strips any directory component; without it a crafted name
    # could be written outside the upload directory.
    name = secure_filename(upload.filename)
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        return render_template("upload_file.html", organ=organ,
                               error=f"Unsupported file type: {Path(name).suffix or 'none'}",
                               disclaimer=DISCLAIMER)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    reap_old_results()
    token = uuid.uuid4().hex                       # unique per request: no cross-user clobbering
    stored = UPLOAD_DIR / f"{token}{Path(name).suffix.lower()}"
    upload.save(stored)

    try:
        batch = load_image(stored)
        if batch is None:
            return render_template("upload_file.html", organ=organ,
                                   error="That file could not be read as an image.",
                                   disclaimer=DISCLAIMER)
        model = get_model(organ)
        mse = float(cae.reconstruction_error(model, batch[None, ...])[0])
        threshold = ORGANS[organ]["threshold"]
        is_anomalous = mse > threshold
        label = "Anomalous" if is_anomalous else "Normal"

        original = cv2.imread(str(stored))
        result_name = f"{token}_result.png"
        cv2.imwrite(str(UPLOAD_DIR / result_name), annotate(original, label, is_anomalous))
    finally:
        stored.unlink(missing_ok=True)             # keep only the annotated output

    return render_template(
        "show.html", organ=organ, label=label, mse=mse, threshold=threshold,
        ratio=mse / threshold if threshold else float("nan"),
        result=url_for("static", filename=f"uploads/{result_name}"),
        disclaimer=DISCLAIMER,
    )


@app.errorhandler(413)
def too_large(_):
    return render_template("upload_file.html", organ=selected_organ(),
                           error=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                           disclaimer=DISCLAIMER), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 7000)), debug=False)
