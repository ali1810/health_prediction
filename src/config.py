"""Settings shared by the Flask app, the Streamlit app and the evaluation code."""

# Thresholds are inherited from the original project. Nothing in this repository
# derives them; see README, "Thresholds and what they are worth".
ORGANS: dict[str, dict] = {
    "Brain":  {"checkpoint": "models/CAE_87%_brain_model_18_08.h5",  "threshold": 0.01145},
    "Breast": {"checkpoint": "models/CAE_89%_breast_model_18_08.h5", "threshold": 0.003288},
    "Lungs":  {"checkpoint": "models/CAE_85%_lungs_model_18_08.h5",  "threshold": 0.005264},
    "Skin":   {"checkpoint": "models/CAE_98_skin_model_18_08.h5",    "threshold": 0.002203},
}

ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

DISCLAIMER = (
    "Research demonstration only. This is not a medical device and must not be "
    "used for diagnosis or for any clinical decision."
)
