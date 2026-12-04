"""Prediction helpers for Waste Wise (no Streamlit code, so they are easy to test)."""

from __future__ import annotations

import numpy as np
from PIL import Image

CATEGORY_SIZE = (224, 224)
BINARY_SIZE = (160, 160)

LOW_CONFIDENCE = 60.0   # below this, ask the user to verify
UNSURE_CATEGORY = 40.0  # both models below their limits -> "unsure"
CONFLICT_CONFIDENCE = 70.0  # both models this sure but disagreeing -> conflict

# In the Kaggle Organic/Recyclable dataset, all six material classes are
# non-food items, so a confident "Organic" answer for any of them is suspicious.
EXPECTED_BINARY = {
    "cardboard": "R",
    "glass": "R",
    "metal": "R",
    "paper": "R",
    "plastic": "R",
}


def prepare_inputs(image: Image.Image):
    """Return (category_input, binary_input) float32 batches in 0-255 range.

    The saved models rescale pixels internally, so no normalisation here.
    """
    rgb = image.convert("RGB")
    category = np.asarray(rgb.resize(CATEGORY_SIZE), dtype=np.float32)[None, ...]
    binary = np.asarray(rgb.resize(BINARY_SIZE), dtype=np.float32)[None, ...]
    return category, binary


def build_result(category_names, category_scores, binary_names, binary_scores, time_str):
    """Turn raw model outputs into the dict stored in the scan history."""
    ci = int(np.argmax(category_scores))
    bi = int(np.argmax(binary_scores))
    result = {
        "time": time_str,
        "category": str(category_names[ci]).lower(),
        "category_confidence": round(float(category_scores[ci]) * 100, 2),
        "binary_label": str(binary_names[bi]).upper(),
        "binary_confidence": round(float(binary_scores[bi]) * 100, 2),
        "category_scores": {
            str(n): round(float(s) * 100, 2) for n, s in zip(category_names, category_scores)
        },
        "binary_scores": {
            str(n): round(float(s) * 100, 2) for n, s in zip(binary_names, binary_scores)
        },
    }
    result["status"] = assess(result)
    return result


def assess(result: dict) -> str:
    """Classify a result as 'ok', 'low', 'conflict' or 'unsure'."""
    cat_conf = result["category_confidence"]
    bin_conf = result["binary_confidence"]

    if cat_conf < UNSURE_CATEGORY and bin_conf < LOW_CONFIDENCE:
        return "unsure"

    expected = EXPECTED_BINARY.get(result["category"])
    if (
        expected
        and result["binary_label"] != expected
        and cat_conf >= CONFLICT_CONFIDENCE
        and bin_conf >= CONFLICT_CONFIDENCE
    ):
        return "conflict"

    if min(cat_conf, bin_conf) < LOW_CONFIDENCE:
        return "low"
    return "ok"


STATUS_MESSAGES = {
    "unsure": (
        "error",
        "Neither model is sure about this image. It may not be a single waste "
        "item. Try a clearer photo with one item on a plain background.",
    ),
    "conflict": (
        "warning",
        "The two models disagree (for example a material class but an "
        "'Organic' result). Treat the result with care and use the Feedback "
        "page to tell us the correct answer.",
    ),
    "low": (
        "warning",
        "One or both predictions have low confidence. Try a clearer image and "
        "verify the result.",
    ),
}
