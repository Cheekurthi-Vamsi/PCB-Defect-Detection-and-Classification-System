"""
backend/inference.py
====================
Module 6 — Modularized Backend Inference Pipeline

Supports two modes:
  1. Single-image mode  : run_inference_single(test_bytes, model_path)
     Detects defects from one PCB image using adaptive thresholding +
     morphological analysis + contour detection.

  2. Dual-image mode    : run_inference(template_bytes, test_bytes, model_path)
     Classic template-subtraction pipeline (kept for backward compatibility).
"""

import cv2
import numpy as np
import os
import csv
import io
import time
from datetime import datetime
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model as tf_load_model

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

IMG_SIZE = 128          # Must match Train.py

CLASSES = {
    0: "Missing_hole",
    1: "Mouse_bite",
    2: "Open_circuit",
    3: "Short",
    4: "Spur",
    5: "Spurious_copper",
}

# BGR colours for each class (used in OpenCV annotation)
CLASS_COLORS_BGR = {
    "Missing_hole":    (0,   0,   255),
    "Mouse_bite":      (0,   165, 255),
    "Open_circuit":    (0,   255, 0),
    "Short":           (255, 0,   0),
    "Spur":            (255, 0,   255),
    "Spurious_copper": (0,   255, 255),
}

# RGB versions for Streamlit / matplotlib display
CLASS_COLORS_RGB = {k: tuple(reversed(v)) for k, v in CLASS_COLORS_BGR.items()}

# Hex versions for UI badges
CLASS_COLORS_HEX = {
    "Missing_hole":    "#FF0000",
    "Mouse_bite":      "#FF8C00",
    "Open_circuit":    "#00CC44",
    "Short":           "#3399FF",
    "Spur":            "#CC44FF",
    "Spurious_copper": "#00CCCC",
}

MIN_CONTOUR_AREA = 80
MAX_CONTOUR_AREA = 50_000

# ─────────────────────────────────────────────
# MODEL LOADING (cached singleton)
# ─────────────────────────────────────────────

_model_cache: dict = {}

def load_model(model_path: str):
    """Load and cache the Keras model from disk."""
    if model_path not in _model_cache:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at: {model_path}\n"
                "Please train the model first using Train.py (Module 3)."
            )
        _model_cache[model_path] = tf_load_model(model_path)
    return _model_cache[model_path]


# ─────────────────────────────────────────────
# SINGLE-IMAGE DEFECT MASK
# ─────────────────────────────────────────────

def compute_defect_mask_single(image_bgr: np.ndarray) -> tuple:
    """
    Detect candidate defect regions from a single PCB image without a
    reference template.

    Strategy:
      1. Convert to grayscale + median blur (noise reduction)
      2. Adaptive thresholding  → local anomaly map
      3. Canny edge detection   → structural edges
      4. Combine both maps with bitwise OR
      5. Morphological close + open to clean up

    Returns
    -------
    (highlight_bgr, mask_binary)
      highlight_bgr : BGR image with defect regions tinted red
      mask_binary   : uint8 binary mask (0 / 255)
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)

    # Adaptive threshold — highlights local intensity anomalies
    adapt = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=8
    )

    # Canny edges — captures structural defects (breaks, shorts, spurs)
    edges = cv2.Canny(blurred, 40, 160)

    # Combine
    combined = cv2.bitwise_or(adapt, edges)

    # Morphological close — fill gaps inside defect blobs
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close)

    # Morphological open — remove tiny noise specks
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # Build a red-tinted highlight overlay for display
    highlight = image_bgr.copy()
    overlay = image_bgr.copy()
    overlay[mask == 255] = (0, 0, 200)
    highlight = cv2.addWeighted(image_bgr, 0.65, overlay, 0.35, 0)

    return highlight, mask


# ─────────────────────────────────────────────
# STEP 3 — CONTOUR / ROI DETECTION
# ─────────────────────────────────────────────

def detect_defect_regions(mask: np.ndarray) -> list:
    """
    Detect candidate defect regions from binary mask.
    Returns list of (cx, cy, x, y, w, h) tuples.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_CONTOUR_AREA or area > MAX_CONTOUR_AREA:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(c)
        regions.append((cx, cy, x, y, w, h))
    return regions


# ─────────────────────────────────────────────
# STEP 4 — CLASSIFY A SINGLE ROI
# ─────────────────────────────────────────────

def classify_roi(model, image_pil: Image.Image,
                 cx: int, cy: int,
                 img_size: int = IMG_SIZE) -> tuple:
    """
    Crop a patch centred on (cx, cy), run inference.
    Returns (class_name, confidence, prob_array).
    """
    half = img_size // 2
    w_img, h_img = image_pil.size
    left   = max(0, cx - half)
    top    = max(0, cy - half)
    right  = min(w_img, cx + half)
    bottom = min(h_img, cy + half)

    crop = image_pil.crop((left, top, right, bottom))
    crop = crop.resize((img_size, img_size))
    arr  = np.array(crop.convert("RGB"), dtype=np.float32) / 255.0
    arr  = np.expand_dims(arr, axis=0)

    probs      = model.predict(arr, verbose=0)[0]
    class_idx  = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    return CLASSES[class_idx], confidence, probs


# ─────────────────────────────────────────────
# STEP 5 — ANNOTATE IMAGE
# ─────────────────────────────────────────────

def annotate_image(image_bgr: np.ndarray,
                   predictions: list) -> np.ndarray:
    """
    Draw coloured bounding boxes + class labels on the image.
    Returns annotated BGR image.
    """
    annotated = image_bgr.copy()
    for p in predictions:
        x, y, w, h = p["bbox"]
        color = CLASS_COLORS_BGR.get(p["class"], (255, 255, 255))
        label = f"{p['class']} {p['confidence']*100:.1f}%"

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x, y - th - 8), (x + tw + 6, y), color, -1)
        cv2.putText(
            annotated, label,
            (x + 3, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )
    return annotated


# ─────────────────────────────────────────────
# SINGLE-IMAGE PIPELINE  ← NEW (no template)
# ─────────────────────────────────────────────

def run_inference_single(test_bytes: bytes, model_path: str) -> dict:
    """
    End-to-end inference on a single PCB image (no template required).

    Parameters
    ----------
    test_bytes  : raw bytes of the defective PCB image
    model_path  : path to the trained .keras model

    Returns
    -------
    dict with keys:
        original_rgb   : np.ndarray  — original uploaded image (RGB)
        highlight_rgb  : np.ndarray  — defect-region highlight overlay (RGB)
        mask_rgb       : np.ndarray  — binary defect mask (RGB)
        annotated_rgb  : np.ndarray  — annotated image with boxes (RGB)
        predictions    : list[dict]  — per-defect results
        elapsed_ms     : float       — total inference time in ms
        timestamp      : str         — ISO timestamp
    """
    t0 = time.perf_counter()

    # Decode image
    arr = np.frombuffer(test_bytes, np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not decode the uploaded image.")

    # Step 1 — Compute defect mask (single-image mode)
    highlight_bgr, mask = compute_defect_mask_single(image_bgr)

    # Step 2 — Detect contour regions
    regions = detect_defect_regions(mask)

    # Step 3 — Load model & classify each region
    model     = load_model(model_path)
    image_pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    predictions = []

    for (cx, cy, x, y, w, h) in regions:
        class_name, confidence, probs = classify_roi(model, image_pil, cx, cy)
        predictions.append({
            "class":      class_name,
            "confidence": confidence,
            "probs":      probs.tolist(),
            "cx": cx, "cy": cy,
            "bbox": [x, y, w, h],
        })

    # Step 4 — Annotate
    annotated_bgr = annotate_image(image_bgr, predictions)

    elapsed_ms = (time.perf_counter() - t0) * 1000

    def to_rgb(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    return {
        "original_rgb":  to_rgb(image_bgr),
        "highlight_rgb": to_rgb(highlight_bgr),
        "mask_rgb":      to_rgb(mask_3ch),
        "annotated_rgb": to_rgb(annotated_bgr),
        "predictions":   predictions,
        "elapsed_ms":    elapsed_ms,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
    }


# ─────────────────────────────────────────────
# DUAL-IMAGE PIPELINE (original, kept intact)
# ─────────────────────────────────────────────

def align_images(template_bgr: np.ndarray, test_bgr: np.ndarray) -> np.ndarray:
    h, w = template_bgr.shape[:2]
    gray_tmpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(test_bgr,     cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(5000)
    kp1, d1 = orb.detectAndCompute(gray_tmpl, None)
    kp2, d2 = orb.detectAndCompute(gray_test, None)

    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        return cv2.resize(test_bgr, (w, h))

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(d1, d2)
    matches = sorted(matches, key=lambda x: x.distance)
    matches = matches[:max(4, int(len(matches) * 0.9))]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    if H is None:
        return cv2.resize(test_bgr, (w, h))

    return cv2.warpPerspective(test_bgr, H, (w, h))


def compute_defect_mask(template_bgr: np.ndarray,
                        aligned_bgr: np.ndarray) -> tuple:
    tmpl_blur    = cv2.medianBlur(template_bgr, 5)
    aligned_blur = cv2.medianBlur(aligned_bgr,  5)

    diff      = cv2.absdiff(tmpl_blur, aligned_blur)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    return diff_gray, mask


def run_inference(template_bytes: bytes,
                  test_bytes: bytes,
                  model_path: str) -> dict:
    """Dual-image pipeline (template + test). Kept for backward compatibility."""
    t0 = time.perf_counter()

    tmpl_arr = np.frombuffer(template_bytes, np.uint8)
    test_arr = np.frombuffer(test_bytes,     np.uint8)
    template_bgr = cv2.imdecode(tmpl_arr, cv2.IMREAD_COLOR)
    test_bgr     = cv2.imdecode(test_arr, cv2.IMREAD_COLOR)

    if template_bgr is None or test_bgr is None:
        raise ValueError("Could not decode one or both uploaded images.")

    aligned_bgr = align_images(template_bgr, test_bgr)
    diff_gray, mask = compute_defect_mask(template_bgr, aligned_bgr)
    regions = detect_defect_regions(mask)

    model      = load_model(model_path)
    image_pil  = Image.fromarray(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB))
    predictions = []

    for (cx, cy, x, y, w, h) in regions:
        class_name, confidence, probs = classify_roi(model, image_pil, cx, cy)
        predictions.append({
            "class":      class_name,
            "confidence": confidence,
            "probs":      probs.tolist(),
            "cx": cx, "cy": cy,
            "bbox": [x, y, w, h],
        })

    annotated_bgr = annotate_image(aligned_bgr, predictions)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    def to_rgb(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    diff_3ch = cv2.cvtColor(diff_gray, cv2.COLOR_GRAY2BGR)
    mask_3ch = cv2.cvtColor(mask,      cv2.COLOR_GRAY2BGR)

    return {
        "aligned_rgb":   to_rgb(aligned_bgr),
        "diff_rgb":      to_rgb(diff_3ch),
        "mask_rgb":      to_rgb(mask_3ch),
        "annotated_rgb": to_rgb(annotated_bgr),
        "predictions":   predictions,
        "elapsed_ms":    elapsed_ms,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
    }


# ─────────────────────────────────────────────
# EXPORT HELPERS
# ─────────────────────────────────────────────

def predictions_to_csv_bytes(predictions: list,
                              timestamp: str,
                              elapsed_ms: float) -> bytes:
    """Serialise prediction results to CSV bytes for download."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "timestamp", "defect_class", "confidence_%",
        "cx", "cy", "bbox_x", "bbox_y", "bbox_w", "bbox_h"
    ])
    for p in predictions:
        x, y, w, h = p["bbox"]
        writer.writerow([
            timestamp,
            p["class"],
            f"{p['confidence']*100:.2f}",
            p["cx"], p["cy"],
            x, y, w, h,
        ])
    writer.writerow([])
    writer.writerow(["inference_time_ms", f"{elapsed_ms:.1f}"])
    return buf.getvalue().encode("utf-8")


def image_to_png_bytes(rgb_array: np.ndarray) -> bytes:
    """Convert an RGB numpy array to PNG bytes for Streamlit download."""
    img_pil = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return buf.getvalue()
