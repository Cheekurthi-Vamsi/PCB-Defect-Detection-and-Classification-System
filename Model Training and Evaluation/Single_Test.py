"""
Module 4: Evaluation and Prediction Testing
============================================
Tasks:
  - Test model on new unseen test images.
  - Run inference pipeline and validate predictions.
  - Compare results against annotated ground truth.

Deliverables:
  - Annotated output test images (saved to disk)
  - Final evaluation report with metrics (accuracy, precision, recall, F1,
    false-positive rate, false-negative rate)

Usage:
  python Single_Test.py
  (edit the CONFIGURATION section below to point to your paths)
"""

import cv2
import numpy as np
import os
import json
import imutils
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import seaborn as sns

# ============================================================
# CONFIGURATION — update these paths before running
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the trained model produced by Train.py (Module 3)
MODEL_PATH = os.path.join(SCRIPT_DIR, "module3_output", "best_model.keras")

# Directory containing unseen test image pairs
# Expected structure:
#   TEST_IMAGES_DIR/
#     <id>_temp.jpg   (template / reference)
#     <id>_test.jpg   (test / potentially defective)
TEST_IMAGES_DIR = os.path.join(SCRIPT_DIR, "test_images")

# (Optional) Ground-truth JSON file for evaluation
# Format: { "<id>": [{"class": "Mouse_bite", "cx": 120, "cy": 80}, ...], ... }
# Set to None to skip ground-truth comparison.
GROUND_TRUTH_JSON = os.path.join(SCRIPT_DIR, "test_ground_truth.json")

# Output directory for annotated images and report
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "module4_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Model input size (must match what was used in Train.py)
IMG_SIZE = 128

# Defect class mapping (index → name)
CLASSES = {
    0: "Missing_hole",
    1: "Mouse_bite",
    2: "Open_circuit",
    3: "Short",
    4: "Spur",
    5: "Spurious_copper"
}

# Colour palette for bounding-box annotations (BGR)
CLASS_COLORS = {
    "Missing_hole":    (0,   0,   255),
    "Mouse_bite":      (0,   165, 255),
    "Open_circuit":    (0,   255, 0),
    "Short":           (255, 0,   0),
    "Spur":            (255, 0,   255),
    "Spurious_copper": (0,   255, 255),
}

# ============================================================
# HELPER: IMAGE ALIGNMENT (ORB + Homography)
# ============================================================

def align_images(template_bgr, test_bgr):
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


# ============================================================
# HELPER: DEFECT MASK (subtraction + Otsu)
# ============================================================

def compute_defect_mask(template_bgr, aligned_bgr):
    tmpl_blur    = cv2.medianBlur(template_bgr, 5)
    aligned_blur = cv2.medianBlur(aligned_bgr,  5)
    diff         = cv2.absdiff(tmpl_blur, aligned_blur)
    diff_gray    = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel_open)
    return mask


# ============================================================
# HELPER: CONTOUR DETECTION → DEFECT CENTROIDS
# ============================================================

MIN_AREA = 80
MAX_AREA = 50000

def detect_defect_regions(mask):
    """
    Find contours in the mask and return a list of
    (cx, cy, x, y, w, h) tuples for each candidate defect.
    """
    edges    = cv2.Canny(mask, 30, 200)
    cnts     = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts     = imutils.grab_contours(cnts)

    regions = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(c)
        regions.append((cx, cy, x, y, w, h))
    return regions


# ============================================================
# HELPER: CLASSIFY A SINGLE ROI CROP
# ============================================================

def classify_roi(model, image_pil, cx, cy, img_size=128):
    """
    Crop a (img_size × img_size) patch centred on (cx, cy),
    run model inference, return (class_name, confidence).
    """
    half = img_size // 2
    crop = image_pil.crop((cx - half, cy - half, cx + half, cy + half))
    crop = crop.resize((img_size, img_size))
    arr  = np.array(crop.convert("RGB"), dtype=np.float32) / 255.0
    arr  = np.expand_dims(arr, axis=0)          # (1, 128, 128, 3)

    probs      = model.predict(arr, verbose=0)[0]
    class_idx  = int(np.argmax(probs))
    confidence = float(probs[class_idx])
    return CLASSES[class_idx], confidence


# ============================================================
# MAIN INFERENCE PIPELINE
# ============================================================

print("=" * 60)
print("MODULE 4 — Inference & Evaluation Pipeline")
print("=" * 60)

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}\n"
        "Please run Train.py (Module 3) first."
    )
model = load_model(MODEL_PATH)
print(f"[OK] Model loaded from: {MODEL_PATH}\n")

# Load ground truth (optional)
ground_truth = {}
if GROUND_TRUTH_JSON and os.path.exists(GROUND_TRUTH_JSON):
    with open(GROUND_TRUTH_JSON, "r") as f:
        ground_truth = json.load(f)
    print(f"[OK] Ground truth loaded: {len(ground_truth)} entries\n")
else:
    print("[INFO] No ground-truth file found — skipping GT comparison.\n")

# Collect test image pairs
if not os.path.isdir(TEST_IMAGES_DIR):
    raise FileNotFoundError(
        f"Test images directory not found: {TEST_IMAGES_DIR}\n"
        "Please create the folder and add template/test image pairs."
    )

all_files      = os.listdir(TEST_IMAGES_DIR)
template_files = sorted([f for f in all_files if "_temp" in f])

if not template_files:
    raise RuntimeError(
        f"No template images found in: {TEST_IMAGES_DIR}\n"
        "Expected files named like '<id>_temp.jpg'."
    )

# Accumulators for evaluation
all_pred_labels = []
all_true_labels = []
total_defects   = 0
matched_defects = 0

print(f"Found {len(template_files)} test image pair(s).\n")

for tmpl_name in template_files:
    base      = tmpl_name.replace("_temp.jpg", "").replace("_temp.png", "")
    ext       = ".jpg" if tmpl_name.endswith(".jpg") else ".png"
    test_name = base + "_test" + ext

    tmpl_path = os.path.join(TEST_IMAGES_DIR, tmpl_name)
    test_path = os.path.join(TEST_IMAGES_DIR, test_name)

    if not os.path.exists(test_path):
        print(f"[SKIP] No test image for: {tmpl_name}")
        continue

    print(f"Processing: {base}")

    template_bgr = cv2.imread(tmpl_path)
    test_bgr     = cv2.imread(test_path)

    if template_bgr is None or test_bgr is None:
        print(f"  [ERROR] Could not read images for {base}")
        continue

    # Step 1 — Align
    aligned_bgr = align_images(template_bgr, test_bgr)

    # Step 2 — Defect mask
    mask = compute_defect_mask(template_bgr, aligned_bgr)

    # Step 3 — Detect defect regions
    regions = detect_defect_regions(mask)
    print(f"  Detected {len(regions)} candidate defect region(s).")

    # Step 4 — Classify each region
    image_pil    = Image.open(test_path)
    annotated    = aligned_bgr.copy()
    predictions  = []

    for (cx, cy, x, y, w, h) in regions:
        class_name, confidence = classify_roi(model, image_pil, cx, cy, IMG_SIZE)
        predictions.append({
            "class": class_name,
            "confidence": confidence,
            "cx": cx, "cy": cy,
            "bbox": [x, y, w, h]
        })
        total_defects += 1
        all_pred_labels.append(class_name)

        # Draw bounding box + label on annotated image
        color = CLASS_COLORS.get(class_name, (255, 255, 255))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label_text = f"{class_name} ({confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(annotated, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(
            annotated, label_text,
            (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )

    # Step 5 — Compare against ground truth (if available)
    if base in ground_truth:
        gt_entries = ground_truth[base]
        for gt in gt_entries:
            all_true_labels.append(gt["class"])
            # Check if any prediction is within 32 px of the GT centroid
            matched = any(
                abs(p["cx"] - gt["cx"]) < 32 and abs(p["cy"] - gt["cy"]) < 32
                and p["class"] == gt["class"]
                for p in predictions
            )
            if matched:
                matched_defects += 1

    # Step 6 — Save annotated image
    out_path = os.path.join(OUTPUT_DIR, f"{base}_annotated.png")
    cv2.imwrite(out_path, annotated)
    print(f"  [OK] Annotated image saved: {out_path}")

    # Step 7 — Save scatter plot (matplotlib)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB))
    for p in predictions:
        color_norm = tuple(c / 255.0 for c in CLASS_COLORS.get(p["class"], (255, 255, 255))[::-1])
        ax.scatter(p["cx"], p["cy"], c=[color_norm], s=80, zorder=5)
        ax.annotate(
            f"{p['class']}\n{p['confidence']:.2f}",
            (p["cx"], p["cy"]),
            textcoords="offset points", xytext=(5, 5),
            fontsize=7, color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6)
        )
    ax.set_title(f"Defect Predictions — {base}")
    ax.axis("off")
    scatter_path = os.path.join(OUTPUT_DIR, f"{base}_scatter.png")
    plt.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] Scatter plot saved: {scatter_path}")

# ============================================================
# FINAL EVALUATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("FINAL EVALUATION REPORT")
print("=" * 60)

report_lines = []
report_lines.append("PCB Defect Detection — Module 4 Evaluation Report")
report_lines.append("=" * 55)
report_lines.append(f"Model            : {MODEL_PATH}")
report_lines.append(f"Test image pairs : {len(template_files)}")
report_lines.append(f"Total detections : {total_defects}")

if all_true_labels and all_pred_labels:
    # Align lengths (pad shorter list with "Unknown" if needed)
    min_len = min(len(all_true_labels), len(all_pred_labels))
    y_true  = all_true_labels[:min_len]
    y_pred  = all_pred_labels[:min_len]

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred,    average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred,        average="weighted", zero_division=0)

    # False positive / negative rates (macro average)
    cm   = confusion_matrix(y_true, y_pred, labels=list(CLASSES.values()))
    FP   = (cm.sum(axis=0) - np.diag(cm)).sum()
    FN   = (cm.sum(axis=1) - np.diag(cm)).sum()
    TP   = np.diag(cm).sum()
    TN   = cm.sum() - (FP + FN + TP)
    FPR  = FP / (FP + TN + 1e-9)
    FNR  = FN / (FN + TP + 1e-9)

    match_rate = matched_defects / max(len(all_true_labels), 1) * 100

    report_lines.append(f"\nPrediction match rate : {match_rate:.2f} %")
    report_lines.append(f"Accuracy              : {acc  * 100:.2f} %")
    report_lines.append(f"Precision (weighted)  : {prec * 100:.2f} %")
    report_lines.append(f"Recall    (weighted)  : {rec  * 100:.2f} %")
    report_lines.append(f"F1-Score  (weighted)  : {f1   * 100:.2f} %")
    report_lines.append(f"False Positive Rate   : {FPR  * 100:.2f} %")
    report_lines.append(f"False Negative Rate   : {FNR  * 100:.2f} %")
    report_lines.append("\nPer-class Classification Report:")
    report_lines.append(classification_report(y_true, y_pred, target_names=list(CLASSES.values()), zero_division=0))

    for line in report_lines:
        print(line)

    # Save confusion matrix
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=list(CLASSES.values()),
        yticklabels=list(CLASSES.values()), ax=ax
    )
    ax.set_title(f"Confusion Matrix — Module 4 Test Evaluation\nAccuracy: {acc*100:.2f}%", fontsize=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n[OK] Confusion matrix saved: {cm_path}")

else:
    msg = "\n[INFO] No ground-truth labels available — skipping metric computation."
    report_lines.append(msg)
    print(msg)
    report_lines.append(f"Total detections made: {total_defects}")

# Save report to file
report_path = os.path.join(OUTPUT_DIR, "final_evaluation_report.txt")
with open(report_path, "w") as f:
    f.write("\n".join(report_lines))
print(f"\n[OK] Evaluation report saved: {report_path}")

print("\n" + "=" * 60)
print("MODULE 4 COMPLETE")
print("=" * 60)
