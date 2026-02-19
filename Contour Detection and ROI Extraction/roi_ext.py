"""
Module 2: Contour Detection and ROI Extraction
===============================================
Tasks:
  - Read aligned images and defect masks from Module 1 output.
  - Detect contours in each mask.
  - Extract and save ROI patches per defect class.
  - Split ROIs into train / val / test sets (70 / 15 / 15 %).

Deliverables:
  - module2_output/rois/train/<class>/
  - module2_output/rois/val/<class>/
  - module2_output/rois/test/<class>/
  - module2_output/visualization/<class>_<image>.png
"""

import cv2
import numpy as np
import os
import random
import shutil

# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # PCB/

# Module 1 outputs live inside the "Image Subtraction" folder
MODULE1_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Image Subtraction", "module1_output")
MODULE2_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "module2_output")

DEFECT_CLASSES = [
    "Missing_hole",
    "Mouse_bite",
    "Open_circuit",
    "Short",
    "Spur",
    "Spurious_copper"
]

SPLITS = ["train", "val", "test"]
SPLIT_RATIOS = (0.70, 0.15, 0.15)   # train / val / test

ROI_DIR = os.path.join(MODULE2_OUTPUT_DIR, "rois")
VIS_DIR = os.path.join(MODULE2_OUTPUT_DIR, "visualization")

# Create output directories
os.makedirs(VIS_DIR, exist_ok=True)
for split in SPLITS:
    for cls in DEFECT_CLASSES:
        os.makedirs(os.path.join(ROI_DIR, split, cls), exist_ok=True)

# Detection parameters
MIN_AREA        = 80
MAX_AREA        = 1200
MAX_ASPECT_RATIO = 3.5
MIN_CIRCULARITY = 0.45
ROI_PADDING     = 4

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ============================================================
# ROI EXTRACTION FUNCTION
# ============================================================

def extract_rois(aligned, mask, defect, base):
    """
    Extract ROI patches from a single image pair.
    Returns (vis_image, list_of_roi_arrays).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_eroded = cv2.erode(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    vis = aligned.copy()
    rois = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        aspect = max(w, h) / (min(w, h) + 1e-5)
        if aspect > MAX_ASPECT_RATIO:
            continue

        peri = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (peri * peri + 1e-5)

        if defect == "Missing_hole" and circularity < MIN_CIRCULARITY:
            continue

        x1 = max(0, x - ROI_PADDING)
        y1 = max(0, y - ROI_PADDING)
        x2 = min(aligned.shape[1], x + w + ROI_PADDING)
        y2 = min(aligned.shape[0], y + h + ROI_PADDING)

        roi = aligned[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        rois.append(roi)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return vis, rois


# ============================================================
# MAIN PIPELINE
# ============================================================

print("=" * 60)
print("MODULE 2 — Contour Detection & ROI Extraction")
print("=" * 60)

total_rois = 0

for defect in DEFECT_CLASSES:
    mask_dir  = os.path.join(MODULE1_OUTPUT_DIR, "defect_masks", defect)
    img_dir   = os.path.join(MODULE1_OUTPUT_DIR, "aligned",      defect)

    if not os.path.exists(mask_dir):
        print(f"[WARN] Mask folder not found: {mask_dir}")
        continue

    # Collect all ROIs for this class first, then split
    all_rois_for_class = []   # list of (roi_array, base_name, idx)

    for img_name in sorted(os.listdir(mask_dir)):
        mask_path    = os.path.join(mask_dir, img_name)
        aligned_path = os.path.join(img_dir,  img_name)

        mask    = cv2.imread(mask_path,    cv2.IMREAD_GRAYSCALE)
        aligned = cv2.imread(aligned_path, cv2.IMREAD_COLOR)

        if mask is None or aligned is None:
            print(f"  [SKIP] Could not read: {img_name}")
            continue

        base = os.path.splitext(img_name)[0]
        vis, rois = extract_rois(aligned, mask, defect, base)

        # Save visualisation
        cv2.imwrite(os.path.join(VIS_DIR, f"{defect}_{img_name}"), vis)

        for idx, roi in enumerate(rois):
            all_rois_for_class.append((roi, base, idx))

        print(f"  [{defect}] {img_name} → {len(rois)} ROIs")

    # Shuffle and split
    random.shuffle(all_rois_for_class)
    n = len(all_rois_for_class)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val   = int(n * SPLIT_RATIOS[1])

    splits_data = {
        "train": all_rois_for_class[:n_train],
        "val":   all_rois_for_class[n_train:n_train + n_val],
        "test":  all_rois_for_class[n_train + n_val:],
    }

    for split, items in splits_data.items():
        for roi, base, idx in items:
            out_path = os.path.join(ROI_DIR, split, defect, f"{base}_roi_{idx}.png")
            cv2.imwrite(out_path, roi)

    class_total = len(all_rois_for_class)
    total_rois += class_total
    print(f"\n  [{defect}] Total ROIs: {class_total}  "
          f"(train={len(splits_data['train'])}, "
          f"val={len(splits_data['val'])}, "
          f"test={len(splits_data['test'])})\n")

print("=" * 60)
print(f"MODULE 2 COMPLETE — Total ROIs extracted: {total_rois}")
print(f"Outputs saved to: {MODULE2_OUTPUT_DIR}")
print("=" * 60)
