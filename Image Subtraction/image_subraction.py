"""
Module 1: Dataset Setup and Image Subtraction
=============================================
Tasks:
  - Set up and inspect DeepPCB dataset.
  - Align and preprocess image pairs (template and test).
  - Apply image subtraction to obtain defect difference maps.
  - Use thresholding (Otsu's method) and filters to highlight defect regions.

Deliverables:
  - Cleaned and aligned dataset
  - Subtraction and thresholding script
  - Sample defect-highlighted images
"""

import cv2
import numpy as np
import os

# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# DeepPCB dataset root — update this path to your local dataset location
# Expected structure:
#   DATASET_ROOT/
#     <defect_class>/
#       <id>_temp.jpg   (template / reference PCB image)
#       <id>_test.jpg   (test / defective PCB image)
DATASET_ROOT = os.path.join(SCRIPT_DIR, "DeepPCB_dataset")

MODULE1_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "module1_output")

DEFECT_CLASSES = [
    "Missing_hole",
    "Mouse_bite",
    "Open_circuit",
    "Short",
    "Spur",
    "Spurious_copper"
]

# Output sub-directories
ALIGNED_DIR  = os.path.join(MODULE1_OUTPUT_DIR, "aligned")
MASK_DIR     = os.path.join(MODULE1_OUTPUT_DIR, "defect_masks")
DIFF_DIR     = os.path.join(MODULE1_OUTPUT_DIR, "diff_maps")
SAMPLE_DIR   = os.path.join(MODULE1_OUTPUT_DIR, "sample_highlights")

for d in DEFECT_CLASSES:
    os.makedirs(os.path.join(ALIGNED_DIR, d), exist_ok=True)
    os.makedirs(os.path.join(MASK_DIR,    d), exist_ok=True)
    os.makedirs(os.path.join(DIFF_DIR,    d), exist_ok=True)
    os.makedirs(os.path.join(SAMPLE_DIR,  d), exist_ok=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def align_images(template_bgr, test_bgr):
    """
    Align test image to template using ORB feature matching + homography.
    Returns the warped test image (same size as template).
    """
    h, w = template_bgr.shape[:2]

    # Convert to grayscale for feature detection
    gray_tmpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(test_bgr,     cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(5000)
    kp1, d1 = orb.detectAndCompute(gray_tmpl, None)
    kp2, d2 = orb.detectAndCompute(gray_test, None)

    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        # Cannot align — return test image resized to template size
        return cv2.resize(test_bgr, (w, h))

    matcher  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches  = matcher.match(d1, d2)
    matches  = sorted(matches, key=lambda x: x.distance)
    # Keep top 90 %
    matches  = matches[:max(4, int(len(matches) * 0.9))]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    if H is None:
        return cv2.resize(test_bgr, (w, h))

    aligned = cv2.warpPerspective(test_bgr, H, (w, h))
    return aligned


def compute_defect_mask(template_bgr, aligned_bgr):
    """
    Compute a binary defect mask using:
      1. Median blur pre-processing
      2. Absolute difference (subtraction)
      3. Otsu's thresholding
      4. Morphological closing + opening to clean noise
    Returns:
      diff_gray  — grayscale difference map
      mask       — binary defect mask (uint8, 0/255)
    """
    # Pre-process: median blur to suppress noise
    tmpl_blur   = cv2.medianBlur(template_bgr, 5)
    aligned_blur = cv2.medianBlur(aligned_bgr,  5)

    # Absolute difference (image subtraction)
    diff = cv2.absdiff(tmpl_blur, aligned_blur)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Otsu's thresholding
    _, mask = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological closing — fill small holes inside defect regions
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Morphological opening — remove tiny isolated noise specks
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    return diff_gray, mask


def create_highlight_overlay(test_bgr, mask):
    """
    Overlay the defect mask on the test image in red for visualisation.
    """
    overlay = test_bgr.copy()
    overlay[mask == 255] = (0, 0, 255)   # Red highlight
    blended = cv2.addWeighted(test_bgr, 0.6, overlay, 0.4, 0)
    return blended


# ============================================================
# MAIN PIPELINE
# ============================================================

total_pairs = 0
processed   = 0

print("=" * 60)
print("MODULE 1 — Image Subtraction & Defect Mask Generation")
print("=" * 60)

for defect in DEFECT_CLASSES:
    class_dir = os.path.join(DATASET_ROOT, defect)
    if not os.path.isdir(class_dir):
        print(f"[WARN] Class folder not found: {class_dir}")
        continue

    # Collect all template files (files ending with _temp.jpg or _temp.png)
    all_files = os.listdir(class_dir)
    template_files = [f for f in all_files if "_temp" in f]

    print(f"\n[{defect}] Found {len(template_files)} template images.")

    for tmpl_name in template_files:
        # Derive the corresponding test filename
        base     = tmpl_name.replace("_temp.jpg", "").replace("_temp.png", "")
        ext      = ".jpg" if tmpl_name.endswith(".jpg") else ".png"
        test_name = base + "_test" + ext

        tmpl_path = os.path.join(class_dir, tmpl_name)
        test_path = os.path.join(class_dir, test_name)

        if not os.path.exists(test_path):
            print(f"  [SKIP] No test image for: {tmpl_name}")
            continue

        total_pairs += 1

        template_bgr = cv2.imread(tmpl_path)
        test_bgr     = cv2.imread(test_path)

        if template_bgr is None or test_bgr is None:
            print(f"  [ERROR] Could not read image pair: {base}")
            continue

        # Step 1 — Align test image to template
        aligned_bgr = align_images(template_bgr, test_bgr)

        # Step 2 — Compute defect mask via subtraction + Otsu
        diff_gray, mask = compute_defect_mask(template_bgr, aligned_bgr)

        # Step 3 — Create highlight overlay
        highlight = create_highlight_overlay(aligned_bgr, mask)

        # Save outputs
        out_name = base + ".png"
        cv2.imwrite(os.path.join(ALIGNED_DIR, defect, out_name), aligned_bgr)
        cv2.imwrite(os.path.join(MASK_DIR,    defect, out_name), mask)
        cv2.imwrite(os.path.join(DIFF_DIR,    defect, out_name), diff_gray)
        cv2.imwrite(os.path.join(SAMPLE_DIR,  defect, out_name), highlight)

        processed += 1
        print(f"  [OK] {base} — mask pixels: {np.sum(mask == 255)}")

print("\n" + "=" * 60)
print(f"MODULE 1 COMPLETE — Processed {processed}/{total_pairs} image pairs.")
print(f"Outputs saved to: {MODULE1_OUTPUT_DIR}")
print("=" * 60)
