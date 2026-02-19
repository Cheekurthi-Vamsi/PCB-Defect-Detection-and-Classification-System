"""
app.py — Module 5 & 7
======================
PCB Defect Detection Web Application
Streamlit frontend with full backend integration.

Run with:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
import numpy as np
from PIL import Image

# ── Make sure the backend package is importable ──────────────────────────────
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from backend.inference import (
    run_inference_single,
    predictions_to_csv_bytes,
    image_to_png_bytes,
    CLASSES,
    CLASS_COLORS_HEX,
    CLASS_COLORS_RGB,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PCB Defect Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  (premium dark theme)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:   #0d1117;
    --bg-card:      #161b22;
    --bg-card2:     #1c2230;
    --accent:       #58a6ff;
    --accent-red:   #e5534b;
    --accent-green: #3fb950;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --border:       #30363d;
    --radius:       12px;
    --shadow:       0 4px 24px rgba(0,0,0,0.4);
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Main container ── */
.main .block-container {
    padding: 1.5rem 2.5rem 3rem 2.5rem;
    max-width: 1400px;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 40%, #1a2744 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(88,166,255,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #58a6ff, #79c0ff, #3fb950);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem 0;
}
.hero p {
    color: var(--text-muted);
    font-size: 1rem;
    margin: 0;
}

/* ── Cards ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: var(--shadow);
    transition: border-color 0.2s;
}
.card:hover { border-color: var(--accent); }

.card-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
}

/* ── Metric tiles ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}
.metric-tile {
    flex: 1;
    min-width: 130px;
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    text-align: center;
    box-shadow: var(--shadow);
}
.metric-tile .val {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1;
}
.metric-tile .lbl {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Defect badge ── */
.badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #000;
    margin: 0.15rem;
}

/* ── Prediction table ── */
.pred-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.pred-table th {
    background: var(--bg-card2);
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.07em;
    padding: 0.6rem 0.9rem;
    border-bottom: 1px solid var(--border);
    text-align: left;
}
.pred-table td {
    padding: 0.55rem 0.9rem;
    border-bottom: 1px solid var(--border);
    color: var(--text-primary);
}
.pred-table tr:last-child td { border-bottom: none; }
.pred-table tr:hover td { background: rgba(88,166,255,0.05); }

/* ── Confidence bar ── */
.conf-bar-bg {
    background: var(--border);
    border-radius: 999px;
    height: 6px;
    width: 100%;
    margin-top: 4px;
}
.conf-bar-fill {
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(90deg, #58a6ff, #3fb950);
}

/* ── Step indicator ── */
.step-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.5rem;
}
.step-num {
    width: 26px; height: 26px;
    border-radius: 50%;
    background: var(--accent);
    color: #000;
    font-size: 0.75rem;
    font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.step-label { font-size: 0.85rem; color: var(--text-muted); }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: var(--bg-card2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.5rem !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.8rem !important;
    transition: opacity 0.2s, transform 0.1s !important;
    box-shadow: 0 2px 12px rgba(31,111,235,0.4) !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Download buttons ── */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 1.2rem !important;
    box-shadow: 0 2px 10px rgba(35,134,54,0.35) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--accent) !important; }

/* ── Alert ── */
.stAlert { border-radius: var(--radius) !important; }

/* ── Image captions ── */
.img-caption {
    text-align: center;
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 0.5rem 0 1.5rem 0;'>
        <div style='font-size:2.5rem;'>🔬</div>
        <div style='font-size:1rem; font-weight:700; color:#58a6ff;'>PCB Defect AI</div>
        <div style='font-size:0.72rem; color:#8b949e; margin-top:0.2rem;'>Detection & Classification</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Configuration")

    # Model path
    default_model = os.path.join(
        ROOT_DIR, "Model Training and Evaluation",
        "module3_output", "best_model.keras"
    )
    model_path = st.text_input(
        "Model Path",
        value=default_model,
        help="Path to the trained EfficientNetB0 .keras model file"
    )

    st.markdown("---")
    st.markdown("### 📋 Pipeline Steps")
    for num, label in [
        ("1", "Defect Mask (Adaptive)"),
        ("2", "Contour Detection"),
        ("3", "ROI Extraction"),
        ("4", "Classification (CNN)"),
        ("5", "Annotation"),
    ]:
        st.markdown(f"""
        <div class='step-row'>
            <div class='step-num'>{num}</div>
            <div class='step-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏷️ Defect Classes")
    for cls, hex_col in CLASS_COLORS_HEX.items():
        st.markdown(
            f"<span class='badge' style='background:{hex_col};'>{cls.replace('_',' ')}</span>",
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.7rem;color:#8b949e;text-align:center;'>"
        "PCB Defect Detection System<br>Single-Image Inference v2.0"
        "</div>",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class='hero'>
    <h1>🔬 PCB Defect Detection System</h1>
    <p>Upload a standalone PCB image — the AI pipeline will automatically detect
       anomalies and classify defects using EfficientNetB0 (no template required).</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE UPLOAD SECTION (SINGLE IMAGE ONLY)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='card-title'>📤 Upload PCB Image</div>", unsafe_allow_html=True)

test_file = st.file_uploader(
    "Upload PCB image",
    type=["jpg", "jpeg", "png", "bmp", "tif"],
    key="test_upload",
    label_visibility="collapsed"
)

if test_file:
    col_ctr, _ = st.columns([1, 1])
    with col_ctr:
        st.markdown("""
        <div class='card' style='text-align:center;'>
            <div class='card-title'>🖼️ Pre-Analysis Preview</div>
        """, unsafe_allow_html=True)
        st.image(test_file, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# RUN INFERENCE BUTTON
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)

btn_col, _ = st.columns([1, 3])
with btn_col:
    run_btn = st.button("🚀 Run Defect Detection", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE & RESULTS
# ─────────────────────────────────────────────────────────────────────────────

if run_btn:
    if not test_file:
        st.error("⚠️ Please upload a PCB image before running detection.")
    elif not os.path.exists(model_path):
        st.error(
            f"⚠️ Model not found at:\n`{model_path}`\n\n"
            "Please train the model first using **Train.py** (Module 3), "
            "or update the model path in the sidebar."
        )
    else:
        with st.spinner("🔄 Running single-image inference pipeline…"):
            try:
                test_bytes = test_file.getvalue()

                # Call the NEW single-image function
                result = run_inference_single(test_bytes, model_path)

                # Store in session state
                st.session_state["result"] = result

            except Exception as e:
                st.error(f"❌ Inference failed: {e}")
                st.stop()

# ── Display results from session state ──────────────────────────────────────
if "result" in st.session_state:
    result      = st.session_state["result"]
    predictions = result["predictions"]
    elapsed_ms  = result["elapsed_ms"]
    timestamp   = result["timestamp"]

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── METRIC TILES ────────────────────────────────────────────────────────
    n_defects   = len(predictions)
    avg_conf    = (sum(p["confidence"] for p in predictions) / n_defects * 100) if n_defects else 0
    unique_cls  = len(set(p["class"] for p in predictions))

    st.markdown(f"""
    <div class='metric-row'>
        <div class='metric-tile'>
            <div class='val'>{n_defects}</div>
            <div class='lbl'>Defects Found</div>
        </div>
        <div class='metric-tile'>
            <div class='val'>{unique_cls}</div>
            <div class='lbl'>Defect Types</div>
        </div>
        <div class='metric-tile'>
            <div class='val'>{avg_conf:.1f}%</div>
            <div class='lbl'>Avg Confidence</div>
        </div>
        <div class='metric-tile'>
            <div class='val'>{elapsed_ms:.0f}ms</div>
            <div class='lbl'>Inference Time</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Performance gate — Milestone 3 target: ≤ 3 seconds ──────────────────
    if elapsed_ms > 3000:
        st.warning(
            f"⚠️ **Performance Notice**: Inference took `{elapsed_ms:.0f} ms` which exceeds the "
            "target of **≤ 3 000 ms per image** (Milestone 3). "
            "Consider using a GPU or reducing image resolution."
        )
    else:
        st.success(f"✅ Inference completed in **{elapsed_ms:.0f} ms** — within the ≤ 3 s target.")

    # ── IMAGE PANELS ─────────────────────────────────────────────────────────
    st.markdown("### 🖼️ Visual Pipeline Output")

    img_col1, img_col2, img_col3, img_col4 = st.columns(4, gap="small")

    # Note: result keys differ slightly for single mode
    panels = [
        (img_col1, result["original_rgb"],  "Original Input"),
        (img_col2, result["mask_rgb"],      "Defect Mask (Otsu)"),
        (img_col3, result["highlight_rgb"], "Anomaly Heatmap"),
        (img_col4, result["annotated_rgb"], "Annotated Output ✅"),
    ]
    for col, img_arr, caption in panels:
        with col:
            st.image(img_arr, use_container_width=True)
            st.markdown(f"<div class='img-caption'>{caption}</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ANNOTATED IMAGE (large) ───────────────────────────────────────────────
    st.markdown("### 🔍 Annotated Output (Full Size)")
    st.image(result["annotated_rgb"], use_container_width=True)

    # ── PREDICTIONS TABLE ─────────────────────────────────────────────────────
    st.markdown("### 📊 Prediction Results")

    if not predictions:
        st.info("✅ No defects detected in this image.")
    else:
        # Build HTML table
        rows_html = ""
        for i, p in enumerate(predictions, 1):
            hex_col  = CLASS_COLORS_HEX.get(p["class"], "#888")
            conf_pct = p["confidence"] * 100
            x, y, w, h = p["bbox"]
            rows_html += f"""
            <tr>
                <td>{i}</td>
                <td><span class='badge' style='background:{hex_col};'>{p['class'].replace('_',' ')}</span></td>
                <td>
                    {conf_pct:.1f}%
                    <div class='conf-bar-bg'>
                        <div class='conf-bar-fill' style='width:{conf_pct:.1f}%'></div>
                    </div>
                </td>
                <td>{p['cx']}, {p['cy']}</td>
                <td>{x}, {y}, {w}, {h}</td>
            </tr>
            """

        st.markdown(f"""
        <div class='card'>
            <table class='pred-table'>
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Defect Class</th>
                        <th>Confidence</th>
                        <th>Centroid (cx, cy)</th>
                        <th>Bounding Box (x, y, w, h)</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

        # ── Class distribution bar chart ─────────────────────────────────────
        st.markdown("### 📈 Defect Class Distribution")
        from collections import Counter
        import pandas as pd

        counts  = Counter(p["class"] for p in predictions)
        df_dist = pd.DataFrame(
            {"Class": list(counts.keys()), "Count": list(counts.values())}
        ).sort_values("Count", ascending=False)

        st.bar_chart(df_dist.set_index("Class"), use_container_width=True)

    # ── EXPORT SECTION ────────────────────────────────────────────────────────
    st.markdown("### 💾 Export Results")
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    exp_col1, exp_col2, exp_col3 = st.columns(3, gap="medium")

    # Export 1 — Annotated image PNG
    with exp_col1:
        png_bytes = image_to_png_bytes(result["annotated_rgb"])
        st.download_button(
            label="📥 Download Annotated Image",
            data=png_bytes,
            file_name=f"pcb_annotated_{timestamp.replace(':','-')}.png",
            mime="image/png",
            use_container_width=True,
        )
        st.caption("Annotated PNG with bounding boxes")

    # Export 2 — CSV prediction log
    with exp_col2:
        csv_bytes = predictions_to_csv_bytes(predictions, timestamp, elapsed_ms)
        st.download_button(
            label="📥 Download CSV Log",
            data=csv_bytes,
            file_name=f"pcb_predictions_{timestamp.replace(':','-')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Prediction log with all metrics")

    # Export 3 — Mask PNG (was Diff Map)
    with exp_col3:
        mask_bytes = image_to_png_bytes(result["mask_rgb"])
        st.download_button(
            label="📥 Download Defect Mask",
            data=mask_bytes,
            file_name=f"pcb_mask_{timestamp.replace(':','-')}.png",
            mime="image/png",
            use_container_width=True,
        )
        st.caption("Binary defect mask")

    # Export 4 — Evaluation summary TXT
    with exp_col1:  # reuse first column below
        summary_lines = [
            "PCB Defect Detection — Run Evaluation Summary",
            "=" * 50,
            f"Timestamp          : {timestamp}",
            f"Inference Time     : {elapsed_ms:.1f} ms",
            f"Performance Target : {'PASS (≤ 3000 ms)' if elapsed_ms <= 3000 else 'FAIL (> 3000 ms)'}",
            f"Defects Found      : {n_defects}",
            f"Unique Defect Types: {unique_cls}",
            f"Avg Confidence     : {avg_conf:.1f} %",
            "",
            "Defect Details:",
        ]
        for i, p in enumerate(predictions, 1):
            x, y, w, h = p["bbox"]
            summary_lines.append(
                f"  [{i}] Class={p['class']}  Conf={p['confidence']*100:.1f}%"
                f"  Centroid=({p['cx']},{p['cy']})  BBox=[{x},{y},{w},{h}]"
            )
        summary_txt = "\n".join(summary_lines).encode("utf-8")
        st.download_button(
            label="📥 Download Evaluation Report",
            data=summary_txt,
            file_name=f"pcb_eval_report_{timestamp.replace(':','-')}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.caption("Evaluation summary (TXT)")

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Timestamp footer ──────────────────────────────────────────────────────
    st.markdown(
        f"<div style='text-align:right; font-size:0.72rem; color:#8b949e; margin-top:1rem;'>"
        f"Analysis completed at {timestamp} · Inference: {elapsed_ms:.1f} ms"
        f"</div>",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────────────────────────────────────
# EMPTY STATE (no upload yet)
# ─────────────────────────────────────────────────────────────────────────────

elif not run_btn:
    st.markdown("""
    <div style='
        text-align: center;
        padding: 3rem 2rem;
        background: #161b22;
        border: 1px dashed #30363d;
        border-radius: 12px;
        margin-top: 1rem;
    '>
        <div style='font-size: 3rem; margin-bottom: 1rem;'>🔬</div>
        <div style='font-size: 1.1rem; font-weight: 600; color: #e6edf3;'>
            Upload a PCB Image to Start
        </div>
        <div style='font-size: 0.85rem; color: #8b949e; margin-top: 0.5rem;'>
            Upload a <strong>single image</strong> of a potentially defective PCB.<br>
            The system will automatically identify defects and classify them.
        </div>
    </div>
    """, unsafe_allow_html=True)
