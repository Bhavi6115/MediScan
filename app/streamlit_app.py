import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
import streamlit as st

# =========================================================
#  CONFIG & PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Paste your Google Drive FILE ID here for cloud deployment
GDRIVE_FILE_ID = "1EacaSjSELXFhNg7X47WAR_Cpwc6iQrUM"

IMG_SIZE = (224, 224)
DISPLAY_SIZE = (512, 512)
LAST_CONV_LAYER = "conv5_block3_out"

st.set_page_config(
    page_title="MediScan AI — Pneumonia Detection",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
#  CUSTOM CSS — MODERN CLINICAL DARK UI
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at top left, #0f1c2e 0%, #070b12 65%, #05080f 100%);
    color: #e2e8f0;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1350px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1322 0%, #060a12 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.15);
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.14) 0%, rgba(6, 182, 212, 0.07) 50%, rgba(15, 23, 42, 0.85) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);
}

.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38bdf8 0%, #2dd4bf 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px 0;
}

.hero-subtitle {
    color: #94a3b8;
    font-size: 0.98rem;
    margin: 0 0 16px 0;
    max-width: 820px;
    line-height: 1.55;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.pill {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.12);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.3);
}

.pill-green {
    background: rgba(16, 185, 129, 0.13);
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.35);
}

.pill-purple {
    background: rgba(167, 139, 250, 0.13);
    color: #c4b5fd;
    border-color: rgba(167, 139, 250, 0.35);
}

/* Prediction Result Cards */
.result-card {
    border-radius: 18px;
    padding: 22px 24px;
    margin-bottom: 16px;
    border: 1px solid rgba(255,255,255,0.08);
    background: rgba(15, 23, 42, 0.78);
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
}

.result-pneumonia {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.20), rgba(127, 29, 29, 0.25));
    border: 1px solid rgba(248, 113, 113, 0.45);
}

.result-normal {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(6, 78, 59, 0.25));
    border: 1px solid rgba(52, 211, 153, 0.45);
}

.result-label {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    margin-bottom: 4px;
}

.result-pneumonia .result-label { color: #fca5a5; }
.result-normal .result-label { color: #6ee7b7; }

.result-conf {
    font-size: 1.05rem;
    color: #e2e8f0;
    font-weight: 600;
}

.result-sub {
    font-size: 0.84rem;
    color: #94a3b8;
    margin-top: 6px;
}

/* Metric mini cards */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 12px;
}

.metric-box {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 14px 16px;
    text-align: center;
}

.metric-val {
    font-size: 1.25rem;
    font-weight: 800;
    color: #38bdf8;
}

.metric-lbl {
    font-size: 0.75rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 3px;
}

/* Uploader */
[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.55);
    border: 1.5px dashed rgba(56, 189, 248, 0.42);
    border-radius: 16px;
    padding: 10px 14px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    padding-bottom: 6px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 8px 18px;
    color: #94a3b8;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: rgba(56, 189, 248, 0.16) !important;
    color: #7dd3fc !important;
    border-color: rgba(56, 189, 248, 0.45) !important;
}

/* Footer disclaimer */
.footer-note {
    margin-top: 34px;
    padding: 16px 20px;
    border-radius: 14px;
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.28);
    color: #fcd34d;
    font-size: 0.84rem;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
#  MODEL LOADING (LOCAL + CLOUD AUTO-DOWNLOAD)
# =========================================================
@st.cache_resource
def load_model():
    candidates = [
        os.path.join(MODELS_DIR, "resnet50_finetuned.keras"),
        os.path.join(MODELS_DIR, "resnet50_finetuned.h5"),
        os.path.join(MODELS_DIR, "resnet50_best.keras"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False), os.path.basename(path)

    # If not found locally, try downloading from Google Drive (cloud only)
    if GDRIVE_FILE_ID and "PASTE_YOUR" not in GDRIVE_FILE_ID:
        import gdown  # Lazy import so local runs don't require gdown
        target_path = os.path.join(MODELS_DIR, "resnet50_finetuned.h5")
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, target_path, quiet=False)
        if os.path.exists(target_path):
            return tf.keras.models.load_model(target_path, compile=False), "resnet50_finetuned.h5"

    raise FileNotFoundError(
        "Model weights not found. Place resnet50_finetuned.keras/.h5 in models/ "
        "or set GDRIVE_FILE_ID in app/streamlit_app.py."
    )


# =========================================================
#  GRAD-CAM ENGINE (KERAS 3 COMPATIBLE)
# =========================================================
def make_gradcam(img_array, model):
    # Force graph build
    _ = model.predict(img_array, verbose=0)

    base_model = model.layers[0]
    last_conv_layer = base_model.get_layer(LAST_CONV_LAYER)

    x = last_conv_layer.output
    for layer in model.layers[1:]:
        x = layer(x)

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, x],
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        prob = float(preds[0][0])
        if prob >= 0.5:
            loss = preds[:, 0]          # Pneumonia evidence
        else:
            loss = 1.0 - preds[:, 0]    # Normal evidence

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    heatmap = np.nan_to_num(heatmap.numpy())
    return heatmap


def overlay_gradcam(orig_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42):
    img = cv2.resize(orig_rgb, DISPLAY_SIZE)
    hm = cv2.resize(heatmap, DISPLAY_SIZE, interpolation=cv2.INTER_CUBIC)
    hm = np.clip(hm, 0, 1)

    jet = matplotlib.colormaps.get_cmap("jet")
    jet_rgb = (jet(hm)[..., :3] * 255).astype(np.uint8)

    overlaid = (jet_rgb * alpha + img * (1.0 - alpha)).astype(np.uint8)
    return img, jet_rgb, np.clip(overlaid, 0, 255).astype(np.uint8)


def preprocess_pil(pil_img: Image.Image):
    rgb = pil_img.convert("RGB")
    resized = rgb.resize(IMG_SIZE)
    arr = np.array(resized).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0), np.array(rgb)


# =========================================================
#  HERO HEADER
# =========================================================
st.markdown("""
<div class="hero-card">
    <div class="hero-title">🩻 MediScan AI — Pneumonia Detection</div>
    <div class="hero-subtitle">
        Deep learning chest X-ray classifier built with <b>ResNet50 Transfer Learning</b>
        and <b>Grad-CAM Explainability</b>. Upload an X-ray to get an instant classification,
        confidence score, and visual attention heatmap.
    </div>
    <div class="badge-row">
        <span class="pill">ResNet50 Fine-Tuned</span>
        <span class="pill-green pill">95.27% Val Accuracy</span>
        <span class="pill-green pill">ROC-AUC 0.928</span>
        <span class="pill-purple pill">Grad-CAM Explainability</span>
        <span class="pill">TF / Keras</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
#  LOAD MODEL
# =========================================================
try:
    model, model_filename = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    model = None
    model_filename = "Not Loaded"
    st.error(f"⚠️ Model could not be loaded: {e}")

# =========================================================
#  SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("### 🧠 Model Info")
    st.write(f"**Weights:** `{model_filename}`")
    st.write("**Architecture:** ResNet50 + Custom Head")
    st.write("**Input:** 224 × 224 × 3 RGB")
    st.write("**Threshold:** 0.50 (Pneumonia)")

    st.divider()
    st.markdown("### 📊 Validation Results")
    st.metric("Fine-Tuned ResNet50", "95.27%", "+12.53% vs baseline")
    st.metric("Test ROC-AUC", "0.928")
    st.metric("EfficientNet-B0 (2 ep)", "75.70%")

    st.divider()
    st.markdown("### 🖼️ How Grad-CAM Works")
    st.caption(
        "Grad-CAM computes gradients of the predicted class with respect to the "
        "final convolutional block (`conv5_block3_out`) and overlays a jet heatmap. "
        "Red/yellow zones indicate regions that strongly influenced the prediction."
    )

    st.divider()
    st.markdown("### ⚠️ Clinical Notice")
    st.caption(
        "Research/educational prototype only. Not a medical device. "
        "Always confirm with a certified radiologist."
    )

# =========================================================
#  TABS: SINGLE PREDICTION + BATCH PREDICTION
# =========================================================
tab_single, tab_batch = st.tabs(["🔍 Single X-Ray Analysis", "📦 Batch Prediction & CSV Export"])

# ---------------------------------------------------------
#  TAB 1 — SINGLE IMAGE + GRAD-CAM
# ---------------------------------------------------------
with tab_single:
    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="single_upload",
    )

    if uploaded_file is not None and model_ready:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_batch, orig_rgb = preprocess_pil(pil_img)

        with st.spinner("Running inference and generating Grad-CAM..."):
            pred_prob = float(model.predict(img_batch, verbose=0)[0][0])
            label = "PNEUMONIA" if pred_prob >= 0.5 else "NORMAL"
            confidence = pred_prob if pred_prob >= 0.5 else (1.0 - pred_prob)
            heatmap = make_gradcam(img_batch, model)
            orig_disp, heat_only, cam_overlay = overlay_gradcam(orig_rgb, heatmap)

        pil_overlay = Image.fromarray(cam_overlay)
        buf = io.BytesIO()
        pil_overlay.save(buf, format="PNG")
        overlay_bytes = buf.getvalue()

        col1, col2, col3 = st.columns([1.1, 1.1, 1.0], gap="large")

        with col1:
            st.markdown("#### 🩻 Original X-Ray")
            st.image(orig_disp, use_container_width=True, caption=f"Uploaded: {uploaded_file.name}")

        with col2:
            st.markdown("#### 🔥 Grad-CAM Attention Overlay")
            st.image(cam_overlay, use_container_width=True)
            st.caption("Red/Yellow = highest contribution to model decision • Blue = low contribution")

        with col3:
            st.markdown("#### 🎯 Prediction")
            card_cls = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
            st.markdown(f"""
            <div class="result-card {card_cls}">
                <div class="result-label">{label}</div>
                <div class="result-conf">Confidence: {confidence * 100:.2f}%</div>
                <div class="result-sub">Raw Pneumonia Probability: {pred_prob:.4f}</div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(min(max(confidence, 0.0), 1.0))

            st.markdown(f"""
            <div class="metric-grid">
                <div class="metric-box">
                    <div class="metric-val">{pred_prob:.3f}</div>
                    <div class="metric-lbl">Pneumonia P</div>
                </div>
                <div class="metric-box">
                    <div class="metric-val">{(1 - pred_prob):.3f}</div>
                    <div class="metric-lbl">Normal P</div>
                </div>
                <div class="metric-box">
                    <div class="metric-val">224px</div>
                    <div class="metric-lbl">Model Input</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            st.download_button(
                label="⬇️ Download Grad-CAM PNG",
                data=overlay_bytes,
                file_name=f"gradcam_{uploaded_file.name.rsplit('.', 1)[0]}.png",
                mime="image/png",
                use_container_width=True,
            )

            with st.expander("View standalone heatmap only"):
                st.image(heat_only, use_container_width=True, caption="Jet colormap heatmap (7×7 upscaled)")

    elif uploaded_file is not None and not model_ready:
        st.warning("Please fix model loading first.")
    else:
        st.info("Drag and drop or browse a Chest X-ray image above to run analysis.")

# ---------------------------------------------------------
#  TAB 2 — BATCH PREDICTION + CSV DOWNLOAD
# ---------------------------------------------------------
with tab_batch:
    st.markdown(
        "Upload multiple Chest X-ray images at once. The app classifies each image and lets you "
        "export all predictions as a **CSV file**."
    )
    batch_files = st.file_uploader(
        "Upload multiple X-rays (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if batch_files and model_ready:
        rows = []
        previews = []

        with st.spinner(f"Processing {len(batch_files)} images..."):
            for f in batch_files:
                try:
                    pil_img = Image.open(f).convert("RGB")
                    img_batch, orig_rgb = preprocess_pil(pil_img)
                    prob = float(model.predict(img_batch, verbose=0)[0][0])
                    lbl = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
                    conf = prob if prob >= 0.5 else (1.0 - prob)
                    rows.append({
                        "Filename": f.name,
                        "Prediction": lbl,
                        "Confidence (%)": round(conf * 100, 2),
                        "Pneumonia Probability": round(prob, 4),
                        "Normal Probability": round(1.0 - prob, 4),
                    })
                    previews.append((f.name, np.array(pil_img.resize((180, 180))), lbl, conf))
                except Exception as ex:
                    rows.append({
                        "Filename": f.name,
                        "Prediction": f"ERROR: {ex}",
                        "Confidence (%)": 0.0,
                        "Pneumonia Probability": 0.0,
                        "Normal Probability": 0.0,
                    })

        df = pd.DataFrame(rows)
        st.markdown("#### 📋 Batch Results")
        st.dataframe(df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns([1, 2])
        with c1:
            counts = df["Prediction"].value_counts().to_dict()
            st.markdown("##### Summary")
            st.write(f"**Total Images:** {len(df)}")
            st.write(f"**PNEUMONIA:** {counts.get('PNEUMONIA', 0)}")
            st.write(f"**NORMAL:** {counts.get('NORMAL', 0)}")

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Results as CSV",
                data=csv_bytes,
                file_name="mediscan_batch_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with c2:
            st.markdown("##### Thumbnail Preview")
            cols = st.columns(5)
            for i, (fname, thumb, lbl, conf) in enumerate(previews[:10]):
                with cols[i % 5]:
                    st.image(thumb, use_container_width=True)
                    color = "🔴" if lbl == "PNEUMONIA" else "🟢"
                    st.caption(f"{color} {lbl} ({conf*100:.1f}%)\n{fname[:16]}")
    elif batch_files and not model_ready:
        st.warning("Model not loaded.")
    else:
        st.info("Upload multiple X-ray files above to generate a batch CSV report.")

# =========================================================
#  FOOTER
