import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import io
import time
from datetime import datetime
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
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

HISTORY_CSV = os.path.join(REPORTS_DIR, "prediction_history.csv")

# ⚠️ PASTE YOUR GOOGLE DRIVE FILE ID HERE:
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

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1322 0%, #060a12 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.15);
}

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

.result-ignored {
    background: linear-gradient(135deg, rgba(148, 163, 184, 0.16), rgba(30, 41, 59, 0.35));
    border: 1px solid rgba(148, 163, 184, 0.4);
}

.result-label {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    margin-bottom: 4px;
}

.result-pneumonia .result-label { color: #fca5a5; }
.result-normal .result-label { color: #6ee7b7; }
.result-ignored .result-label { color: #cbd5e1; }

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

[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.55);
    border: 1.5px dashed rgba(56, 189, 248, 0.42);
    border-radius: 16px;
    padding: 10px 14px;
}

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
#  UPGRADED X-RAY GUARD (REJECTS PHOTOS + DARK/BRIGHT UI SCREENSHOTS)
# =========================================================
def is_chest_xray(pil_img: Image.Image):
    """
    Rejects non-radiographs:
    - Color photos/selfies
    - Bright or dark-mode UI/code screenshots
    - Text-heavy images, logos, blank images
    - Non-symmetric / extreme aspect ratio images
    Returns: (is_valid: bool, reason: str)
    """
    rgb = pil_img.convert("RGB")
    arr = np.array(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    gray = np.mean(arr, axis=2)

    # 1. Color check using 95th percentile (catches colored UI accents in dark screenshots too)
    spread = np.max(arr, axis=2) - np.min(arr, axis=2)
    mean_spread = float(np.mean(spread))
    p95_spread = float(np.percentile(spread, 95))
    if mean_spread > 14.0 or p95_spread > 24.0:
        return False, "Color photograph / UI screenshot detected. Chest X-rays must be grayscale/monochrome."

    # 2. Blank / near-constant image check
    if float(gray.std()) < 14.0:
        return False, "Image is nearly blank or lacks radiographic contrast."

    # 3. Aspect ratio check (rejects 16:9 desktop screenshots, panoramas, thin strips)
    aspect = w / max(h, 1)
    if aspect < 0.45 or aspect > 1.55:
        return False, f"Non-radiograph aspect ratio ({aspect:.2f}). Expected a square/portrait chest X-ray."

    # 4. Flat-region check (UI panels/backgrounds have huge solid-color flat areas)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    flat_ratio = float(np.mean(grad_mag < 2.5))
    if flat_ratio > 0.52:
        return False, "Large flat UI/background regions detected. This looks like a screenshot, not an X-ray."

    # 5. Axis-aligned edge check (UI borders + text are strictly horizontal/vertical)
    strong_edges = grad_mag > 25.0
    edge_count = int(np.sum(strong_edges))
    if edge_count > 0:
        gx_s = np.abs(gx[strong_edges])
        gy_s = np.abs(gy[strong_edges])
        axis_aligned = np.mean((gx_s < 0.18 * gy_s) | (gy_s < 0.18 * gx_s))
        if float(axis_aligned) > 0.84:
            return False, "Sharp horizontal/vertical UI or text edges detected (screenshot/code image)."

    # 6. Bimodal extreme black/white check (dark-mode IDE/screenshots have mostly pure dark + bright text)
    dark_extreme = float(np.mean(gray < 22.0))
    bright_extreme = float(np.mean(gray > 238.0))
    if (dark_extreme + bright_extreme) > 0.68:
        return False, "High-contrast dark/light UI pattern detected. Not a chest radiograph."

    # 7. Central chest region must contain genuine radiographic texture (not flat dark UI panel)
    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    center = gray[y1:y2, x1:x2]
    center_std = float(np.std(center))
    center_grad = float(np.mean(grad_mag[y1:y2, x1:x2] > 4.0))
    if center_std < 18.0 or center_grad < 0.20:
        return False, "Central region lacks lung/rib radiographic texture (looks like a UI screenshot or flat graphic)."

    # 8. Bilateral symmetry check (left vs right lung fields)
    small = cv2.resize(gray, (128, 128))
    sym_corr = float(np.corrcoef(small.flatten(), np.fliplr(small).flatten())[0, 1])
    if sym_corr < 0.22:
        return False, "Image lacks bilateral chest symmetry. This does not appear to be a chest X-ray."

    # 9. Bright background photo check (regular bright-background photos)
    b = max(2, int(min(h, w) * 0.08))
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True
    dark_border_ratio = float(np.mean(gray[border_mask] < 50.0))

    ch, cw = max(1, h // 10), max(1, w // 10)
    corners = [
        gray[:ch, :cw],
        gray[:ch, -cw:],
        gray[-ch:, :cw],
        gray[-ch:, -cw:],
    ]
    corner_mean = float(np.mean([c.mean() for c in corners]))
    if corner_mean > 140.0 and dark_border_ratio < 0.02:
        return False, "Bright background detected. This looks like a regular photo, not a chest radiograph."

    return True, "Valid chest X-ray format."


# =========================================================
#  HISTORY STORAGE (SESSION + CSV)
# =========================================================
HISTORY_COLS = [
    "timestamp",
    "filename",
    "source",
    "status",
    "confidence_pct",
    "pneumonia_prob",
    "inference_ms",
    "reason",
]


def load_history_from_csv():
    if os.path.exists(HISTORY_CSV):
        try:
            df = pd.read_csv(HISTORY_CSV)
            for col in HISTORY_COLS:
                if col not in df.columns:
                    df[col] = ""
            return df[HISTORY_COLS].to_dict("records")
        except Exception:
            return []
    return []


def init_history():
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = load_history_from_csv()


def save_history_to_csv():
    try:
        df = pd.DataFrame(st.session_state["prediction_history"], columns=HISTORY_COLS)
        df.to_csv(HISTORY_CSV, index=False)
    except Exception:
        pass


def append_history(record: dict):
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    st.session_state["prediction_history"].append(record)
    save_history_to_csv()


init_history()


# =========================================================
#  MODEL LOADING + WARMUP
# =========================================================
@st.cache_resource
def load_model():
    candidates = [
        os.path.join(MODELS_DIR, "resnet50_finetuned.keras"),
        os.path.join(MODELS_DIR, "resnet50_finetuned.h5"),
        os.path.join(MODELS_DIR, "resnet50_best.keras"),
    ]

    loaded_model = None
    loaded_name = None

    for path in candidates:
        if os.path.exists(path):
            loaded_model = tf.keras.models.load_model(path, compile=False)
            loaded_name = os.path.basename(path)
            break

    if loaded_model is None:
        if GDRIVE_FILE_ID and "PASTE_YOUR" not in GDRIVE_FILE_ID:
            import gdown
            target_path = os.path.join(MODELS_DIR, "resnet50_finetuned.h5")
            url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
            gdown.download(url, target_path, quiet=False)
            if os.path.exists(target_path):
                loaded_model = tf.keras.models.load_model(target_path, compile=False)
                loaded_name = "resnet50_finetuned.h5"

    if loaded_model is None:
        raise FileNotFoundError(
            "Model weights not found. Place resnet50_finetuned.keras/.h5 in models/ "
            "or set GDRIVE_FILE_ID in app/streamlit_app.py."
        )

    try:
        dummy = tf.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=tf.float32)
        _ = loaded_model(dummy, training=False)
    except Exception:
        pass

    return loaded_model, loaded_name


# =========================================================
#  GRAD-CAM ENGINE
# =========================================================
def make_gradcam(img_array, model):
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
        loss = preds[:, 0] if prob >= 0.5 else (1.0 - preds[:, 0])

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return np.nan_to_num(heatmap.numpy())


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
        Real-time Chest X-ray classification with <b>ResNet50 Transfer Learning</b>,
        <b>Grad-CAM Explainability</b>, live inference latency (<b>&lt;3s/image</b>), and prediction history.
        Non-X-ray uploads (photos, logos, UI/code screenshots) are automatically ignored.
    </div>
    <div class="badge-row">
        <span class="pill">ResNet50 Fine-Tuned</span>
        <span class="pill-green pill">95.27% Val Accuracy</span>
        <span class="pill-green pill">ROC-AUC 0.928</span>
        <span class="pill-purple pill">Grad-CAM Explainability</span>
        <span class="pill">Real-Time History</span>
        <span class="pill">X-Ray Guard</span>
        <span class="pill-green pill">&lt; 3s Inference</span>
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
    st.markdown("### 🛡️ X-Ray Guard")
    st.caption(
        "Rejects color photos, selfies, logos, bright photos, and both bright/dark-mode "
        "UI or code screenshots before inference."
    )

    st.divider()
    st.markdown("### 🕒 Session Summary")
    hist = st.session_state.get("prediction_history", [])
    st.write(f"**Logged scans:** {len(hist)}")
    if hist:
        last = hist[-1]
        st.caption(f"Last: `{last.get('status', '-')}` — {last.get('inference_ms', 0)} ms")

    st.divider()
    st.markdown("### ⚠️ Clinical Notice")
    st.caption(
        "Research/educational prototype only. Not a medical device. "
        "Always confirm with a certified radiologist."
    )

# =========================================================
#  TABS
# =========================================================
tab_single, tab_batch, tab_history = st.tabs([
    "🔍 Single X-Ray Analysis",
    "📦 Batch Prediction & CSV",
    "📈 Real-Time History & Analytics",
])

# ---------------------------------------------------------
#  TAB 1 — SINGLE
# ---------------------------------------------------------
with tab_single:
    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="single_upload",
    )

    if uploaded_file is not None and model_ready:
        pil_img = Image.open(uploaded_file).convert("RGB")
        valid_xray, reason = is_chest_xray(pil_img)

        if not valid_xray:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            append_history({
                "timestamp": ts,
                "filename": uploaded_file.name,
                "source": "single",
                "status": "IGNORED",
                "confidence_pct": 0.0,
                "pneumonia_prob": "",
                "inference_ms": 0.0,
                "reason": reason,
            })
            st.markdown(f"""
            <div class="result-card result-ignored">
                <div class="result-label">🚫 IGNORED — NOT A CHEST X-RAY</div>
                <div class="result-conf">Reason: {reason}</div>
                <div class="result-sub">This upload was logged to history but skipped before inference.</div>
            </div>
            """, unsafe_allow_html=True)
            st.image(pil_img, width=320, caption="Ignored upload")
        else:
            img_batch, orig_rgb = preprocess_pil(pil_img)

            with st.spinner("Running real-time inference and generating Grad-CAM..."):
                t0 = time.perf_counter()
                pred_prob = float(model.predict(img_batch, verbose=0)[0][0])
                inference_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                heatmap = make_gradcam(img_batch, model)
                gradcam_ms = (time.perf_counter() - t1) * 1000.0

                label = "PNEUMONIA" if pred_prob >= 0.5 else "NORMAL"
                confidence = pred_prob if pred_prob >= 0.5 else (1.0 - pred_prob)
                orig_disp, heat_only, cam_overlay = overlay_gradcam(orig_rgb, heatmap)

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            append_history({
                "timestamp": ts,
                "filename": uploaded_file.name,
                "source": "single",
                "status": label,
                "confidence_pct": round(confidence * 100, 2),
                "pneumonia_prob": round(pred_prob, 4),
                "inference_ms": round(inference_ms, 1),
                "reason": "Valid chest X-ray",
            })
            st.toast(
                f"✅ {label} ({confidence*100:.1f}%) — Inference {inference_ms:.0f} ms",
                icon="⚡",
            )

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
                st.caption("Red/Yellow = highest contribution • Blue = low contribution")

            with col3:
                st.markdown("#### 🎯 Real-Time Prediction")
                card_cls = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
                st.markdown(f"""
                <div class="result-card {card_cls}">
                    <div class="result-label">{label}</div>
                    <div class="result-conf">Confidence: {confidence * 100:.2f}%</div>
                    <div class="result-sub">Raw Pneumonia Probability: {pred_prob:.4f}</div>
                    <div class="result-sub">⚡ Inference: {inference_ms:.0f} ms (&lt;3s) • Grad-CAM: {gradcam_ms:.0f} ms</div>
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
                        <div class="metric-val">{inference_ms:.0f} ms</div>
                        <div class="metric-lbl">Inference</div>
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
                    st.image(heat_only, use_container_width=True)

    elif uploaded_file is not None and not model_ready:
        st.warning("Please fix model loading first.")
    else:
        st.info("Upload a Chest X-ray image above. Non-X-rays (photos, screenshots) are automatically ignored and logged.")

# ---------------------------------------------------------
#  TAB 2 — BATCH
# ---------------------------------------------------------
with tab_batch:
    st.markdown(
        "Upload multiple Chest X-ray images. Non-X-rays (photos, logos, UI/code screenshots) "
        "are automatically ignored, and every result is stored in the live history tab."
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

        progress_bar = st.progress(0)
        status_text = st.empty()
        total_files = len(batch_files)

        for idx, f in enumerate(batch_files):
            status_text.caption(f"Processing {idx + 1}/{total_files}: {f.name}")
            try:
                pil_img = Image.open(f).convert("RGB")
                valid_xray, reason = is_chest_xray(pil_img)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                if not valid_xray:
                    append_history({
                        "timestamp": ts,
                        "filename": f.name,
                        "source": "batch",
                        "status": "IGNORED",
                        "confidence_pct": 0.0,
                        "pneumonia_prob": "",
                        "inference_ms": 0.0,
                        "reason": reason,
                    })
                    rows.append({
                        "Filename": f.name,
                        "Prediction": "IGNORED (Not X-Ray)",
                        "Confidence (%)": 0.0,
                        "Pneumonia Probability": "",
                        "Normal Probability": "",
                        "Inference (ms)": 0.0,
                        "Reason": reason,
                    })
                    previews.append((f.name, np.array(pil_img.resize((180, 180))), "IGNORED", 0.0))
                else:
                    img_batch, orig_rgb = preprocess_pil(pil_img)

                    t0 = time.perf_counter()
                    prob = float(model.predict(img_batch, verbose=0)[0][0])
                    inference_ms = (time.perf_counter() - t0) * 1000.0

                    lbl = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
                    conf = prob if prob >= 0.5 else (1.0 - prob)

                    append_history({
                        "timestamp": ts,
                        "filename": f.name,
                        "source": "batch",
                        "status": lbl,
                        "confidence_pct": round(conf * 100, 2),
                        "pneumonia_prob": round(prob, 4),
                        "inference_ms": round(inference_ms, 1),
                        "reason": "Valid chest X-ray",
                    })

                    rows.append({
                        "Filename": f.name,
                        "Prediction": lbl,
                        "Confidence (%)": round(conf * 100, 2),
                        "Pneumonia Probability": round(prob, 4),
                        "Normal Probability": round(1.0 - prob, 4),
                        "Inference (ms)": round(inference_ms, 1),
                        "Reason": "Valid chest X-ray",
                    })
                    previews.append((f.name, np.array(pil_img.resize((180, 180))), lbl, conf))

            except Exception as ex:
                rows.append({
                    "Filename": f.name,
                    "Prediction": f"ERROR: {ex}",
                    "Confidence (%)": 0.0,
                    "Pneumonia Probability": "",
                    "Normal Probability": "",
                    "Inference (ms)": 0.0,
                    "Reason": str(ex),
                })

            progress_bar.progress((idx + 1) / total_files)

        status_text.caption("✅ Batch complete")
        st.toast(f"Processed {total_files} images", icon="📦")

        df = pd.DataFrame(rows)
        st.markdown("#### 📋 Batch Results")
        st.dataframe(df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns([1, 2])
        with c1:
            counts = df["Prediction"].value_counts().to_dict()
            st.markdown("##### Summary")
            st.write(f"**Total Uploaded:** {len(df)}")
            st.write(f"**PNEUMONIA:** {counts.get('PNEUMONIA', 0)}")
            st.write(f"**NORMAL:** {counts.get('NORMAL', 0)}")
            st.write(f"**IGNORED (Not X-Ray):** {counts.get('IGNORED (Not X-Ray)', 0)}")

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Batch Results CSV",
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
                    if lbl == "IGNORED":
                        st.caption(f"⚪ IGNORED\n{fname[:16]}")
                    else:
                        color = "🔴" if lbl == "PNEUMONIA" else "🟢"
                        st.caption(f"{color} {lbl} ({conf*100:.1f}%)\n{fname[:16]}")
    elif batch_files and not model_ready:
        st.warning("Model not loaded.")
    else:
        st.info("Upload multiple X-ray files above to generate a batch report.")

# ---------------------------------------------------------
#  TAB 3 — REAL-TIME HISTORY & ANALYTICS
# ---------------------------------------------------------
with tab_history:
    hist = st.session_state.get("prediction_history", [])

    st.markdown("### 📈 Live Prediction History & Analytics")

    if not hist:
        st.info("No scans yet. Run a Single or Batch prediction to populate the live history.")
    else:
        dfh = pd.DataFrame(hist, columns=HISTORY_COLS)

        total_scans = len(dfh)
        n_pneumonia = int((dfh["status"] == "PNEUMONIA").sum())
        n_normal = int((dfh["status"] == "NORMAL").sum())
        n_ignored = int((dfh["status"] == "IGNORED").sum())
        valid_ms = pd.to_numeric(dfh["inference_ms"], errors="coerce").fillna(0)
        avg_ms = float(valid_ms[valid_ms > 0].mean()) if (valid_ms > 0).any() else 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Scans", total_scans)
        m2.metric("Pneumonia", n_pneumonia)
        m3.metric("Normal", n_normal)
        m4.metric("Ignored", n_ignored)
        m5.metric("Avg Inference", f"{avg_ms:.0f} ms", " <3s ✅" if avg_ms < 3000 else " >3s")

        st.divider()
        c_left, c_right = st.columns([1.1, 1.4])

        with c_left:
            st.markdown("#### 📊 Status Distribution")
            dist = dfh["status"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.6))
            fig.patch.set_alpha(0.0)
            ax.set_facecolor((0, 0, 0, 0))
            colors_map = {"PNEUMONIA": "#ef4444", "NORMAL": "#10b981", "IGNORED": "#94a3b8"}
            bar_colors = [colors_map.get(k, "#38bdf8") for k in dist.index]
            ax.bar(dist.index, dist.values, color=bar_colors)
            ax.tick_params(colors="#cbd5e1")
            for spine in ax.spines.values():
                spine.set_color((1, 1, 1, 0.15))
            ax.set_ylabel("Count", color="#94a3b8")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with c_right:
            st.markdown("#### 🕒 Recent Timeline")
            recent = dfh.tail(12).iloc[::-1].copy()
            st.dataframe(recent, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 🗂️ Full History Log")
        filter_opt = st.selectbox("Filter by status", ["ALL", "PNEUMONIA", "NORMAL", "IGNORED"])
        view = dfh if filter_opt == "ALL" else dfh[dfh["status"] == filter_opt]
        st.dataframe(view.iloc[::-1], use_container_width=True, hide_index=True)

        d1, d2, d3 = st.columns(3)
        with d1:
            hist_csv = dfh.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Full History CSV",
                data=hist_csv,
                file_name="mediscan_prediction_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            if st.button("🔄 Refresh History", use_container_width=True):
                st.rerun()
        with d3:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state["prediction_history"] = []
                save_history_to_csv()
                st.toast("History cleared", icon="🧹")
                st.rerun()

# =========================================================
#  FOOTER
# =========================================================
st.markdown("""
<div class="footer-note">
    <b>⚠️ Medical Disclaimer:</b> MediScan is an educational/research prototype developed for the
    CodeAnova Machine Learning Internship. It is <b>not</b> FDA/CE certified and must <b>not</b>
    be used as a substitute for professional medical diagnosis.
</div>
""", unsafe_allow_html=True)