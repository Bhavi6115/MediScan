import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from PIL import Image

# --- PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "resnet50_finetuned.keras")
IMG_SIZE = (224, 224)
LAST_CONV_LAYER = "conv5_block3_out"

st.set_page_config(page_title="MediScan — Pneumonia Detection", layout="wide")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def make_gradcam(img_array, model):
    _ = model.predict(img_array, verbose=0)
    base_model = model.layers[0]
    last_conv_layer = base_model.get_layer(LAST_CONV_LAYER)

    x = last_conv_layer.output
    for layer in model.layers[1:]:
        x = layer(x)

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, x]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = np.nan_to_num(heatmap.numpy())
    return heatmap


def overlay_gradcam(orig_img_rgb, heatmap, alpha=0.4):
    img = cv2.resize(orig_img_rgb, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)
    jet = plt.colormaps.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)

    superimposed = jet_heatmap * alpha + img
    return np.clip(superimposed, 0, 255).astype("uint8")


# --- UI ---
st.title("🩻 MediScan — Medical Image Classification")
st.markdown(
    "Upload a Chest X-ray image to detect **NORMAL** vs **PNEUMONIA** "
    "with Grad-CAM explainability."
)

model = load_model()
uploaded_file = st.file_uploader(
    "Upload Chest X-Ray (JPG / PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    orig_rgb = np.array(pil_img)

    img_resized = pil_img.resize(IMG_SIZE)
    img_array = np.array(img_resized).astype("float32") / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    with st.spinner("Analyzing X-ray and generating Grad-CAM..."):
        pred_prob = float(model.predict(img_batch, verbose=0)[0][0])
        label = "PNEUMONIA" if pred_prob > 0.5 else "NORMAL"
        confidence = pred_prob if pred_prob > 0.5 else (1.0 - pred_prob)

        heatmap = make_gradcam(img_batch, model)
        cam_img = overlay_gradcam(orig_rgb, heatmap)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original X-Ray")
        st.image(pil_img, use_container_width=True)

    with col2:
        st.subheader("Grad-CAM Heatmap")
        st.image(cam_img, use_container_width=True)

    with col3:
        st.subheader("Prediction")
        if label == "PNEUMONIA":
            st.error(f"### {label}\n**Confidence:** {confidence*100:.2f}%")
        else:
            st.success(f"### {label}\n**Confidence:** {confidence*100:.2f}%")
        st.progress(min(confidence, 1.0))
        st.caption(f"Raw Pneumonia Probability: `{pred_prob:.4f}`")
else:
    st.info("Please upload a chest X-ray image to start.")