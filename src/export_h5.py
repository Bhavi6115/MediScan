import tensorflow as tf
import os

# --- BULLETPROOF PATH FINDER ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

keras_path = os.path.join(MODELS_DIR, "resnet50_finetuned.keras")
h5_path = os.path.join(MODELS_DIR, "resnet50_finetuned.h5")

print("1. Loading .keras model...")
model = tf.keras.models.load_model(keras_path)

print("2. Saving as .h5...")
model.save(h5_path)

print(f"✅ Success! Saved H5 weights to: {h5_path}")