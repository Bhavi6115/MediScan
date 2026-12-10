import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import DATA_DIR, IMG_SIZE

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def get_gradcam_heatmap(img_array, model, last_conv_layer_name):
    # 1. Force the model to build its graph by running a dummy prediction
    _ = model.predict(img_array, verbose=0)
    
    # 2. Get the base model and the last conv layer
    base_model = model.layers[0]
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    
    # 3. Manually connect the graph to bypass Keras 3 bugs
    x = last_conv_layer.output
    for layer in model.layers[1:]:
        x = layer(x)
        
    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, x]
    )

    # 4. Compute the gradient
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        # Binary classification: take the probability of the positive class
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 5. Create the heatmap
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    # Convert to numpy and handle potential NaNs
    heatmap = heatmap.numpy()
    heatmap = np.nan_to_num(heatmap)
    
    return heatmap

def save_and_display_gradcam(img_path, heatmap, cam_path="cam.png", alpha=0.4):
    img = cv2.imread(img_path)
    img = cv2.resize(img, IMG_SIZE)

    heatmap = np.uint8(255 * heatmap)
    jet = plt.colormaps.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.utils.array_to_img(superimposed_img)
    superimposed_img.save(cam_path)

def generate_gradcam_samples():
    print("Loading model...")
    model_path = os.path.join(MODELS_DIR, 'resnet50_finetuned.keras')
    model = tf.keras.models.load_model(model_path)
    last_conv_layer_name = 'conv5_block3_out'
    
    gradcam_dir = os.path.join(REPORTS_DIR, 'gradcam')
    os.makedirs(gradcam_dir, exist_ok=True)
    
    test_dir = os.path.join(DATA_DIR, 'test')
    normal_dir = os.path.join(test_dir, 'NORMAL')
    pneumonia_dir = os.path.join(test_dir, 'PNEUMONIA')
    
    normal_imgs = [os.path.join(normal_dir, f) for f in os.listdir(normal_dir)[:5]]
    pneumonia_imgs = [os.path.join(pneumonia_dir, f) for f in os.listdir(pneumonia_dir)[:5]]
    all_imgs = normal_imgs + pneumonia_imgs
    
    print("Generating Grad-CAM heatmaps...")
    for i, img_path in enumerate(all_imgs):
        img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) / 255.0
        
        heatmap = get_gradcam_heatmap(img_array, model, last_conv_layer_name)
        save_path = os.path.join(gradcam_dir, f"gradcam_{i+1}.jpg")
        save_and_display_gradcam(img_path, heatmap, cam_path=save_path)
        print(f"Saved {save_path}")

    print(f"\n✅ Success! 10 Grad-CAM images saved to {gradcam_dir}")

if __name__ == "__main__":
    generate_gradcam_samples()