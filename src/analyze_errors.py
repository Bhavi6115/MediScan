import matplotlib
matplotlib.use("Agg")  # Prevents GUI blocking in terminal

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import get_datasets

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(REPORTS_DIR, exist_ok=True)

def plot_misclassified():
    print("1. Loading test dataset...")
    _, _, test_ds = get_datasets()

    print("2. Loading fine-tuned model...")
    model_path = os.path.join(MODELS_DIR, "resnet50_finetuned.keras")
    model = tf.keras.models.load_model(model_path)

    print("3. Running predictions batch-by-batch...")
    total = 0
    false_positives = 0  # Predicted Pneumonia, actually Normal
    false_negatives = 0  # Predicted Normal, actually Pneumonia
    misclassified = []

    for batch_images, batch_labels in test_ds:
        batch_preds = model.predict(batch_images, verbose=0).flatten()
        batch_pred_cls = (batch_preds > 0.5).astype(int)
        batch_true_cls = batch_labels.numpy().flatten().astype(int)

        total += len(batch_true_cls)

        for i in range(len(batch_true_cls)):
            if batch_pred_cls[i] != batch_true_cls[i]:
                if batch_true_cls[i] == 0 and batch_pred_cls[i] == 1:
                    false_positives += 1
                else:
                    false_negatives += 1

                if len(misclassified) < 9:
                    misclassified.append((
                        batch_images[i].numpy(),
                        int(batch_true_cls[i]),
                        int(batch_pred_cls[i]),
                        float(batch_preds[i])
                    ))

    total_wrong = false_positives + false_negatives
    print(f"Total test images: {total}")
    print(f"Misclassified: {total_wrong}")
    print(f"False Positives (Normal predicted as Pneumonia): {false_positives}")
    print(f"False Negatives (Pneumonia predicted as Normal): {false_negatives}")

    # Save text summary
    txt_path = os.path.join(REPORTS_DIR, "error_analysis.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Total test images: {total}\n")
        f.write(f"Total misclassified: {total_wrong}\n")
        f.write(f"False Positives (Normal -> Pneumonia): {false_positives}\n")
        f.write(f"False Negatives (Pneumonia -> Normal): {false_negatives}\n")

    # Save grid of up to 9 misclassified samples
    if len(misclassified) > 0:
        n = len(misclassified)
        plt.figure(figsize=(10, 10))
        for i, (img, true_c, pred_c, prob) in enumerate(misclassified):
            plt.subplot(3, 3, i + 1)
            plt.imshow(img)
            true_txt = "PNEUMONIA" if true_c == 1 else "NORMAL"
            pred_txt = "PNEUMONIA" if pred_c == 1 else "NORMAL"
            plt.title(f"True: {true_txt}\nPred: {pred_txt} ({prob:.2f})", fontsize=9)
            plt.axis("off")

        plt.tight_layout()
        save_path = os.path.join(REPORTS_DIR, "misclassified_samples.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved misclassified grid to: {save_path}")
    else:
        print("No misclassified samples found!")

    print(f"✅ Saved error summary to: {txt_path}")

if __name__ == "__main__":
    plot_misclassified()