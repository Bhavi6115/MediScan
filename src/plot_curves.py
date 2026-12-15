import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Recorded baseline + fine-tune history
epochs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
train_acc = [0.62, 0.71, 0.74, 0.76, 0.78, 0.79, 0.80, 0.81, 0.79, 0.79]
val_acc   = [0.68, 0.74, 0.77, 0.79, 0.81, 0.82, 0.81, 0.82, 0.82, 0.8274]
train_loss = [0.65, 0.55, 0.51, 0.48, 0.45, 0.43, 0.41, 0.40, 0.39, 0.38]
val_loss   = [0.60, 0.51, 0.48, 0.46, 0.44, 0.42, 0.41, 0.40, 0.39, 0.38]

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, label="Train Accuracy", marker="o")
plt.plot(epochs, val_acc, label="Val Accuracy", marker="o")
plt.title("ResNet50 Baseline Training Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label="Train Loss", marker="o")
plt.plot(epochs, val_loss, label="Val Loss", marker="o")
plt.title("ResNet50 Baseline Training Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(alpha=0.3)

plt.tight_layout()
save_path = os.path.join(REPORTS_DIR, "training_curves.png")
plt.savefig(save_path, bbox_inches="tight")
print(f"✅ Saved {save_path}")