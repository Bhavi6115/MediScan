import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.dataset import get_datasets, get_class_weights

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

def train_efficientnet():
    print("1. Loading data...")
    train_ds, val_ds, _ = get_datasets()
    weights = get_class_weights()

    print("\n2. Building EfficientNet-B0...")
    base_model = EfficientNetB0(
        weights='imagenet', include_top=False, input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("\n3. Training EfficientNet-B0 (2 epochs)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=2,
        class_weight=weights
    )

    eff_acc = history.history['val_accuracy'][-1] * 100

    print("\n4. Saving comparison chart...")
    plt.figure(figsize=(8, 5))
    names = ['ResNet50\n(Fine-tuned)', 'EfficientNet-B0\n(2 epochs)']
    accs = [95.27, eff_acc]
    colors = ['#1f77b4', '#ff7f0e']

    bars = plt.bar(names, accs, color=colors, width=0.5)
    plt.ylabel('Validation Accuracy (%)')
    plt.title('Architecture Comparison: ResNet50 vs EfficientNet-B0')
    plt.ylim(0, 110)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f'{yval:.2f}%', ha='center', fontweight='bold')

    save_path = os.path.join(REPORTS_DIR, 'model_comparison.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved comparison chart to {save_path}")

if __name__ == "__main__":
    train_efficientnet()