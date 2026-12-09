import tensorflow as tf
import matplotlib.pyplot as plt
import os
import sys

# Add parent dir to path so we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import get_datasets, get_class_weights
from src.model import build_model

def train_model():
    print("1. Loading Data...")
    train_ds, val_ds, test_ds = get_datasets()
    weights = get_class_weights()

    print("\n2. Building Model...")
    model = build_model()

    # 3. Callbacks (PDF Day 6 mentions Learning Rate Scheduler)
    # This saves the best model automatically
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath='models/resnet50_best.keras',
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    )
    
    # This reduces the learning rate if the model stops improving
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    # Stop early if it stops improving for 4 epochs
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=4,
        restore_best_weights=True
    )

    print("\n3. Starting Training (10 Epochs)...")
    # This is the training loop! (PDF Day 6)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=weights, # Handles the data imbalance!
        callbacks=[checkpoint, lr_scheduler, early_stopping]
    )

    print("\n4. Saving Training Curves to reports/ (PDF Day 7)...")
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    plt.savefig('reports/training_curves.png')
    print("✅ Saved training_curves.png to reports folder!")

if __name__ == "__main__":
    train_model()