import tensorflow as tf
import matplotlib.pyplot as plt
import os
import sys

# Add parent dir to path so we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import get_datasets, get_class_weights

# --- BULLETPROOF PATH FINDER ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def fine_tune_model():
    print("1. Loading Data...")
    train_ds, val_ds, test_ds = get_datasets()
    weights = get_class_weights()

    print("\n2. Loading the best saved model...")
    # Load the model you already trained for 10 epochs
    model_path = os.path.join(MODELS_DIR, 'resnet50_best.keras')
    model = tf.keras.models.load_model(model_path)

    # 3. Gradual Unfreezing (PDF Day 8)
    print("Unfreezing the top layers (layer4) of ResNet50...")
    base_model = model.layers[0] 
    base_model.trainable = True # Unfreeze everything first

    # Freeze all layers EXCEPT the last block (conv5)
    set_trainable = False
    for layer in base_model.layers:
        if layer.name == 'conv5_block1_1_conv': 
            set_trainable = True
        layer.trainable = set_trainable

    # 4. Recompile with a VERY low learning rate (1e-5)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # 5. Callbacks
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, 'resnet50_finetuned.keras'),
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True
    )

    print("\n3. Starting Fine-Tuning (5 Epochs)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        class_weight=weights,
        callbacks=[checkpoint, early_stopping]
    )

    # 6. Plot new curves
    print("\n4. Saving Fine-Tuning Curves...")
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Fine-Tuned Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Fine-Tuned Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()

    plt.tight_layout()
    
    # Save using bulletproof path
    save_path = os.path.join(REPORTS_DIR, 'finetuning_curves.png')
    plt.savefig(save_path)
    print(f"✅ SUCCESS! Saved finetuning_curves.png to {save_path}!")

if __name__ == "__main__":
    fine_tune_model()