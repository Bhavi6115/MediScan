import tensorflow as tf
import os
import numpy as np

# --- BULLETPROOF PATH FINDER ---
# This finds the exact folder 'dataset.py' is in, then goes up to 'mediscan'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'chest_xray', 'chest_xray')

# Constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def get_datasets():
    # --- DATA AUGMENTATION ---
    # This only runs during training to help the model learn better
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1), 
        tf.keras.layers.RandomZoom(0.1),     
        tf.keras.layers.RandomContrast(0.1)  
    ])

    # 1. Split train into 85% train / 15% val
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'),
        validation_split=0.15,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'), # Splitting from train!
        validation_split=0.15,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )

    # 2. Load Test set (we don't split this, it's for the final exam on Day 9)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'test'),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )

    # 3. Normalize (Rescale pixel values from 0-255 to 0-1)
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    
    # APPLY AUGMENTATION ONLY TO TRAIN_DS
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))
    
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

    # 4. Optimize for performance (prefetch)
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds

def get_class_weights():
    # 5. Calculate class weights (because we have more Pneumonia than Normal)
    normal_count = len(os.listdir(os.path.join(DATA_DIR, 'train', 'NORMAL')))
    pneumonia_count = len(os.listdir(os.path.join(DATA_DIR, 'train', 'PNEUMONIA')))
    total = normal_count + pneumonia_count
    
    weight_for_0 = (1 / normal_count) * (total / 2.0)
    weight_for_1 = (1 / pneumonia_count) * (total / 2.0)
    
    print(f"Normal images: {normal_count} | Pneumonia images: {pneumonia_count}")
    print(f"Class Weights -> NORMAL: {weight_for_0:.2f}, PNEUMONIA: {weight_for_1:.2f}")
    return {0: weight_for_0, 1: weight_for_1}

# --- This block only runs if you execute the file directly ---
if __name__ == "__main__":
    print("Testing dataset loading with augmentation...")
    train_ds, val_ds, test_ds = get_datasets()
    weights = get_class_weights()
    
    for images, labels in train_ds.take(1):
        print("\n✅ Success! One batch of images shape:", images.shape)
        print("✅ One batch of labels shape:", labels.shape)