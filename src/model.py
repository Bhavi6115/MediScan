import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models

def build_model():
    # 1. Load pre-trained ResNet50 (without its top classification layer)
    # We use weights from 'imagenet' because it already knows how to see patterns
    base_model = ResNet50(
        weights='imagenet', 
        include_top=False, 
        input_shape=(224, 224, 3)
    )

    # 2. Freeze the base model so we don't destroy its pre-trained knowledge
    base_model.trainable = False

    # 3. Create our custom classifier head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),    # Converts feature maps to a 1D vector
        layers.Dropout(0.5),                # Prevents overfitting (PDF Day 8 mentions this!)
        layers.Dense(1, activation='sigmoid') # 1 output: 0 for Normal, 1 for Pneumonia
    ])

    # 4. Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

if __name__ == "__main__":
    print("Building ResNet50 model...")
    model = build_model()
    model.summary()