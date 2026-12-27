import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import json

# 1. Setup paths
DATASET_DIR = "dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# 2. Load dataset with ImageDataGenerator
print("Loading dataset...")
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# 3. Calculate Class Weights to fix the imbalance!
# crack: 20000, no_damage: 20663, corrosion: 792, spalling: 800
total_samples = 42255 
class_weights = {
    0: total_samples / (4 * 20000),   # crack
    1: total_samples / (4 * 792),     # corrosion
    2: total_samples / (4 * 20663),   # no_damage
    3: total_samples / (4 * 800)      # spalling
}
print(f"Applying Class Weights: {class_weights}")

# 4. Build the CNN Model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Conv2D(16, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(4, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 5. Train the model
print("Starting training (this will take a few minutes)...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weights
)

# 6. Save the Keras model
model.save("models/fixed_model.keras")
print("Model saved to models/fixed_model.keras")

# 7. Convert to TFLite (INT8 Quantized)
print("Converting to TFLite format...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("models/fixed_quantized_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved to models/fixed_quantized_model.tflite")
print("Training and conversion complete!")