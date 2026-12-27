"""
train_model_v3.py
Improved Training Pipeline for FPGA-Accelerated Infrastructure Damage Detection
Fixes: dataset imbalance, low resolution, class bias toward no_damage
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIG
# ============================================================
IMG_SIZE = 224          # was 128 — increased to preserve crack detail
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4
DATASET_DIR = "dataset"  # folder with crack/, corrosion/, no_damage/, spalling/
MODEL_SAVE_PATH = "train_model_v3.h5"
TFLITE_SAVE_PATH = "train_model_v3_quantized.tflite"

# ============================================================
# 1. DATA LOADING + AUGMENTATION
# ============================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("Class indices:", train_gen.class_indices)
print("Training samples:", train_gen.samples)
print("Validation samples:", val_gen.samples)

# ============================================================
# 2. COMPUTE CLASS WEIGHTS (fixes imbalance)
# ============================================================
labels = train_gen.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# ============================================================
# 3. MODEL ARCHITECTURE
# ============================================================
def build_model(num_classes=4):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), padding='same', activation='relu',
                      input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

model = build_model(num_classes=len(train_gen.class_indices))
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ============================================================
# 4. TRAIN WITH CLASS WEIGHTS
# ============================================================
callbacks_list = [
    callbacks.EarlyStopping(patience=7, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6),
    callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True)
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks_list
)

# ============================================================
# 5. EVALUATE
# ============================================================
val_gen.reset()
preds = model.predict(val_gen)
y_pred = np.argmax(preds, axis=1)
y_true = val_gen.classes

class_names = list(train_gen.class_indices.keys())
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# Confusion matrix plot
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix (train_model_v3)")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix_v3.png", dpi=150)
plt.show()

# ============================================================
# 6. CONVERT TO INT8 TFLITE
# ============================================================
def representative_dataset():
    for i in range(min(200, train_gen.samples // BATCH_SIZE)):
        batch, _ = train_gen[i]
        yield [batch.astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()
with open(TFLITE_SAVE_PATH, 'wb') as f:
    f.write(tflite_model)
print(f"INT8 TFLite model saved: {TFLITE_SAVE_PATH} "
      f"({len(tflite_model)/1024:.1f} KB)")

# ============================================================
# 7. COMPARE FLOAT vs INT8 ACCURACY
# ============================================================
def eval_tflite(tflite_path, gen, img_size):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    in_scale, in_zero = input_details[0]['quantization']
    out_scale, out_zero = output_details[0]['quantization']

    correct = 0
    total = 0
    gen.reset()
    for i in range(len(gen)):
        batch, labels_b = gen[i]
        for img, lab in zip(batch, labels_b):
            img_q = (img / in_scale + in_zero).astype(np.int8)
            img_q = np.expand_dims(img_q, axis=0)
            interpreter.set_tensor(input_details[0]['index'], img_q)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]['index'])
            pred = np.argmax(out)
            if pred == np.argmax(lab):
                correct += 1
            total += 1
    return correct / total * 100

float_acc = model.evaluate(val_gen, verbose=0)[1] * 100
int8_acc = eval_tflite(TFLITE_SAVE_PATH, val_gen, IMG_SIZE)

print(f"\nFloat32 accuracy: {float_acc:.2f}%")
print(f"INT8 accuracy:    {int8_acc:.2f}%")
print(f"Drop:             {float_acc - int8_acc:.2f}%")

# ============================================================
# 8. SAVE TRAINING CURVES
# ============================================================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title('Accuracy'); plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss'); plt.legend()
plt.tight_layout()
plt.savefig("training_curves_v3.png", dpi=150)
plt.show()