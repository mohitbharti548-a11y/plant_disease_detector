"""
train_model.py
Trains a transfer-learning image classifier on the PlantVillage dataset.

Dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
Download it, unzip, and point DATA_DIR below at the folder containing
class subfolders (e.g. data/PlantVillage/Tomato___Late_blight/, etc.)

Usage:
    python train_model.py
"""
import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- Config ----------------
DATA_DIR = "D:/games/plant village dataset/PlantVillage"   # path to dataset root (class-per-folder)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_OUT = "../model/plant_disease_model.h5"
CLASS_MAP_OUT = "../model/class_indices.json"

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

# ---------------- Data ----------------
train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2,
)

train_data = train_gen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
)

val_data = train_gen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
)

num_classes = train_data.num_classes
print(f"Found {num_classes} classes.")

# Save class index -> label mapping for the app to use later
with open(CLASS_MAP_OUT, "w") as f:
    json.dump({v: k for k, v in train_data.class_indices.items()}, f)

# ---------------- Model (transfer learning) ----------------
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base_model.trainable = False  # freeze pretrained layers

model = models.Sequential(
    [
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ---------------- Train ----------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True),
]

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save(MODEL_OUT)
print(f"Model saved to {MODEL_OUT}")

# ---------------- Quick eval summary ----------------
val_loss, val_acc = model.evaluate(val_data)
print(f"Final validation accuracy: {val_acc:.4f}")
