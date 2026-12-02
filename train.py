"""
train.py - Fine-tune MobileNetV2 on PlantVillage (run locally or use the Colab notebook).

Dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
Point DATASET_DIR at the 'color' folder (one sub-folder per class).

Usage:  python train.py
"""
import os

import tensorflow as tf

from config import CLASS_NAMES, MODEL_INPUT_SHAPE, SAVED_MODEL_PATH

DATASET_DIR = "dataset/color"
BATCH_SIZE = 32
IMG_SIZE = MODEL_INPUT_SHAPE
EPOCHS_FROZEN = 5
EPOCHS_FINETUNE = 10
VALIDATION_SPLIT = 0.2
AUTOTUNE = tf.data.AUTOTUNE

if not os.path.isdir(DATASET_DIR):
    raise SystemExit(f"Dataset folder '{DATASET_DIR}' not found.")

ds_train = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR, validation_split=VALIDATION_SPLIT, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE)
ds_val = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR, validation_split=VALIDATION_SPLIT, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE)

# The index order the model learns MUST equal config.CLASS_NAMES
assert ds_train.class_names == CLASS_NAMES, "Folder names/order differ from config.CLASS_NAMES"

# NOTE: no .cache() - 54k float32 images do not fit in RAM.
# No .shuffle(): data is already batched (shuffle(1000) = 1000 batches in RAM) and
# image_dataset_from_directory already shuffles every epoch.
ds_train = ds_train.prefetch(AUTOTUNE)
ds_val = ds_val.prefetch(AUTOTUNE)

# Augmentation + rescaling live INSIDE the model, working on raw 0-255 RGB.
# (Augmenting after dividing by 255 breaks RandomBrightness: its default
#  value_range is 0-255, so on 0-1 data it turns images solid white/black.)
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomBrightness(0.1),
    tf.keras.layers.RandomContrast(0.1),
])

base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
base_model.trainable = False

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))                 # raw RGB 0-255
x = data_augmentation(inputs)                                 # only active in training
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)      # MobileNetV2 expects [-1, 1]
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(ds_train, validation_data=ds_val, epochs=EPOCHS_FROZEN)

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(ds_train, validation_data=ds_val, epochs=EPOCHS_FINETUNE, callbacks=[
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, verbose=1),
])

os.makedirs(os.path.dirname(SAVED_MODEL_PATH), exist_ok=True)
model.save(SAVED_MODEL_PATH)
print("Saved ->", SAVED_MODEL_PATH)