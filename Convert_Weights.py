"""
convert_weights.py - rebuild the trained model for TensorFlow 2.15 (Keras 2)
from weights exported out of the Keras-3 model that Colab produced.

Needs: weights.npz  (exported in Colab, see instructions) in this folder.
Run:   python convert_weights.py
"""
import os
import shutil

import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, SAVED_MODEL_PATH

data = np.load("weights.npz")
saved = [data[k] for k in sorted(data.files, key=lambda s: int(s.split("_")[1]))]

# Keras 3 also stores the random-augmentation seed states (int arrays of shape (2,)); drop them.
saved = [w for w in saved if not (w.shape == (2,) and np.issubdtype(w.dtype, np.integer))]

# Same architecture as training, minus the augmentation layers (they have no learned weights).
base = tf.keras.applications.MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
inputs = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

target = model.get_weights()
if len(saved) != len(target):
    raise SystemExit(f"Weight count mismatch: exported {len(saved)} vs model {len(target)}")
for i, (a, b) in enumerate(zip(saved, target)):
    if a.shape != b.shape:
        raise SystemExit(f"Shape mismatch at weight {i}: {a.shape} vs {b.shape}")
model.set_weights(saved)

# sanity check
probe = np.random.rand(1, 224, 224, 3).astype("float32") * 255
print("Output sums to:", float(model.predict(probe, verbose=0).sum()), "(should be ~1.0)")

if os.path.exists(SAVED_MODEL_PATH):
    shutil.copy(SAVED_MODEL_PATH, SAVED_MODEL_PATH + ".keras3.bak")
os.makedirs(os.path.dirname(SAVED_MODEL_PATH), exist_ok=True)
model.save(SAVED_MODEL_PATH)
print("Saved TF 2.15-compatible model ->", SAVED_MODEL_PATH)