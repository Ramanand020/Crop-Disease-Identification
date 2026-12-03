import os

import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, SAVED_MODEL_PATH


def load_imagenet_model():
    """Generic ImageNet model, used only to reject humans/animals/objects."""
    return tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)


def identify_image_content(imagenet_model, image_pil):
    img = image_pil.convert("RGB").resize((224, 224))
    x = np.expand_dims(np.array(img).astype(np.float32), axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    preds = imagenet_model.predict(x, verbose=0)
    _, name, conf = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=1)[0][0]
    return name.replace("_", " ").title(), float(conf)


WEIGHTS_NPZ_PATH = "weights.npz"


def _build_model_from_weights(weights_path=WEIGHTS_NPZ_PATH):
    """Rebuild the MobileNetV2 inference graph and load raw numpy weights (works across Keras 2 and 3)."""
    data = np.load(weights_path)
    saved = [data[k] for k in sorted(data.files, key=lambda s: int(s.split("_")[1]))]
    # Keras 3 exports random-augmentation seed states as int arrays of shape (2,); drop them.
    saved = [w for w in saved if not (w.shape == (2,) and np.issubdtype(w.dtype, np.integer))]

    base = tf.keras.applications.MobileNetV2(
        weights=None, include_top=False, input_shape=(224, 224, 3)
    )
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    target = model.get_weights()
    if len(saved) != len(target) or any(a.shape != b.shape for a, b in zip(saved, target)):
        raise RuntimeError(
            f"Weight mismatch loading {weights_path}: got {len(saved)} tensors, expected {len(target)}."
        )
    model.set_weights(saved)
    return model


def load_disease_model():
    """
    Returns ("nn", model) if the trained model exists, else ("none", None).
    Falls back to rebuilding from weights.npz when loading a Keras-2 .keras file on Keras 3.
    """
    has_keras = os.path.exists(SAVED_MODEL_PATH)
    has_weights = os.path.exists(WEIGHTS_NPZ_PATH)
    if not has_keras and not has_weights:
        return ("none", None)

    model = None
    load_err = None
    if has_keras:
        try:
            model = tf.keras.models.load_model(SAVED_MODEL_PATH, compile=False)
        except Exception as e:
            load_err = e

    if model is None:
        if has_weights:
            model = _build_model_from_weights(WEIGHTS_NPZ_PATH)
        else:
            raise RuntimeError(
                "Could not load the model. It was probably saved with a different Keras version than the one "
                f"installed here (TensorFlow {tf.__version__}, Keras {getattr(tf.keras, '__version__', '?')}).\n"
                f"Original error: {str(load_err)[:300]}"
            ) from load_err

    n_out = model.output_shape[-1]
    if n_out != len(CLASS_NAMES):
        raise ValueError(
            f"Model has {n_out} outputs but config.CLASS_NAMES has {len(CLASS_NAMES)}."
        )
    return ("nn", model)


def predict_disease(model_tuple, processed_image, top_k=3):
    """Returns (best_class, confidence, [(class, prob), ...top_k])."""
    mode, model = model_tuple
    if mode != "nn":
        raise RuntimeError("Disease model is not loaded.")
    probs = model.predict(processed_image, verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    top = [(CLASS_NAMES[i], float(probs[i])) for i in order]
    return top[0][0], top[0][1], top