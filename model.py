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


def load_disease_model():
    """
    Returns ("nn", model) if the trained model exists, else ("none", None).
    There is intentionally NO fake fallback classifier any more: the old
    colour-statistics fallback returned a random-looking disease with a
    55-89% "confidence" for every image.
    """
    if not os.path.exists(SAVED_MODEL_PATH):
        return ("none", None)
    try:
        model = tf.keras.models.load_model(SAVED_MODEL_PATH, compile=False)
    except Exception as e:
        raise RuntimeError(
            "Could not load the model. It was probably saved with a newer Keras than the one "
            f"installed here (TensorFlow {tf.__version__}, Keras {getattr(tf.keras, '__version__', '?')}). "
            "Run: pip install --upgrade tensorflow keras   (or match the versions printed in the Colab notebook).\n"
            f"Original error: {str(e)[:300]}"
        ) from e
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