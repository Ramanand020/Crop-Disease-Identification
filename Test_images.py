"""
test_images.py - run the trained model on a folder of images and report accuracy.

Image file names must start with the true class folder name followed by '__', e.g.
    Tomato___Early_blight__0.jpg
(the Colab cell below creates the images with exactly these names).

Usage:  python test_images.py test_images
This bypasses the app's ImageNet/quality gates, so it tests the disease model alone.
"""
import os
import sys

from PIL import Image

from model import load_disease_model, predict_disease
from utils import preprocess_image

folder = sys.argv[1] if len(sys.argv) > 1 else "test_images"
model = load_disease_model()
if model[0] != "nn":
    raise SystemExit("Model not found - check SAVED_MODEL_PATH in config.py")

total = correct = 0
wrong = []
for name in sorted(os.listdir(folder)):
    if not name.lower().endswith((".jpg", ".jpeg", ".png")) or "__" not in name:
        continue
    true_cls = name.rsplit("__", 1)[0]
    img = Image.open(os.path.join(folder, name))
    pred, conf, _ = predict_disease(model, preprocess_image(img))
    total += 1
    if pred == true_cls:
        correct += 1
    else:
        wrong.append((name, true_cls, pred, conf))

print(f"\nAccuracy: {correct}/{total} = {100*correct/max(total,1):.1f}%")
for name, t, p, c in wrong:
    print(f"  WRONG {name}\n     true: {t}\n     pred: {p} ({c*100:.0f}%)")