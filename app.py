import os

import streamlit as st
from PIL import Image

from config import APP_TITLE, DISEASE_DB, SAVED_MODEL_PATH, THEME_COLOR
from model import load_disease_model, predict_disease
from utils import check_image, preprocess_image

MIN_CONFIDENCE = 0.70

st.set_page_config(page_title=APP_TITLE, page_icon="🌿", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .badge-real {{ background:#1B5E20; color:white; border-radius:6px; padding:2px 10px; font-size:0.8em; }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/leaf.png", width=80)
    st.title("AgroGuard AI")
    st.info("Agricultural AI vision expert for crop disease detection.")
    st.divider()
    if os.path.exists(SAVED_MODEL_PATH):
        st.success("✅ Using trained PlantVillage model")
    else:
        st.error(f"Model not found at `{SAVED_MODEL_PATH}`.")

st.title(f"🌿 {APP_TITLE}")
st.write("Ensuring a sustainable future through intelligent farming.")


@st.cache_resource
def get_models():
    return load_disease_model()


disease_model_tuple = get_models()
if disease_model_tuple[0] != "nn":
    st.error("No trained model found, so no diagnosis can be made. Train it with the Colab notebook first.")
    st.stop()

tab1, tab2 = st.tabs(["📤 Upload Image", "📸 Take Photo"])
uploaded_file = None
with tab1:
    uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "png", "jpeg"])
with tab2:
    camera_file = st.camera_input("Capture leaf image")
    if camera_file:
        uploaded_file = camera_file

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input Image")
        try:
            st.image(image, use_container_width=True)
        except TypeError:  # older Streamlit
            st.image(image, use_column_width=True)

    with col2:
        st.subheader("Analysis Progress")
        progress_bar = st.progress(0)
        status_text = st.empty()

        # 1. Basic image check (only blocks nearly black/white images)
        status_text.text("🔍 Checking image...")
        block_msg, warns = check_image(image)
        if block_msg:
            progress_bar.empty()
            status_text.text("❌ Image check failed")
            st.error(f"Invalid input: {block_msg}")
            st.stop()
        for w in warns:
            st.warning(w)
        progress_bar.progress(40)

        # 3. Disease inference
        status_text.text("🤖 Running AI diagnostics...")
        processed = preprocess_image(image)
        predicted_class, confidence, top3 = predict_disease(disease_model_tuple, processed)
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")

    st.divider()
    st.markdown('<span class="badge-real">🧠 PlantVillage Model</span>', unsafe_allow_html=True)

    with st.expander("Top-3 model predictions"):
        for name, p in top3:
            st.write(f"{name} — {p*100:.1f}%")

    if confidence < MIN_CONFIDENCE:
        st.error("Low confidence. Please upload a close-up of ONE affected leaf (no collages, no text overlays).")
        st.stop()

    info = DISEASE_DB.get(predicted_class)
    if info is None:
        st.error("Prediction is not in the disease database.")
        st.stop()

    st.subheader("🔬 Analysis Results")
    st.markdown(
        f"""
**Crop Name:** {info['plant']}

**Plant Part:** {info['plant_part']}

**Health Status:** {info['health_status']}

**Disease Name:** {info['disease']}

**Confidence:** {confidence*100:.1f}%

**Severity:** {info['severity']}

**Symptoms Observed:** {info['symptoms']}

**Recommended Treatment:**

- **Organic:** {info['treatment_organic']}
- **Chemical:** {info['treatment_chemical']}

**Prevention Tips:** {info['prevention']}

**Important Notes:** {info['farmer_tips']}
"""
    )
    st.metric("AI Confidence Score", f"{confidence*100:.1f}%")
    st.progress(float(confidence))
else:
    st.info("👆 Upload a leaf image above to begin analysis.")
    with st.expander("📋 Detectable Diseases (38 classes)"):
        for k, v in DISEASE_DB.items():
            st.write(f"{'✅' if 'healthy' in k.lower() else '🦠'} **{v['plant']}** — {v['disease']}")

st.divider()
st.caption("🧠 MobileNetV2 fine-tuned on PlantVillage (38 classes).")