import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "solar_panel_vgg16.keras"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"
IMAGE_SIZE = (244, 244)

st.set_page_config(page_title="Solar Panel Inspector", page_icon="sun", layout="centered")
st.markdown(
    """
    <style>
    .stApp { background: #f3f6f1; }
    [data-testid="stHeader"] { background: rgba(243, 246, 241, 0.92); }
    .block-container { max-width: 980px; padding-top: 2.2rem; }
    h1 { color: #173d31; }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce6dd;
        border-radius: 8px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
        labels = json.load(file)
    if len(labels) != model.output_shape[-1]:
        raise ValueError("The label count does not match the model output count.")
    return model, labels


st.title("Solar Panel Inspector")
st.caption("Six-class image classification | VGG16")

if not MODEL_PATH.is_file() or not CLASS_NAMES_PATH.is_file():
    st.error("Model files are missing. Expected solar_panel_vgg16.keras and class_names.json beside app.py.")
    st.stop()

try:
    model, class_names = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

uploaded_file = st.file_uploader(
    "Panel image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.info("Upload an image to see its predicted condition.")
else:
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    preview, result = st.columns([1.05, 1], gap="large")

    with preview:
        st.image(image, caption="Uploaded image", use_container_width=True)

    resized_image = image.resize(IMAGE_SIZE)
    image_array = np.asarray(resized_image, dtype=np.float32)[np.newaxis, ...]
    logits = model.predict(image_array, verbose=0)
    probabilities = tf.nn.softmax(logits[0]).numpy()
    best_index = int(np.argmax(probabilities))

    with result:
        st.subheader("Prediction")
        st.metric(class_names[best_index], f"{probabilities[best_index]:.1%} confidence")
        st.markdown("**Class scores**")
        for name, probability in sorted(
            zip(class_names, probabilities), key=lambda item: item[1], reverse=True
        ):
            st.progress(float(probability), text=f"{name} | {probability:.1%}")