"""
app.py
Streamlit app: upload a leaf photo, get a disease prediction with confidence.

Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push this repo to GitHub (include the model/ folder, or load it
       from a release/URL if it's too large for git).
    2. Go to share.streamlit.io, connect your GitHub repo, point it at app.py.
    3. Done — you get a public live link to put on your resume.
"""

import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "model/plant_disease_model.h5"
CLASS_MAP_PATH = "model/class_indices.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_MAP_PATH) as f:
        class_map = json.load(f)
    return model, class_map


def preprocess(image: Image.Image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image) / 255.0
    return np.expand_dims(arr, axis=0)


st.title("🌿 Plant Disease Detector")
st.write(
    "Upload a photo of a plant leaf and the model will predict whether "
    "it's healthy or identify the likely disease."
)

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_column_width=True)

    with st.spinner("Analyzing..."):
        model, class_map = load_model_and_classes()
        processed = preprocess(image)
        preds = model.predict(processed)[0]
        top_idx = int(np.argmax(preds))
        label = class_map[str(top_idx)]
        confidence = float(preds[top_idx]) * 100

    st.success(f"**Prediction:** {label.replace('___', ' - ')}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Show top 3 predictions
    top3_idx = np.argsort(preds)[-3:][::-1]
    st.write("Top 3 possibilities:")
    for i in top3_idx:
        st.write(f"- {class_map[str(i)].replace('___', ' - ')}: {preds[i]*100:.2f}%")

st.markdown("---")
st.caption("Model: MobileNetV2 transfer learning, trained on PlantVillage dataset.")
