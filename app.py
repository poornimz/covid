import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, GlobalAveragePooling2D, Dense, Input
from PIL import Image

st.set_page_config(
    page_title="COVID-19 X-Ray Classifier",
    page_icon="🫁",
    layout="centered"
)

def build_cnn_model():
    model = Sequential([
        Input(shape=(224, 224, 3)),
        Conv2D(32, kernel_size=(3, 3), activation="relu"),
        Conv2D(64, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(64, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        GlobalAveragePooling2D(),
        Dense(64, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])
    return model

@st.cache_resource
def load_artifacts():
    model = build_cnn_model()
    model.load_weights("covid19_cnn.weights.h5")
    with open("class_indices.json", "r", encoding="utf-8") as f:
        class_indices = json.load(f)
    idx_to_class = {int(v): k for k, v in class_indices.items()}
    return model, idx_to_class

model, idx_to_class = load_artifacts()

def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

st.title("🫁 Chest X-Ray COVID-19 Detection")
st.caption("Educational deep learning demo. Not for clinical or medical diagnosis.")

uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray Image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-Ray", use_container_width=True)

    if st.button("Analyze X-Ray", type="primary"):
        with st.spinner("Running CNN inference..."):
            processed_img = preprocess_image(image)
            prob = float(model.predict(processed_img, verbose=0)[0][0])

            predicted_idx = 1 if prob >= 0.5 else 0
            predicted_label = idx_to_class[predicted_idx]
            confidence = prob if predicted_idx == 1 else (1.0 - prob)

        st.subheader(f"Prediction: **{predicted_label}**")
        st.progress(confidence)
        st.write(f"**Confidence:** {confidence * 100:.2f}% (Raw sigmoid score: `{prob:.4f}`)")
