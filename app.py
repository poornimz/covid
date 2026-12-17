import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="COVID-19 X-Ray Classifier", page_icon="🫁", layout="centered")

# 1. Load model and class labels once
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("covid19_cnn_model.keras")
    with open("class_indices.json", "r") as f:
        class_indices = json.load(f)
    # Invert dictionary so 0 -> 'Covid', 1 -> 'Normal'
    idx_to_class = {v: k for k, v in class_indices.items()}
    return model, idx_to_class

model, idx_to_class = load_artifacts()

# 2. Preprocess uploaded image to match training pipeline
def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")              # Ensure 3 channels (handles grayscale X-rays)
    image = image.resize((224, 224))          # Match input_shape=(224, 224, 3)
    img_array = np.array(image, dtype=np.float32) / 255.0  # Match rescale=1./255
    return np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)

# 3. Web UI
st.title("🫁 Chest X-Ray COVID-19 Detection")
st.caption("Educational deep learning demo. Not for clinical or medical diagnosis.")

uploaded_file = st.file_uploader("Upload a Chest X-Ray Image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-Ray", use_container_width=True)

    if st.button("Analyze X-Ray", type="primary"):
        with st.spinner("Running CNN inference..."):
            processed_img = preprocess_image(image)
            prob = float(model.predict(processed_img)[0][0])

            # Sigmoid outputs probability of class 1
            predicted_idx = 1 if prob >= 0.5 else 0
            predicted_label = idx_to_class[predicted_idx]
            confidence = prob if predicted_idx == 1 else (1.0 - prob)

        st.subheader(f"Prediction: **{predicted_label}**")
        st.progress(confidence)
        st.write(f"**Confidence:** {confidence * 100:.2f}% (Raw sigmoid score: `{prob:.4f}`)")
