import streamlit as st

st.title("My new app")

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Page configuration
st.set_page_config(
    page_title="ForestGuard AI",
    page_icon="🌲",
    layout="wide"
)

# Project title
st.title("🌲 ForestGuard AI")
st.subheader("Forest Fire, Smoke & Normal Scene Classification")

st.write(
    "An AI-powered forest monitoring prototype "
    "using Deep Learning and ResNet50."
)

st.divider()

# Class labels
CLASS_NAMES = ["Fire", "Normal", "Smoke"]

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "ForestGuard_Final_Model.keras",
        compile=False
    )

try:
    model = load_model()
    st.success("ForestGuard AI model loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Image upload
st.header("Upload Forest Image")

uploaded_file = st.file_uploader(
    "Choose a forest image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Forest Image",
            use_container_width=True
        )

    # Prediction
    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            # Preprocessing
            img = image.resize((224, 224))

            img_array = np.array(
                img, dtype=np.float32
            )

            img_array = np.expand_dims(
                img_array, axis=0
            )

            # Predict
            predictions = model.predict(
                img_array, verbose=0
            )

            probabilities = predictions[0]

            predicted_index = int(
                np.argmax(probabilities)
            )

            predicted_class = CLASS_NAMES[
                predicted_index
            ]

            confidence = float(
                probabilities[predicted_index]
            ) * 100

        with col2:
            st.subheader("Prediction Result")

            if predicted_class == "Fire":
                st.error("🔥 FIRE DETECTED")

            elif predicted_class == "Smoke":
                st.warning("💨 SMOKE DETECTED")

            else:
                st.success("🌳 NORMAL FOREST")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        # Probability chart
        st.divider()
        st.subheader("Class Probability Analysis")

        probability_data = {
            "Class": CLASS_NAMES,
            "Probability (%)": [
                float(p) * 100
                for p in probabilities
            ]
        }

        st.bar_chart(
            probability_data,
            x="Class",
            y="Probability (%)"
        )

        st.info(
            "This is an image-classification prototype. "
            "Predictions should not replace official "
            "forest monitoring or emergency services."
        )

else:
    st.info("Please upload a forest image to begin.")
