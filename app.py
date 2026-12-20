
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Solar Panel Fault Detection",
    page_icon="☀️",
    layout="centered"
)

st.title("☀️ Solar Panel Fault Detection")
st.write("Upload a solar panel image to detect its condition.")

# Load model and labels
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    return interpreter

model = load_model()

with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Remove class numbers from labels
labels = [label.split(" ", 1)[-1] for label in labels]

uploaded_file = st.file_uploader(
    "Upload Solar Panel Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Solar Panel", use_container_width=True)

    if st.button("Detect Fault"):
        input_details = model.get_input_details()
        output_details = model.get_output_details()

        image = image.resize((224, 224))
        input_dtype = input_details[0]["dtype"]

        image_array = np.asarray(image, dtype=input_dtype)
        image_array = np.expand_dims(image_array, axis=0)

        model.set_tensor(input_details[0]["index"], image_array)
        model.invoke()

        output = model.get_tensor(output_details[0]["index"])[0]

        scale, zero_point = output_details[0]["quantization"]
        if np.issubdtype(output.dtype, np.integer) and scale > 0:
            scores = (output.astype(np.float32) - zero_point) * scale
        else:
            scores = output.astype(np.float32)

        predicted_index = int(np.argmax(scores))

        st.subheader("Detection Result")
        st.success(f"Predicted Class: {labels[predicted_index]}")
        st.write("Model scores:")

        for label, score in zip(labels, scores):
            st.write(f"{label}: {score * 100:.2f}%")

        st.caption(
            "This is an AI prediction, not a confirmed electrical inspection."
        )
