import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "chest_xray_baseline.keras"
IMAGE_SIZE = (150, 150)

st.set_page_config(
    page_title="Chest X-ray AI Demo",
    page_icon="🩻",
    layout="wide"
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def preprocess_image(uploaded_file):
    """Match the notebook's grayscale, 150x150, [0,1] preprocessing."""
    image = Image.open(uploaded_file).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array[np.newaxis, ..., np.newaxis], image

def find_last_conv_layer(model):
    """Find the last Conv2D layer, including layers nested in submodels."""
    found = []

    def visit(current):
        for layer in current.layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                found.append(layer)
            if isinstance(layer, tf.keras.Model):
                visit(layer)

    visit(model)
    if not found:
        raise ValueError("No Conv2D layer was found. Grad-CAM needs a convolutional layer.")
    return found[-1]

def make_gradcam(model, image_batch):
    """Create a Grad-CAM heatmap for the model's pneumonia output."""
    conv_layer = find_last_conv_layer(model)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output]
    )

    image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor, training=False)
        pneumonia_score = predictions[:, 0]

    gradients = tape.gradient(pneumonia_score, conv_outputs)
    if gradients is None:
        raise ValueError("Could not calculate gradients for the selected convolutional layer.")

    weights = tf.reduce_mean(gradients, axis=(1, 2))
    feature_maps = conv_outputs[0]
    weights = weights[0]

    cam = tf.reduce_sum(feature_maps * weights[tf.newaxis, tf.newaxis, :], axis=-1)
    cam = tf.maximum(cam, 0)
    max_value = tf.reduce_max(cam)
    cam = cam / (max_value + tf.keras.backend.epsilon())
    return cam.numpy()

def create_overlay(original_image, heatmap):
    """Resize and blend a Grad-CAM heatmap with the grayscale X-ray."""
    heatmap_image = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255))
    heatmap_image = heatmap_image.resize(original_image.size, Image.Resampling.BILINEAR)
    heatmap_array = np.asarray(heatmap_image, dtype=np.float32) / 255.0

    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap_array)[..., :3]
    original = np.asarray(original_image.convert("RGB"), dtype=np.float32) / 255.0

    overlay = np.clip(0.55 * original + 0.45 * colored_heatmap, 0, 1)
    return (overlay * 255).astype(np.uint8)

st.title("🩻 Chest X-ray Pneumonia Detection")
st.caption("Deep-learning project | Custom CNN | Grad-CAM explainability")

st.warning(
    "Educational demonstration only. This model is not a medical device and "
    "must not be used to diagnose, exclude, or guide treatment for pneumonia. "
    "Predictions and Grad-CAM maps require clinical interpretation."
)

model = load_model()
if model is None:
    st.error("Model file not found.")
    st.markdown(
        "Place **chest_xray_baseline.keras** in the same folder as `app.py`. "
        "This is the model saved in your notebook."
    )
    st.stop()

st.sidebar.header("Prediction settings")
threshold = st.sidebar.slider(
    "Pneumonia decision threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.30,
    step=0.05,
    help="Your notebook uses 0.30 as its selected validation threshold. "
         "Changing this changes the displayed class, not the model probability."
)
st.sidebar.info("Input expected by the model: 150 × 150, grayscale, pixel values 0–1.")

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["jpg", "jpeg", "png"],
    help="Upload one frontal chest X-ray image."
)

if uploaded_file is not None:
    try:
        image_batch, original_image = preprocess_image(uploaded_file)
        probability = float(model.predict(image_batch, verbose=0)[0][0])
        prediction = "PNEUMONIA" if probability >= threshold else "NORMAL"

        st.subheader("Prediction result")
        result_col, probability_col = st.columns([1, 2])

        with result_col:
            if prediction == "PNEUMONIA":
                st.error("Model prediction: PNEUMONIA")
            else:
                st.success("Model prediction: NORMAL")
            st.metric("Pneumonia probability", f"{probability * 100:.2f}%")
            st.caption(f"Decision threshold: {threshold:.2f}")

        with probability_col:
            st.write("Model output")
            st.progress(int(round(probability * 100)))
            st.write(f"Pneumonia: **{probability * 100:.2f}%**")
            st.write(f"Normal score (1 − pneumonia probability): **{(1-probability) * 100:.2f}%**")

        st.divider()
        st.subheader("Grad-CAM explainability")
        st.write(
            "The heatmap highlights image regions that contributed to the model's "
            "pneumonia score. It is an explanation of model behavior, not proof "
            "that a disease is present in a highlighted region."
        )

        with st.spinner("Generating Grad-CAM heatmap..."):
            heatmap = make_gradcam(model, image_batch)
            overlay = create_overlay(original_image, heatmap)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(original_image, caption="Original X-ray", use_container_width=True)
        with col2:
            st.image(heatmap, caption="Grad-CAM heatmap", clamp=True, use_container_width=True)
        with col3:
            st.image(overlay, caption="X-ray + Grad-CAM overlay", use_container_width=True)

        st.caption(
            "Warm colors indicate regions with stronger positive influence on this "
            "model's pneumonia score. Grad-CAM can be noisy and may highlight "
            "irrelevant features."
        )

    except Exception as error:
        st.error(f"Could not process this image: {error}")
        st.info("Check that the uploaded file is a valid image and that the model file matches the notebook architecture.")

st.divider()
st.caption("Model: Custom CNN from the supplied notebook | Input: 150 × 150 grayscale")
