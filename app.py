import os
import tempfile

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from skimage.transform import resize

matplotlib.use("Agg")

IMG_SIZE = 150
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]            # PNEUMONIA = 1, same as the notebook
MODEL_FILES = {
    "MobileNetV2 (transfer learning)": "chest_xray_mobilenetv2.keras",
    "Baseline CNN": "chest_xray_baseline.keras",
}

st.set_page_config(page_title="Pneumonia X-ray Checker", page_icon="🫁", layout="centered")


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    from tensorflow import keras
    return keras.models.load_model(path)


# ---------------------------------------------------------------- preprocessing
def preprocess(img: Image.Image) -> np.ndarray:
    """Same pipeline as the notebook: grayscale -> 0-1 float -> 150x150x1."""
    img = ImageOps.exif_transpose(img).convert("L")
    arr = np.asarray(img, dtype="float32") / 255.0
    arr = resize(arr, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(arr, axis=(0, -1)).astype("float32")      # (1,150,150,1)


# ---------------------------------------------------------------- Grad-CAM
def is_mobilenet_model(model) -> bool:
    from tensorflow import keras
    return any(isinstance(l, keras.Model) for l in model.layers)


def make_gradcam_heatmap(img_array, model, last_conv_layer_name="out_relu"):
    """Grad-CAM for the notebook's MobileNetV2 model (nested base model).

    Layers are located by position/type, not by name, because auto-generated
    names such as 'dense_1' differ between sessions.
    """
    import tensorflow as tf
    from tensorflow import keras

    base = next(l for l in model.layers if isinstance(l, keras.Model))
    idx = model.layers.index(base)

    pre_model = keras.Model(model.inputs, model.layers[idx - 1].output)   # up to Rescaling
    conv_model = keras.Model(
        base.inputs, [base.get_layer(last_conv_layer_name).output, base.output]
    )
    head_layers = model.layers[idx + 1:]                                  # GAP, Dropout, Dense

    with tf.GradientTape() as tape:
        pre = pre_model([img_array], training=False)
        conv_out, y = conv_model(pre, training=False)
        tape.watch(conv_out)
        for layer in head_layers:
            y = layer(y, training=False)
        score = y[:, 0]                                                   # P(PNEUMONIA)

    grads = tape.gradient(score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4):
    """Blend a jet heatmap over a *grayscale* copy of the X-ray.

    Grayscale + proper alpha mixing keeps the colours readable. (Adding the heatmap
    on top of a bright or tinted image saturates everything to white.)
    """
    gray = ImageOps.exif_transpose(image).convert("L")
    base = np.asarray(gray.convert("RGB"), dtype="float32") / 255.0
    colors = matplotlib.colormaps["jet"](np.arange(256))[:, :3]
    heat = colors[np.uint8(255 * heatmap)]
    heat = resize(heat, base.shape[:2])                 # smooth upsample to image size
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
available = {n: p for n, p in MODEL_FILES.items() if os.path.exists(p)}

model = None
model_name = None
if available:
    model_name = st.sidebar.selectbox("Model", list(available))
    model = load_model(available[model_name])
else:
    st.sidebar.warning("No model file found next to app.py. Upload one below.")
    up = st.sidebar.file_uploader("Upload model (.keras)", type=["keras"])
    if up is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".keras") as f:
            f.write(up.getbuffer())
        model = load_model(f.name)
        model_name = "Uploaded model"

threshold = st.sidebar.slider(
    "Decision threshold", 0.05, 0.95, 0.50, 0.05,
    help="Probability at or above this is called PNEUMONIA. Lower values catch more "
         "pneumonia cases but give more false alarms on healthy X-rays. 0.5 is the "
         "setting used for your MobileNetV2 test results.",
)
show_cam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)
alpha = st.sidebar.slider("Heatmap strength", 0.1, 0.9, 0.4, 0.1)

# ---------------------------------------------------------------- main page
st.title("🫁 Chest X-ray Pneumonia Checker")
st.caption("Upload a chest X-ray and the model from your notebook will classify it as NORMAL or PNEUMONIA.")

if model is None:
    st.info("Add `chest_xray_mobilenetv2.keras` (or the baseline model) next to `app.py` to continue.")
    st.stop()

file = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file)
    x = preprocess(image)

    with st.spinner("Analysing..."):
        prob = float(model.predict(x, verbose=0)[0][0])                   # P(PNEUMONIA)

    label = CLASS_NAMES[int(prob >= threshold)]
    confidence = prob if label == "PNEUMONIA" else 1 - prob

    col1, col2 = st.columns(2)
    col1.image(image, caption="Uploaded X-ray", use_container_width=True)
    with col2:
        if label == "PNEUMONIA":
            st.error("### Prediction: PNEUMONIA")
        else:
            st.success("### Prediction: NORMAL")
        st.metric("Pneumonia probability", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f"{model_name} · threshold {threshold:.2f} · "
                   f"confidence in this label {confidence * 100:.1f}%")

    if show_cam:
        if is_mobilenet_model(model):
            try:
                heatmap = make_gradcam_heatmap(x, model)
                st.subheader("Grad-CAM: where the model looked")
                c1, c2 = st.columns(2)
                c1.image(ImageOps.exif_transpose(image).convert("L"), caption="Original", use_container_width=True)
                c2.image(overlay_heatmap(image, heatmap, alpha),
                         caption="Heatmap (red = most influence on the pneumonia score)",
                         use_container_width=True)
                st.caption("The heatmap shows what drove the model's pneumonia score. "
                           "It is a rough guide, not proof the model found a real lesion.")
            except Exception as e:
                st.info(f"Could not build the Grad-CAM heatmap for this model: {e}")
        else:
            st.info("Grad-CAM is available for the MobileNetV2 model only.")

    with st.expander("What the model saw"):
        st.image(x[0, :, :, 0], caption="150×150 grayscale input", clamp=True, width=200)

st.divider()
st.warning(
    "**Not a medical diagnosis.** This is a student/demo model trained on a small paediatric dataset. "
    "It can be wrong, especially on X-rays that look different from its training data. "
    "Always have a qualified doctor interpret chest X-rays."
)
