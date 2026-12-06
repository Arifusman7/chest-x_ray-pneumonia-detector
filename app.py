import os
import numpy as np
import streamlit as st
import matplotlib
from PIL import Image, UnidentifiedImageError
from skimage.transform import resize

MODEL_PATH = os.environ.get("MODEL_PATH", "chest_xray_mobilenetv2.keras")
IMG_SIZE = 150  # same size used when training

st.set_page_config(page_title="Chest X-Ray Pneumonia Detector", page_icon="🫁", layout="centered")


# ---------- Model and Grad-CAM helpers ----------
@st.cache_resource(show_spinner="Loading model...")
def load_models(path):
    """Load the saved model and find the nested MobileNetV2 block (used for Grad-CAM)."""
    import tensorflow as tf

    model = tf.keras.models.load_model(path)
    base_name = next((l.name for l in model.layers if "mobilenet" in l.name.lower()), None)
    return model, base_name


def preprocess(img):
    """Same steps as the notebook: grayscale -> 150x150 -> values 0 to 1 -> (1,150,150,1)."""
    gray = np.array(img.convert("L"))
    small = resize(gray, (IMG_SIZE, IMG_SIZE))  # also scales 0-255 to 0-1, like in training
    return small[np.newaxis, ..., np.newaxis].astype("float32")


def make_gradcam(model, base_name, x):
    """Returns a small heatmap (values 0 to 1) showing what pushed the pneumonia score up.

    The model is replayed layer by layer: layers before the MobileNetV2 block, the block itself
    (its output is the last convolutional feature map), then the layers after it.
    """
    import tensorflow as tf

    names = [l.name for l in model.layers]
    idx = names.index(base_name)
    before = model.layers[1:idx]      # skip the InputLayer
    base = model.layers[idx]
    after = model.layers[idx + 1:]

    with tf.GradientTape() as tape:
        h = tf.convert_to_tensor(x)
        for layer in before:
            # the notebook model repeats the grayscale channel 3 times with Concatenate
            h = layer([h, h, h]) if isinstance(layer, tf.keras.layers.Concatenate) else layer(h)
        conv_out = base(h, training=False)
        tape.watch(conv_out)
        p = conv_out
        for layer in after:
            p = layer(p)
        score = p[:, 0]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.maximum(cam, 0)
    cam = tf.math.divide_no_nan(cam, tf.reduce_max(cam))
    return cam.numpy()


def overlay_heatmap(gray, cam, alpha=0.4):
    """Draw the heatmap on top of the grayscale X-ray. Returns an RGB array with values 0 to 1."""
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    cam_big = np.asarray(cam_img, dtype="float32") / 255.0
    heat = matplotlib.colormaps["jet"](cam_big)[..., :3]
    base = np.stack([gray] * 3, axis=-1)
    return np.clip((1 - alpha) * base + alpha * heat, 0.0, 1.0)


def show_image(img, caption):
    """st.image that works on old and new Streamlit versions."""
    try:
        st.image(img, caption=caption, clamp=True, width="stretch")
    except TypeError:
        st.image(img, caption=caption, clamp=True, use_container_width=True)


# ---------- Page ----------
st.title("🫁 Chest X-Ray Pneumonia Detector")
st.caption("MobileNetV2 transfer-learning model trained on the Kaggle Chest X-Ray Images (Pneumonia) dataset.")

st.warning(
    "**Educational project only.** This is not a medical device and must not be used to diagnose "
    "or treat anyone. It was trained on chest X-rays of young children from one hospital, "
    "so it may not work on other patients or other X-ray machines."
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05,
        help="Probability at or above this value is labelled PNEUMONIA. "
             "Lower values catch more pneumonia but raise more false alarms.",
    )
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True)
    st.header("About the model")
    st.markdown(
        "**Test set (624 images, threshold 0.5)**\n\n"
        "- ROC-AUC: 0.956\n"
        "- Pneumonia recall: 0.946\n"
        "- NORMAL recall: 0.782\n"
        "- Accuracy: 0.885\n\n"
        "About 1 in 5 normal X-rays were wrongly flagged as pneumonia in testing."
    )

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found: `{MODEL_PATH}`. Save it from your Colab notebook with "
        "`model2.save('chest_xray_mobilenetv2.keras')` and put it in the same folder as app.py."
    )
    st.stop()

try:
    model, base_name = load_models(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.info("Tip: use the same TensorFlow version that you used to train and save the model.")
    st.stop()

uploaded = st.file_uploader("Upload a chest X-ray image (JPG or PNG)", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Upload an image to see the prediction.")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("That file could not be read as an image. Please try another JPG or PNG.")
    st.stop()

x = preprocess(image)
prob = float(model.predict(x, verbose=0)[0][0])
label = "PNEUMONIA" if prob >= threshold else "NORMAL"

st.subheader("Prediction")
col1, col2 = st.columns(2)
with col1:
    show_image(x[0, :, :, 0], "Image as the model sees it (150 x 150)")
with col2:
    st.metric("Pneumonia probability", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if label == "PNEUMONIA":
        st.error(f"Prediction: **{label}**")
    else:
        st.success(f"Prediction: **{label}**")
    if abs(prob - threshold) < 0.15:
        st.info("The probability is close to the threshold, so the model is not very sure about this one.")

if show_cam:
    st.subheader("Grad-CAM heatmap")
    if base_name is None:
        st.warning("Grad-CAM is not available: no MobileNetV2 block was found inside the model.")
    else:
        try:
            cam = make_gradcam(model, base_name, x)
            show_image(
                overlay_heatmap(x[0, :, :, 0], cam),
                "Warm colours: regions that pushed the pneumonia score up the most.",
            )
            st.caption(
                "Grad-CAM shows where the model looked, not where disease is. "
                "A heatmap on the lungs does not prove the prediction is right, "
                "and the map is coarse (5 x 5 stretched to the image size)."
            )
        except Exception as e:
            st.warning(f"Could not render the Grad-CAM heatmap: {e}")

st.caption(
    "The model only knows chest X-rays. It cannot tell whether an uploaded image is really a chest X-ray, "
    "so it will still give an answer for any picture."
)
