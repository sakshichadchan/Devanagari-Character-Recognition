"""
app.py  -  Streamlit web app
Run locally with:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from predict import ModelError, load_model, predict_image
from preprocessing import ALLOWED_EXTENSIONS, ImageProcessingError

METRICS_PATH = Path(__file__).resolve().parent / "results" / "metrics.json"

st.set_page_config(page_title="Devanagari Character Recognition", page_icon="🔤")
st.title("🔤 Devanagari Handwritten Character Recognition")
st.caption("HOG features + Linear SVM (no deep learning)")


@st.cache_resource
def get_model():
    return load_model()


# ---- load the trained model (never retrains) ----
try:
    bundle = get_model()
except ModelError as error:
    st.error(str(error))
    st.info("Train the model on your computer with `python train.py`, then "
            "commit the generated `models/` folder to GitHub.")
    st.stop()

# ---- sidebar: real results from training ----
with st.sidebar:
    st.header("About")
    st.write("Pipeline: Image → Preprocessing → HOG → Linear SVM → Character")
    st.write("Classes: %d" % len(bundle["classes"]))
    if METRICS_PATH.exists():
        try:
            m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.write("Test accuracy: **%.2f%%**" % (m["accuracy"] * 100))
            st.write("Macro F1-score: **%.4f**" % m["f1_macro"])
        except Exception:
            pass


def show_result(image):
    """Run the prediction and display it (with friendly error messages)."""
    try:
        result = predict_image(image, bundle)
    except ImageProcessingError as error:
        st.warning(str(error))
        return
    except ModelError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Something went wrong while predicting. Please try another image.")
        return

    st.markdown(
        "<div style='text-align:center;font-size:96px;line-height:1.3'>%s</div>"
        % result["character"], unsafe_allow_html=True)
    st.success("Predicted class: **%s**  (%s)" % (result["folder"], result["name"]))
    with st.expander("Top 3 guesses (SVM decision scores)"):
        for item in result["top"]:
            st.write("%s  —  %s  —  score %.2f"
                     % (item["character"], item["name"], item["score"]))


def canvas_to_image(rgba):
    """Canvas pixels (RGBA) -> RGB image, drawn strokes placed on black."""
    arr = rgba.astype(np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = (arr[:, :, :3] * alpha).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


option = st.radio("Choose input method", ["Upload Image", "Draw Character"],
                  horizontal=True)

# =================== Option 1: upload ===================
if option == "Upload Image":
    uploaded = st.file_uploader("Upload a handwritten Devanagari character",
                                type=["png", "jpg", "jpeg", "bmp"])
    if uploaded is None:
        st.info("Please upload an image to get a prediction.")
    elif not uploaded.name.lower().endswith(ALLOWED_EXTENSIONS):
        st.error("Unsupported file type. Please upload PNG, JPG, JPEG or BMP.")
    else:
        try:
            image = Image.open(uploaded)
            image.load()
            st.image(image, caption="Uploaded image", width=250)
        except Exception:
            st.error("This file is not a valid image or it is corrupted.")
        else:
            show_result(image)

# =================== Option 2: draw ===================
else:
    try:
        from streamlit_drawable_canvas import st_canvas
    except Exception:
        st.error("The drawing canvas library is not installed. "
                 "Run: pip install -r requirements.txt")
        st.stop()

    if "canvas_id" not in st.session_state:
        st.session_state.canvas_id = 0

    st.write("Draw ONE character with the mouse (big and clear), then click Predict.")
    canvas = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=16,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280, width=280,
        drawing_mode="freedraw",
        key="canvas_%d" % st.session_state.canvas_id,
    )
    col1, col2 = st.columns(2)
    predict_clicked = col1.button("Predict", type="primary")
    if col2.button("Clear canvas"):
        st.session_state.canvas_id += 1
        st.rerun()

    if predict_clicked:
        if canvas is None or canvas.image_data is None:
            st.warning("The canvas is empty. Please draw a character first.")
        else:
            show_result(canvas_to_image(canvas.image_data))
