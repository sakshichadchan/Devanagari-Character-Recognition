"""
preprocessing.py
----------------
ONE reusable preprocessing + HOG module.
Both training (train.py) and prediction (predict.py / app.py) use the
functions in this file, so the model always sees identical features.

Pipeline:  any image -> clean 32x32 grayscale (white character on black)
                     -> HOG feature vector
"""

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from skimage.feature import hog

# ----------------------------------------------------------------------------
# Fixed settings (shared by training and prediction - do not change one
# without retraining the model)
# ----------------------------------------------------------------------------
IMAGE_SIZE = 32          # final image is 32 x 32 (same size as DHCD images)
CHAR_SIZE = 28           # character is fitted inside 28 x 28 (2 px margin)
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

HOG_PARAMS = {
    "orientations": 9,             # 9 gradient direction bins
    "pixels_per_cell": (4, 4),     # small cells capture thin strokes
    "cells_per_block": (2, 2),     # blocks of 2x2 cells for normalisation
    "block_norm": "L2-Hys",
}


class ImageProcessingError(Exception):
    """Raised when an image cannot be used. The message is user-friendly."""


# ----------------------------------------------------------------------------
# Step 1: load any kind of image input as a grayscale float array (0..255)
# ----------------------------------------------------------------------------
def _to_pil(source):
    """Accept a file path, an uploaded file, a PIL image or a numpy array."""
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, np.ndarray):
            arr = source
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            img = Image.fromarray(arr)
        else:
            img = Image.open(source)      # path or file-like object
        img.load()                        # forces full decoding (catches corrupt files)
        return img
    except ImageProcessingError:
        raise
    except Exception:
        raise ImageProcessingError(
            "This file could not be read as an image. It may be corrupted "
            "or not a real PNG/JPG/BMP image."
        )


def _to_gray_array(img):
    """Convert any PIL image mode (L, RGB, RGBA, P, 16-bit ...) to float gray."""
    try:
        img = ImageOps.exif_transpose(img)    # fix phone-photo rotation
    except Exception:
        pass

    w, h = img.size
    if w < 1 or h < 1:
        raise ImageProcessingError("The image is empty (width or height is 0).")

    # Transparent images: place them on a white background first
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)

    # Very large images: shrink first (faster, also removes small noise)
    if max(img.size) > 1000:
        img = img.copy()
        img.thumbnail((1000, 1000))

    if img.mode in ("I", "I;16", "F"):        # 16-bit / float images
        arr = np.asarray(img, dtype=np.float32)
        low, high = float(arr.min()), float(arr.max())
        if high > low:
            arr = (arr - low) / (high - low) * 255.0
        return arr

    gray = img.convert("L")
    # Noisy images: median filter removes salt-and-pepper noise.
    # Only for bigger images, so thin strokes of 32x32 images are not damaged.
    if max(gray.size) > 64:
        gray = gray.filter(ImageFilter.MedianFilter(3))
    return np.asarray(gray, dtype=np.float32)


# ----------------------------------------------------------------------------
# Step 2: the main preprocessing function
# ----------------------------------------------------------------------------
def preprocess_image(source):
    """
    Convert any image into a standard 32x32 uint8 image:
    white character on a black background, centred, with a 2 px margin.

    Raises ImageProcessingError (with a simple message) if the image is
    unusable, e.g. corrupted, empty or completely blank.
    """
    gray = _to_pil(source)
    gray = _to_gray_array(gray)

    # Background = the most common brightness (median). Ink = whatever
    # differs from it. This works for BOTH black-on-white and white-on-black
    # images, so no manual inversion is needed.
    background = np.median(gray)
    ink = np.abs(gray - background)

    peak = ink.max()
    if peak < 30:
        raise ImageProcessingError(
            "The image looks blank - no handwritten character was found."
        )
    ink = ink / peak * 255.0                      # stretch contrast to 0..255

    # Find the bounding box of the character and crop to it
    mask = ink > 0.25 * 255
    min_pixels = max(4, int(0.0005 * mask.size))
    if mask.sum() < min_pixels:
        raise ImageProcessingError(
            "Too little handwriting was found in the image. Please use a "
            "clearer, bigger character."
        )
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    crop = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # Resize the character so its longer side is 28 px (aspect ratio kept)
    h, w = crop.shape
    scale = CHAR_SIZE / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = Image.fromarray(crop.astype(np.uint8)).resize(
        (new_w, new_h), Image.LANCZOS
    )

    # Paste it in the centre of a black 32x32 canvas
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    canvas.paste(small, ((IMAGE_SIZE - new_w) // 2, (IMAGE_SIZE - new_h) // 2))
    return np.asarray(canvas, dtype=np.uint8)


# ----------------------------------------------------------------------------
# Step 3: HOG feature extraction
# ----------------------------------------------------------------------------
def extract_hog(image_32x32):
    """HOG feature vector of a preprocessed 32x32 image."""
    return hog(
        image_32x32.astype(np.float32) / 255.0,
        feature_vector=True,
        **HOG_PARAMS,
    ).astype(np.float32)


def expected_feature_length():
    """Number of HOG features for the current settings (1764 by default)."""
    return len(extract_hog(np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)))


def image_to_features(source):
    """Full pipeline: image -> preprocessing -> HOG vector."""
    return extract_hog(preprocess_image(source))
