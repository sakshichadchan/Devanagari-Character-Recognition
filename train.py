"""
train.py
--------
Run with:   python train.py

Finds the DHCD dataset inside the 'dataset' folder, trains
HOG + Linear SVM, evaluates it, and saves the model and results.
Optional (for a quick test only):  python train.py --max-per-class 200
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                      # draw plots without a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from preprocessing import (
    ALLOWED_EXTENSIONS,
    HOG_PARAMS,
    IMAGE_SIZE,
    image_to_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
RANDOM_STATE = 42
EXPECTED_CLASSES = 46          # 36 consonants + 10 digits

# Official DHCD copy (same dataset as on Kaggle), used for automatic download
DATASET_URL = ("https://archive.ics.uci.edu/static/public/389/"
               "devanagari+handwritten+character+dataset.zip")


class DatasetError(Exception):
    """Raised for dataset problems. The message tells the user what to fix."""


# ----------------------------------------------------------------------------
# Class names -> Devanagari characters (DHCD folder naming)
# ----------------------------------------------------------------------------
CONSONANTS = [
    ("ka", "क"), ("kha", "ख"), ("ga", "ग"), ("gha", "घ"), ("kna", "ङ"),
    ("cha", "च"), ("chha", "छ"), ("ja", "ज"), ("jha", "झ"), ("yna", "ञ"),
    ("taamatar", "ट"), ("thaa", "ठ"), ("daa", "ड"), ("dhaa", "ढ"), ("adna", "ण"),
    ("ta", "त"), ("tha", "थ"), ("da", "द"), ("dha", "ध"), ("na", "न"),
    ("pa", "प"), ("pha", "फ"), ("ba", "ब"), ("bha", "भ"), ("ma", "म"),
    ("yaw", "य"), ("ra", "र"), ("la", "ल"), ("waw", "व"), ("motosaw", "श"),
    ("petchiryakha", "ष"), ("patalosaw", "स"), ("ha", "ह"), ("chhya", "क्ष"),
    ("tra", "त्र"), ("gya", "ज्ञ"),
]
DIGITS = ["०", "१", "२", "३", "४", "५", "६", "७", "८", "९"]


def describe_class(folder_name):
    """Return (short english name, Devanagari character) for a class folder."""
    text = folder_name.lower()
    m = re.search(r"character[_\s-]*(\d+)", text)
    if m and 1 <= int(m.group(1)) <= len(CONSONANTS):
        name, char = CONSONANTS[int(m.group(1)) - 1]
        return name, char
    m = re.search(r"digit[_\s-]*(\d+)", text)
    if m and 0 <= int(m.group(1)) <= 9:
        d = int(m.group(1))
        return "digit_" + str(d), DIGITS[d]
    return folder_name, folder_name        # unknown naming: show folder name


def natural_key(name):
    """Sort 'character_2_kha' before 'character_10_yna'; characters before digits."""
    nums = [int(n) for n in re.findall(r"\d+", name)]
    return (name.lower().startswith("digit"), nums, name.lower())


# ----------------------------------------------------------------------------
# Finding the dataset automatically
# ----------------------------------------------------------------------------
def has_images(folder):
    """True if the folder directly contains at least one image file."""
    try:
        return any(
            p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
            for p in folder.iterdir()
        )
    except OSError:
        return False


def subfolders(folder):
    try:
        return sorted(
            p for p in folder.iterdir()
            if p.is_dir() and not p.name.startswith((".", "__"))
        )
    except OSError:
        return []


def class_folders(folder):
    """Sub-folders of `folder` that contain images (= one folder per class)."""
    return [p for p in subfolders(folder) if has_images(p)]


def all_folders(root, max_depth=5):
    """The root and every folder below it, shallowest first."""
    found, level = [root], [root]
    for _ in range(max_depth):
        level = [s for f in level for s in subfolders(f)]
        found += level
    return found


def find_dataset(root):
    """
    Look inside `root` for a DHCD dataset. Supports:
      A) .../Train/<classes>  and  .../Test/<classes>
      B) .../Train/<classes>  only      (test part is split off automatically)
      C) .../<classes>  only            (train/test split done automatically)
    Returns (train_dict, test_dict_or_None) where dict = {class_name: [files]}.
    """
    if not root.exists() or not subfolders(root):
        raise DatasetError(
            "Dataset not found.\n"
            "  1. Download 'Devanagari Handwritten Character Dataset' (Kaggle or UCI:\n"
            "     https://archive.ics.uci.edu/dataset/389).\n"
            "  2. Unzip it and put the extracted folder inside:  " + str(root) + "\n"
            "  3. Run  python train.py  again."
        )

    folders = all_folders(root)
    train_names = ("train", "training")
    test_names = ("test", "testing")

    # A / B: a folder that has a Train sub-folder
    for folder in folders:
        subs = {s.name.lower(): s for s in subfolders(folder)}
        train_dir = next((subs[n] for n in train_names if n in subs), None)
        if train_dir is None or not class_folders(train_dir):
            continue
        test_dir = next((subs[n] for n in test_names if n in subs), None)
        train = collect(train_dir)
        if test_dir is not None and class_folders(test_dir):
            return train, collect(test_dir)
        print("WARNING: no usable 'Test' folder found. 20% of the training "
              "images will be used for testing instead.")
        return train, None

    # C: a folder that directly contains the class folders
    for folder in folders:
        if len(class_folders(folder)) >= 2:
            return collect(folder), None

    # Nothing worked: explain what we found
    raise DatasetError(
        "A dataset folder was found but its structure is not recognised.\n"
        "Expected one of these layouts inside '" + str(root) + "':\n"
        "    Train/<class folders with images>  +  Test/<class folders with images>\n"
        "    or just  <class folders with images>\n"
        "Images must be PNG/JPG/JPEG/BMP files inside the class folders."
    )


def collect(split_dir):
    """Read {class_name: [image paths]} from a Train or Test folder."""
    data = {}
    for cls in subfolders(split_dir):
        files = sorted(
            p for p in cls.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        if not files:
            print("WARNING: class folder '%s' is empty - skipped." % cls.name)
            continue
        data[cls.name] = files
    return data


def download_dataset(url=DATASET_URL):
    """Download and unzip DHCD into the dataset folder (only if it is empty)."""
    zip_path = DATASET_DIR / "dhcd_download.zip"
    try:
        DATASET_DIR.mkdir(exist_ok=True)
        print("Dataset folder is empty - downloading DHCD automatically (about 100 MB) ...")
        last = [-10]

        def progress(blocks, block_size, total):
            if total > 0:
                pct = min(100, blocks * block_size * 100 // total)
                if pct >= last[0] + 10:
                    last[0] = pct
                    print("  downloaded %d%%" % pct)

        urllib.request.urlretrieve(url, str(zip_path), progress)
        print("Unzipping ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATASET_DIR)
        print("Dataset ready.")
    except Exception as error:
        print("WARNING: automatic download failed (%s)." % error)
    finally:
        if zip_path.exists():
            zip_path.unlink()


# ----------------------------------------------------------------------------
# Loading images -> HOG features
# ----------------------------------------------------------------------------
def load_features(data, class_index, max_per_class=None, label=""):
    """Preprocess every image and compute HOG. Bad images are skipped."""
    X, y, skipped, done = [], [], 0, 0
    total = sum(len(v) if not max_per_class else min(len(v), max_per_class)
                for k, v in data.items() if k in class_index)
    for cls, files in data.items():
        if cls not in class_index:
            print("WARNING: '%s' folder (%s) is not in the training classes - ignored."
                  % (cls, label))
            continue
        if max_per_class:
            files = files[:max_per_class]
        for path in files:
            try:
                X.append(image_to_features(path))
                y.append(class_index[cls])
            except Exception:
                skipped += 1               # corrupted / blank image
            done += 1
            if done % 10000 == 0:
                print("  %s: %d / %d images processed" % (label, done, total))
    if not X:
        raise DatasetError("No readable images were found in the %s data." % label)
    print("  %s: %d images used, %d skipped (corrupted/blank)" % (label, len(X), skipped))
    return np.array(X, dtype=np.float32), np.array(y)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="use only N images per class (quick test)")
    args = parser.parse_args()

    for folder in (DATASET_DIR, MODELS_DIR, RESULTS_DIR):
        folder.mkdir(exist_ok=True)

    start = time.time()
    if not subfolders(DATASET_DIR):
        download_dataset()
    print("Step 1: Looking for the dataset in", DATASET_DIR)
    train_data, test_data = find_dataset(DATASET_DIR)

    class_names = sorted(train_data.keys(), key=natural_key)
    print("Step 2: Found %d classes." % len(class_names))
    if len(class_names) < 2:
        raise DatasetError("Only %d class folder found - at least 2 are needed."
                           % len(class_names))
    if len(class_names) != EXPECTED_CLASSES:
        print("WARNING: DHCD should have %d classes but %d were found. "
              "Training continues anyway." % (EXPECTED_CLASSES, len(class_names)))
    class_index = {name: i for i, name in enumerate(class_names)}
    missing = [c for c in class_names if test_data and c not in test_data]
    if missing:
        print("WARNING: these classes have no test folder:", ", ".join(missing))

    print("Step 3-5: Loading images, preprocessing, extracting HOG features ...")
    X_train, y_train = load_features(train_data, class_index, args.max_per_class, "train")
    if test_data is not None:
        X_test, y_test = load_features(test_data, class_index, args.max_per_class, "test")
    else:
        # No separate test folder: split BEFORE training (no data leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train,
            random_state=RANDOM_STATE)

    print("Step 6: Training Linear SVM on %d images (%d HOG features each) ..."
          % (len(X_train), X_train.shape[1]))
    model = LinearSVC(C=0.5, dual=False, max_iter=2000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    print("Step 7: Evaluating on %d unseen test images ..." % len(X_test))
    y_pred = model.predict(X_test)
    labels = list(range(len(class_names)))
    short_names = [describe_class(c)[0] for c in class_names]

    accuracy = accuracy_score(y_test, y_pred)
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=short_names, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # ---- save results ----
    metrics = {
        "accuracy": accuracy,
        "precision_macro": p_mac, "recall_macro": r_mac, "f1_macro": f_mac,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f_w,
        "train_images": int(len(X_train)), "test_images": int(len(X_test)),
        "num_classes": len(class_names), "num_features": int(X_train.shape[1]),
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS_DIR / "metrics.txt", "w", encoding="utf-8") as f:
        f.write("Devanagari Character Recognition - HOG + Linear SVM\n")
        f.write("Train images: %d | Test images: %d | Classes: %d | HOG features: %d\n\n"
                % (len(X_train), len(X_test), len(class_names), X_train.shape[1]))
        f.write("Accuracy            : %.4f\n" % accuracy)
        f.write("Precision (macro)   : %.4f\n" % p_mac)
        f.write("Recall    (macro)   : %.4f\n" % r_mac)
        f.write("F1-score  (macro)   : %.4f\n" % f_mac)
        f.write("Precision (weighted): %.4f\n" % p_w)
        f.write("Recall    (weighted): %.4f\n" % r_w)
        f.write("F1-score  (weighted): %.4f\n\n" % f_w)
        f.write("Classification report\n")
        f.write(report)
    save_confusion_matrix(cm, short_names, RESULTS_DIR / "confusion_matrix.png")

    print("Step 8: Saving model and class mapping ...")
    joblib.dump(model, MODELS_DIR / "hog_svm_model.joblib")
    mapping = {
        "image_size": IMAGE_SIZE,
        "hog_params": json.loads(json.dumps(HOG_PARAMS)),
        "classes": [
            {"index": i, "folder": c,
             "name": describe_class(c)[0], "character": describe_class(c)[1]}
            for i, c in enumerate(class_names)
        ],
    }
    with open(MODELS_DIR / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    print("\n================ RESULTS ================")
    print("Accuracy            : %.2f%%" % (accuracy * 100))
    print("Precision (macro)   : %.4f" % p_mac)
    print("Recall    (macro)   : %.4f" % r_mac)
    print("F1-score  (macro)   : %.4f" % f_mac)
    print("F1-score  (weighted): %.4f" % f_w)
    print("=========================================")
    print("Saved in 'models' and 'results' folders. Time: %.1f min"
          % ((time.time() - start) / 60))
    print("Now run:  streamlit run app.py")


def save_confusion_matrix(cm, names, path):
    """Save a normalised confusion matrix as a PNG picture."""
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion Matrix (each row normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except DatasetError as error:
        print("\nDATASET ERROR:", error)
        sys.exit(1)
