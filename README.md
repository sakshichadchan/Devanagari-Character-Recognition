# Handwritten Devanagari Character Recognition using HOG Features and Linear SVM

A simple machine-learning project that recognises handwritten Devanagari characters
(36 consonants + 10 digits) using **HOG features** and a **Linear SVM**.
No deep learning (CNN / TensorFlow / PyTorch) is used.

```
Image → Preprocessing → HOG Features → Linear SVM → Devanagari Character
```

## Project Overview
The user uploads a picture of a handwritten character, or draws one with the mouse in a
Streamlit web app. The image is cleaned, converted to HOG features, and the trained
Linear SVM predicts which of the 46 classes it is.

## Problem Statement
Handwritten Devanagari characters look different for every writer (thickness, slant, size,
noise). The task is to automatically recognise the character from its image using classical
machine learning.

## Objectives
- Build a complete character-recognition pipeline with HOG + Linear SVM.
- Train and evaluate it on the real DHCD dataset (46 classes).
- Provide an easy web app for upload and drawing-based prediction.
- Handle wrong inputs, missing files and bad datasets without crashing.

## Dataset
**Devanagari Handwritten Character Dataset (DHCD)** from Kaggle
(search "Devanagari Handwritten Character Dataset" on kaggle.com).
- 46 classes (36 consonants, 10 digits)
- 32 × 32 grayscale images, about 92,000 images (training + testing folders)

The dataset is **not** stored in this repository because it is large; `train.py` downloads it automatically.

## Technologies Used
Python, Pillow, NumPy, scikit-image (HOG), scikit-learn (`LinearSVC`, metrics),
Matplotlib (confusion matrix), Streamlit, streamlit-drawable-canvas.

## HOG Explanation
HOG (Histogram of Oriented Gradients) describes the **shape** of a character by looking at
the direction of edges. The 32×32 image is divided into small 4×4 cells; in each cell a
histogram of edge directions (9 bins) is computed; groups of 2×2 cells are normalised.
All values are joined into one vector of **1764 numbers** per image. Strokes of
a character give a characteristic pattern, which makes HOG a good fit for handwriting.

## Linear SVM Explanation
A Support Vector Machine finds the boundary that separates classes with the **largest
margin**. A *linear* SVM uses straight (hyper-plane) boundaries, which works well for
high-dimensional HOG vectors and trains fast. With 46 classes, `LinearSVC` uses a
one-vs-rest strategy (one SVM per class; the highest score wins).

## Project Workflow
1. Find dataset and class folders automatically.
2. Load images (corrupted/blank images are skipped).
3. Preprocess: any image → 32×32, white character on black, centred.
4. Extract HOG features.
5. Train `LinearSVC` (random_state = 42) on the training images.
6. Evaluate on the separate test images (test data is never used for training).
7. Save the model, class mapping, metrics and confusion matrix.
8. Streamlit app loads the saved model and predicts.

## Project Structure
```text
Devanagari-Character-Recognition/
├── app.py             # Streamlit app (upload + draw)
├── train.py           # trains and evaluates the model
├── preprocessing.py   # preprocessing + HOG (used by training AND prediction)
├── predict.py         # loads the model and predicts
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/           # put the Kaggle dataset here (not uploaded to GitHub)
├── models/            # trained model is saved here (uploaded to GitHub)
└── results/           # metrics + confusion matrix (uploaded to GitHub)
```

## Installation
Python 3.9 – 3.12 is recommended.
```bash
pip install -r requirements.txt
```

## How to Run Training
```bash
python train.py
```
That is all. If the `dataset/` folder is empty, `train.py` **downloads and unzips DHCD
automatically** (needs internet, about 100 MB). Training then takes a few minutes and creates
`models/hog_svm_model.joblib`, `models/class_mapping.json`, `results/metrics.txt`,
`results/metrics.json` and `results/confusion_matrix.png`.

If the automatic download fails (no internet / blocked), download DHCD manually from Kaggle
or https://archive.ics.uci.edu/dataset/389, unzip it, and put the extracted folder inside
`dataset/`. Any common layout works, e.g.
`dataset/DevanagariHandwrittenCharacterDataset/Train/...`. Then run `python train.py` again.

For a quick test only: `python train.py --max-per-class 200`.

## How to Run Streamlit
```bash
streamlit run app.py
```
Command-line prediction is also possible: `python predict.py path/to/image.png`

## Deploy on GitHub + Streamlit Community Cloud
1. Train once on your computer (`python train.py`) so the `models/` and `results/` folders
   are filled. (Streamlit Cloud does not have the dataset, so the trained model must be in the repo.)
2. Create a GitHub repository and upload **all files and folders** of this project
   (including `models/` and `results/`; the `dataset/` contents are ignored automatically).
3. Go to https://share.streamlit.io → *New app* → select your repository, branch `main`,
   main file `app.py` → *Deploy*.

If you retrain later, upload the new `models/` and `results/` files again.
Library versions in `requirements.txt` are fixed on purpose, so the model trained on your
computer loads correctly on Streamlit Cloud.

## Evaluation Metrics
`train.py` computes everything on the real test images and saves it in `results/`:
Accuracy, Precision, Recall, F1-score (macro and weighted averages), the full
classification report, and a confusion matrix image. No numbers are hard-coded - after
training, open `results/metrics.txt` and `results/confusion_matrix.png` and put your own
results in your report.

## Features
- Fully automatic dataset detection and training with one command
- One shared preprocessing function for training and prediction
- Works with PNG, JPG, JPEG, BMP; grayscale, RGB, RGBA, transparent images
- Dark-on-white and white-on-black images both work (background auto-detected)
- Upload mode and mouse-drawing mode
- Shows predicted Devanagari character, class name and top-3 guesses

## Error Handling
Friendly messages (no Python tracebacks) for: no image, invalid/corrupted file,
unsupported type, empty/blank image, tiny or huge images, empty canvas, missing/untrained
model, damaged model file, HOG mismatch. In `train.py`: missing dataset, wrong location or
structure, missing Train/Test folder (test split is made automatically), empty class
folder, corrupted images (skipped), unexpected number of classes (warning).

## Limitations
- Works on one isolated character at a time (no words or sentences).
- HOG + linear SVM is less accurate than CNNs on messy handwriting.
- Compound or unusual characters outside the 46 DHCD classes cannot be recognised.
- Photos with a cluttered background may fail.

## Future Scope
Try RBF-SVM or other classifiers, add data augmentation, compare with a CNN, segment
whole words into characters, and build a mobile app.
