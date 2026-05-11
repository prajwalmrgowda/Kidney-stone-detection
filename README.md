# Kidney Stone Detection System

A deep learning-based system to detect kidney stones from CT scan images using Convolutional Neural Networks (CNN) and Support Vector Machine (SVM) classifiers.

## Overview

This project classifies CT scan images into two categories:
- **Kidney Stone** — CT scan shows presence of kidney stones
- **Normal** — Healthy kidney with no stones

The system applies several image preprocessing techniques before classification, achieving ~93% test accuracy with SVM.

## Dataset

The dataset contains **1609 CT scan images** across two classes:
| Class | Count |
|---|---|
| Kidney Stone | 781 |
| Normal | 828 |

> The dataset is not included in this repository due to its size (614 MB).  
> Download it from Kaggle and place it as `CT_SCAN/Kidney_stone/` and `CT_SCAN/Normal/`.

## Preprocessing Pipeline

1. **Denoising** — Bilateral filter, Anisotropic diffusion, Wavelet, Median, Gaussian, Non-local means
2. **Cropping** — Center crop to focus on the kidney region
3. **Thresholding** — Otsu's method and manual thresholding
4. **Edge Detection** — Canny edge detection
5. **Morphological Analysis** — Masking using HSV color space

## Models

| Model | Test Accuracy |
|---|---|
| CNN (6-layer) | ~90%+ |
| SVM (Polynomial kernel) | ~93.2% |

### CNN Architecture
- 6 convolutional blocks with ReLU activation and MaxPooling
- Dropout layers (0.2 – 0.6) for regularization
- Dense layer (512 units) + Sigmoid output
- Optimizer: Adam (lr=0.001), Loss: Binary Crossentropy

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `tensorflow`, `opencv-python`, `scikit-learn`, `scikit-image`, `MedPy`, `scipy`, `matplotlib`

## How to Run

### Run the full notebook (training + evaluation)
```bash
jupyter notebook Kidneystone.ipynb
```

Update the dataset path in the `Get_data(...)` cell:
```python
# Change this:
Get_data("C:/Users/prajwal mr/Downloads/archive/CT_SCAN", ...)

# To this:
Get_data("./CT_SCAN", ...)
```

### Run predictions using the pre-trained model
The saved model `kidney_stones_model.h5` is included. Use the last section of the notebook to load it and predict on a new image:

```python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

model = tf.keras.models.load_model('kidney_stones_model.h5')

img = image.load_img('your_ct_scan.jpg', target_size=(128, 128))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)
if (prediction > 0.75):
    print("Normal — no kidney stones detected.")
else:
    print("Kidney stone(s) detected.")
```

## Project Structure

```
├── Kidneystone.ipynb         # Main notebook (preprocessing + training + evaluation)
├── kidney_stones_model.h5    # Pre-trained Keras CNN model
├── KidneyStone final.html    # Exported HTML version of the notebook
├── requirements.txt
└── CT_SCAN/                  # Dataset (not included — download separately)
    ├── Kidney_stone/
    └── Normal/
```

## Results

- **SVM Test Accuracy:** 93.17%
- **SVM Train Accuracy:** 100%
- Confusion matrix and per-class metrics available in the notebook

---

*6th Semester Engineering Project*
