# Automated Liver Lesion Segmentation in CT Images using U-Net and Deep Learning

A recreated, modular implementation based on the implementation details and code snippets in the supplied project report. It uses PyTorch, OpenCV, NumPy, and Flask.

> **Important:** This repository contains recreated source code, not the original source files. The report does not include the trained `models/unet.pth` weights or the LiTS dataset. You must provide those separately. This is an educational/research project, not a clinical diagnostic tool.

## Features

- Grayscale CT image loading and preprocessing to 256 × 256
- PyTorch U-Net with encoder/decoder skip connection
- Supervised training using paired CT images and binary masks
- Prediction probability map and thresholded binary mask
- Morphological opening/closing and largest connected-component filtering
- Overlay visualization
- Flask interface for uploading an image and viewing input, mask, and overlay

## Project structure

```text
LiverLesionProject/
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── postprocessing.py
│   └── inference.py
├── templates/
│   └── index.html
├── static/results/
├── data/
│   ├── images/
│   └── masks/
└── models/
    └── (place unet.pth here after training)
```

## 1. Set up the environment

Python 3.9+ is recommended. From this project folder:

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU training, install the PyTorch build compatible with your CUDA version using the official PyTorch installation selector. CPU inference is supported.

## 2. Prepare the dataset

Place paired 2D grayscale CT images and binary lesion masks in:

```text
data/images/
data/masks/
```

Each image must have a matching mask filename, for example:

```text
data/images/case_001.png
data/masks/case_001.png
```

Supported image formats: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`.

Masks should have lesion pixels represented by non-zero values and background pixels represented by zero. The loader resizes images and masks to 256 × 256. This starter implementation expects exported 2D slices; it does not read raw NIfTI volumes directly.

## 3. Train the U-Net

```bash
python train.py --images data/images --masks data/masks --epochs 10 --batch-size 8
```

The model weights are saved to `models/unet.pth`. Training uses binary cross-entropy loss and Adam. Use a CUDA-enabled PyTorch installation for GPU training when available.

## 4. Predict on one image

```bash
python predict.py --image path/to/ct_slice.png --weights models/unet.pth --output-dir outputs
```

The output directory contains `probability.png`, `mask.png`, and `overlay.png`. The default threshold is `0.8`; change it with `--threshold`.

## 5. Run the Flask web application

Make sure `models/unet.pth` exists, then run:

```bash
python app.py
```

Open `http://127.0.0.1:5000` and upload a CT slice to see the input, predicted mask, overlay, and basic lesion-pixel statistics.

## Notes and limitations

- The model architecture follows the compact encoder/decoder U-Net shown in the report (64/128 channels and a skip connection).
- The training script is a runnable reconstruction because the report does not include a complete original training script or dataset loader.
- The dataset must be properly paired and annotated. Training quality depends on data quality and hardware.
- The application is for research/education only. Predictions are not clinically validated and must not be used for diagnosis.
