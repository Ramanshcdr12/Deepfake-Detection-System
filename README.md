---
title: Deepfake Forensic Analysis Platform
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Deepfake Forensic Analysis Platform

An AI-powered deepfake detection and forensic localization system using CNN classification plus a Convolutional Autoencoder for reconstruction-based anomaly maps.

## Key Features

- CNN-based Real/Fake prediction with tuned fake-positive thresholding.
- Convolutional Autoencoder trained on real facial images.
- Reconstruction error maps for pixel-level anomaly localization.
- Circled suspicious regions with red/yellow severity coding.
- Interactive hover inspector with patch-level real/fake probability, reconstruction error, and confidence.
- Professional forensic UI with upload preview, reconstruction panels, overlays, and confidence metrics.
- Video scoring remains supported through sampled frame classification.

## Project Structure

```text
Deepfake_Detection_System/
  app/
    api_server.py              # Python API for React frontend
    inference_service.py       # CNN + autoencoder forensic inference
    main.py                    # Legacy Streamlit UI
  data/
    dataset.py                 # Classification dataset
    preprocess.py              # MTCNN face detection/alignment helpers
    audit_dataset.py           # Dataset audit utility
  frontend/
    src/                       # Vite React forensic interface
  models/
    autoencoder.py             # Convolutional Autoencoder + optional VAE
    cnn_model.py               # EfficientNet classifier
    weights/
      best_model_fake_recall.pth
      autoencoder_real_faces.pth
  utils/
    anomaly_localization.py    # Reconstruction error maps, masks, regions
    grad_cam.py                # Classifier Grad-CAM support
  train.py                     # CNN classifier training
  train_autoencoder.py         # Real-face autoencoder training
  requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install frontend dependencies if needed:

```bash
cd frontend
npm install
```

## Train the Autoencoder

The autoencoder should be trained only on real/authentic facial images so manipulated regions reconstruct poorly and appear in the residual map.

```bash
python train_autoencoder.py --data_dir data/Dataset --epochs 12 --batch_size 16 --use_ssim
```

Output:

```text
models/weights/autoencoder_real_faces.pth
models/weights/autoencoder_real_faces.json
```

If the weights file is missing, the app uses a deterministic smoothing reconstruction fallback for demos. Train the autoencoder for best localization quality.

## Run the Platform

Start the backend API:

```bash
python app/api_server.py
```

Start the React forensic UI:

```bash
cd frontend
npm run dev
```

Open the Vite URL, usually:

```text
http://127.0.0.1:5173
```

## Forensic Inference Pipeline

1. User uploads an image.
2. MTCNN detects and aligns the dominant face.
3. CNN classifier predicts fake probability.
4. Convolutional Autoencoder reconstructs the face.
5. The system computes pixel-level reconstruction residuals.
6. Residuals are normalized, smoothed, thresholded, and morphologically filtered.
7. Stable contours become suspicious regions.
8. The frontend displays original, reconstruction, error map, overlay, circled regions, and interactive hover analysis.

## Notes

- Red contours indicate high reconstruction anomaly evidence.
- Yellow contours indicate moderate reconstruction anomaly evidence.
- Heatmaps and hover values are derived from reconstruction error, not random visualization.
- Grad-CAM remains available as secondary classifier explainability.
