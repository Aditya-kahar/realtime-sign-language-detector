# Real-Time Sign Language Detection (A–Z)

A real-time sign language alphabet (`A–Z`) recognition web application powered by a fine-tuned **EfficientNet-B0** PyTorch model, **FastAPI WebSockets**, **MediaPipe HandLandmarker**, and optional **ONNX Runtime** CPU acceleration.

---

## Features

- **In-Browser Hand Tracking & ROI Cropping**: Uses `@mediapipe/tasks-vision` (`HandLandmarker`, up to 2 hands) to detect hand landmarks, render a live skeleton overlay, and extract a padded square `224×224` crop sent to the model. Includes a **Center Box Fallback** mode for offline use.
- **Low-Latency WebSocket Inference**: Streams cropped JPEG frames over `/ws/predict` with configurable target FPS (`5–20 FPS`).
- **Temporal Smoothing & Hold-to-Type**: `PredictionSmoother` applies sliding-window majority voting (`window_size=8`) and dwell-frame debouncing so steady signs append reliably to the text box, automatically resetting when the hand leaves the frame.
- **Automatic ONNX Runtime Acceleration**: Prefers `models/best_eff.onnx` (then `models/best.onnx`) with `CPUExecutionProvider` for faster CPU inference, falling back automatically to PyTorch weights (`models/best_eff.pt`, then `models/best.pt`).
- **Sentence Builder & Speech Output**: Edit detected text (`Space`, `Backspace`, `Clear`, `Copy`) and read it aloud using the browser's Web Speech API (`Speak`).
- **Single-Image Testing**: Upload an image directly via **Test Image** (`POST /api/predict-image`) to verify predictions without a webcam.

---

## Tech Stack

- **Model & Training**: PyTorch, Torchvision (`EfficientNet-B0` transfer learning + custom CNN baseline), NumPy, Pillow, scikit-learn
- **Inference Optimization**: ONNX, ONNX Runtime (optional)
- **Backend**: FastAPI, Uvicorn (WebSockets + REST)
- **Frontend**: Vanilla HTML/CSS/JavaScript, MediaPipe Tasks Vision (`0.10.14` via CDN), Web Speech API

---

## Project Structure

```text
sign language project/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI server, static hosting, REST & WebSocket endpoints
│   ├── model.py             # EfficientNet-B0 loader, preprocessing, ONNX/PyTorch predictor
│   └── smoothing.py         # Sliding-window majority vote & hold-to-type debouncer
├── models/
│   ├── .gitkeep
│   └── best_eff.pt          # Fine-tuned EfficientNet-B0 PyTorch weights (add best_eff.onnx via export_onnx.py)
├── sign language data/      # Dataset: 12,637 .jpg images across 26 classes (a–z)
├── static/
│   ├── index.html           # Webcam UI, 224×224 crop preview, sentence builder & sliders
│   ├── style.css            # Responsive dark UI styling
│   └── app.js               # MediaPipe HandLandmarker cropper, WebSocket client & TTS
├── CNN_workflow_1.ipynb     # Training notebook (custom CNN baseline + EfficientNet-B0 fine-tuning)
├── best_eff.pt              # Duplicate copy of models/best_eff.pt (unused by the server)
├── export_onnx.py           # Exports models/best_eff.pt (or best.pt) -> .onnx (opset 17)
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Dataset, Model & Training Summary

All experiments are recorded in [CNN_workflow_1.ipynb](CNN_workflow_1.ipynb) (originally run on Google Colab with CUDA):

- **Dataset** (`sign language data/`): **12,637** `.jpg` images across **26 classes** (`a–z`; 486 images per class, 487 for `j`).
- **Split**: Stratified 80/20 train/validation (`10,109` train / `2,528` validation, `random_state=42`).
- **Preprocessing & Normalization**: Resize to `224×224`, `mean = [0.5063, 0.3159, 0.3034]`, `std = [0.1986, 0.2251, 0.2047]`.
- **Training Augmentations**: `RandomResizedCrop(scale=(0.8, 1.0))`, `RandomRotation(10)`, `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)`, `RandomErasing(p=0.15)` (no horizontal flips).
- **Training Config**: `Adam` (`lr = 1e-4`), cross-entropy loss, batch size `32`, configured for `15` epochs.

### Model Results

| Model | Details | Parameters | Best Val Accuracy | Val Loss | Output Weights |
| --- | --- | --- | --- | --- | --- |
| **Custom CNN (`MyModel`)** | Baseline: 7 conv blocks, `AdaptiveAvgPool2d((3, 3))`, `Linear(4608, 256)`, `Dropout(0.4)`, `Linear(256, 26)` (15 epochs) | 3,357,562 trainable | 96.80% (Epoch 15) | 0.1238 | `best.pt` |
| **EfficientNet-B0** *(deployed)* | Transfer learning (`weights="DEFAULT"`), `features[:6]` frozen, `classifier[1]` replaced with `Linear(1280, 26)` (stopped at Epoch 5 via `KeyboardInterrupt`) | 4,040,854 total / 3,189,046 trainable | **99.13%** (Epoch 4) | 0.0420 | `models/best_eff.pt` |

> **Note:** The app exclusively loads `EfficientNet-B0` checkpoints (`models/best_eff.onnx` / `models/best_eff.pt`, falling back to `best.onnx` / `best.pt`). `MyModel` weights are not compatible with `app/model.py`. The notebook also loads `mobilenet_v3_small` as an unused check without training it.

---

## Getting Started

### 1. Prerequisites

- Python 3.10+
- A webcam (or static test images)
- Internet access on first load for MediaPipe WASM/model CDN (or enable **Center Box Fallback** offline)
- Trained `EfficientNet-B0` weights at `models/best_eff.pt` (already present in this repo)

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> `onnx` and `onnxruntime` are included in `requirements.txt` for optional faster CPU inference.

### 3. Verify Trained Weights

Ensure your trained `EfficientNet-B0` checkpoint is located at:

```text
models/best_eff.pt
```

### 4. (Optional) Export to ONNX for Faster CPU Inference

```bash
python export_onnx.py
```

This finds `models/best_eff.pt` (or `models/best.pt`) and exports it to `models/best_eff.onnx` (or `models/best.onnx`) using ONNX opset `17`. When present, the server automatically prioritizes **ONNX Runtime** (`CPUExecutionProvider`) over PyTorch.

### 5. Run the Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Or on Windows PowerShell using the virtual environment directly:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser and click **Start Camera**.

---

## Pipeline Controls & Accuracy Tips

- **Mirror Display / Mirror Model Crop**: Toggle **Mirror Display** for natural selfie previewing. Because training did not include horizontal flips, toggle **Mirror Model Crop** if your hand orientation appears flipped relative to your training data and verify using the **Model Input (224×224)** preview.
- **Crop Padding (`15%–100%`, default `55%`)**: Adjusts padding around the MediaPipe hand bounding box to match how tightly framed your training images are.
- **Confidence Min (`50%–95%`, default `75%`)**: Minimum confidence required for a frame prediction to count toward smoothing.
- **Hold Frames (`3–20`, default `8`)**: Number of consecutive smoothed frames required before committing a letter to the text box.
- **Target FPS (`5–20`, default `12`)**: Maximum frame rate streamed over the WebSocket.
- **Center Box Fallback**: Uses a fixed centered square bounding box if MediaPipe cannot be loaded from the CDN.

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Serves the web interface (`static/index.html`) |
| `/api/health` | `GET` | Returns `ready`, active `backend` (`onnx`, `pytorch`, or `none`), `model` (`EfficientNet-B0`), `weights` filename, `error`, and `classes` (`A–Z`) |
| `/api/predict-image` | `POST` | Runs single-image inference on raw image bytes and returns top-3 predictions, confidence, and latency |
| `/ws/predict` | `WS` | Accepts binary JPEG frames for live prediction and JSON control messages (`config` with `confidence_threshold`, `dwell_frames`, `window_size`; `no_hand`; `reset`) |

