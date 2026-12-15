# Real-Time Sign Language Detection (A–Z)

Real-time sign language alphabet detector built around your fine-tuned PyTorch **EfficientNet-B0** model (`224×224` RGB cropped hand images, classes `A–Z`), **FastAPI WebSockets**, and **MediaPipe Hands** in the browser.

## Model & Preprocessing

- **Backbone:** `torchvision.models.efficientnet_b0` with `classifier[1]` replaced by `nn.Linear(1280, 26)` (classes `a–z`).
- **Input Size:** `224×224` RGB (`BILINEAR` resize, scaled to `[0, 1]`).
- **Normalization:** `MEAN = [0.5063, 0.3159, 0.3034]`, `STD = [0.1986, 0.2251, 0.2047]`.
- **Weights Lookup Order (`models/`):** `best_eff.onnx` → `best_eff.pt` → `best.onnx` → `best.pt`.
  > If you previously ran the older custom CNN model, delete any old `models/best.pt` or `models/best.onnx` before placing `best_eff.pt`.

## Project Structure

```text
sign-language-detector/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI server, static hosting, /api/health, /api/predict-image, /ws/predict
│   ├── model.py         # EfficientNet-B0 architecture, preprocessing, PyTorch & ONNX Runtime loader
│   └── smoothing.py     # Sliding-window majority vote & hold-to-type debouncer
├── models/
│   └── .gitkeep         # Put your trained best_eff.pt (or best.pt) here
├── static/
│   ├── index.html       # Webcam UI, 224x224 crop preview, sentence builder & sliders
│   ├── style.css        # Responsive dark UI
│   └── app.js           # MediaPipe Hands ROI cropper, WebSocket client & Web Speech TTS
├── export_onnx.py       # Optional: export models/best_eff.pt -> models/best_eff.onnx for faster CPU inference
├── requirements.txt
└── README.md
```

## Setup & Run (Windows / PowerShell)

1. **Copy your trained EfficientNet-B0 weights** (`best_eff.pt` saved from `CNN_workflow_1.ipynb`) into:
   ```text
   models/best_eff.pt
   ```

2. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **(Optional, recommended for CPU inference) Export to ONNX:**
   ```powershell
   python export_onnx.py
   ```
   This reads `models/best_eff.pt` (or `models/best.pt`) and generates `models/best_eff.onnx` (or `models/best.onnx`). When an ONNX model exists, the server automatically uses **ONNX Runtime** (`CPUExecutionProvider`) instead of PyTorch for lower inference latency.

4. **Start the FastAPI server:**
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

5. **Open in your browser:**
   Visit `http://127.0.0.1:8000` and click **Start Camera** (or use **Test Image** to verify single images from your dataset).

## Tips for Best Live Accuracy
- **Mirror Model Crop toggle:** Your training pipeline did not include `RandomHorizontalFlip`. If your webcam signs appear horizontally flipped compared to your training dataset, toggle **Mirror Model Crop** on/off and watch the **Model Input (224×224)** preview.
- **Crop Padding slider:** Adjusts how tight the square MediaPipe crop is around your hand (default `55%`). Match how tightly cropped your training photos were.
- **Hold Frames & Confidence Min:** Prevent flickering and control how long you hold a sign steady before it appends to the text box (defaults: `8` frames, `75%` confidence).
- **Center Box Fallback:** If MediaPipe Hands cannot load offline, enable **Center Box Fallback** to crop the center square of the frame instead.
