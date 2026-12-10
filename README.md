# Real-Time Sign Language Detection (A–Z)

Real-time sign language alphabet detector built around your trained PyTorch `MyModel` CNN (`224×224` RGB cropped hand images, classes `A–Z`), **FastAPI WebSockets**, and **MediaPipe Hands** in the browser.

## Project Structure

```text
sign-language-detector/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI server, static hosting, /api/health, /ws/predict
│   ├── model.py         # Exact MyModel CNN, preprocessing, PyTorch & ONNX Runtime loader
│   └── smoothing.py     # Sliding-window majority vote & hold-to-type debouncer
├── models/
│   └── .gitkeep         # Put your trained best.pt here
├── static/
│   ├── index.html       # Webcam UI, 224x224 crop preview, sentence builder & sliders
│   ├── style.css        # Responsive dark UI
│   └── app.js           # MediaPipe Hands ROI cropper, WebSocket client & Web Speech TTS
├── export_onnx.py       # Optional: export models/best.pt -> models/best.onnx for faster CPU inference
├── requirements.txt
└── README.md
```

## Setup & Run (Windows / PowerShell)

1. **Copy your trained weights** (`best.pt` saved from your notebook) into:
   ```text
   models/best.pt
   ```

2. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **(Optional, recommended for Intel i5 12th Gen CPU) Export to ONNX:**
   ```powershell
   python export_onnx.py
   ```
   When `models/best.onnx` exists, the server automatically uses **ONNX Runtime** (`CPUExecutionProvider`) instead of PyTorch for noticeably lower inference latency.

4. **Start the FastAPI server:**
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

5. **Open in your browser:**
   Visit `http://127.0.0.1:8000` and click **Start Camera**.

## Tips for Best Live Accuracy
- **Mirror CNN Crop toggle:** Your training pipeline did not include `RandomHorizontalFlip`. If your webcam signs appear horizontally flipped compared to your training dataset, toggle **Mirror CNN Crop** on/off and watch the **CNN Input (224×224)** preview.
- **Crop Padding slider:** Adjusts how tight the square MediaPipe crop is around your hand (default `22%`). Match how tightly cropped your training photos were.
- **Hold Frames & Confidence Min:** Prevent flickering and control how long you hold a sign steady before it appends to the text box.



.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
