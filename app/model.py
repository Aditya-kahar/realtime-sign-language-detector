from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision.ops import Conv2dNormActivation

# Exact class mapping from training notebook (sorted folder names: a-z)
CLASSES: list[str] = [
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
]

# Exact image size and dataset normalization stats from training notebook
IMG_SIZE: tuple[int, int] = (224, 224)
MEAN = np.array([0.5063, 0.3159, 0.3034], dtype=np.float32)
STD = np.array([0.1986, 0.2251, 0.2047], dtype=np.float32)


class MyModel(nn.Module):
    """Exact CNN architecture defined in the training notebook."""

    def __init__(self) -> None:
        super().__init__()
        self._model = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.LazyConv2d(out_channels=64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.LazyConv2d(out_channels=128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            Conv2dNormActivation(in_channels=128, out_channels=256, kernel_size=3),

            Conv2dNormActivation(in_channels=256, out_channels=256, kernel_size=3),
            nn.MaxPool2d(kernel_size=2),

            Conv2dNormActivation(in_channels=256, out_channels=512, kernel_size=3),
            nn.MaxPool2d(kernel_size=2),

            nn.AdaptiveAvgPool2d(output_size=(3, 3)),
            nn.Flatten(),
            nn.Linear(512 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 26),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._model(x)


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes and apply exact training normalization as NCHW float32."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0

    normalized = (arr - MEAN) / STD
    # HWC -> NCHW
    return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def load_pytorch_model(weights_path: Path) -> MyModel:
    """Instantiate MyModel, materialize LazyConv2d layers, and load best.pt weights."""
    model = MyModel()
    # Materialize LazyConv2d parameters before loading state_dict
    with torch.no_grad():
        model(torch.zeros(1, 3, IMG_SIZE[0], IMG_SIZE[1]))

    try:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location="cpu")

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    model.eval()
    return model


class SignLanguagePredictor:
    """Unified inference wrapper preferring ONNX Runtime when available, else PyTorch CPU."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.backend: str = "none"
        self.pt_model: MyModel | None = None
        self.ort_session: Any = None
        self.ort_input_name: str | None = None
        self.load_error: str | None = None

        self._load()

    def _load(self) -> None:
        onnx_path = self.models_dir / "best.onnx"
        pt_path = self.models_dir / "best.pt"

        if onnx_path.exists():
            try:
                import onnxruntime as ort

                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.ort_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                self.ort_input_name = self.ort_session.get_inputs()[0].name
                self.backend = "onnx"
                return
            except Exception as exc:
                self.load_error = f"ONNX load failed ({exc}); trying PyTorch weights."

        if pt_path.exists():
            try:
                self.pt_model = load_pytorch_model(pt_path)
                self.backend = "pytorch"
                self.load_error = None
                return
            except Exception as exc:
                self.load_error = f"Failed to load {pt_path.name}: {exc}"
                return

        self.load_error = (
            f"No model weights found in '{self.models_dir}'. "
            "Place your trained 'best.pt' file in the models/ directory and restart the server."
        )

    @property
    def is_ready(self) -> bool:
        return self.backend in ("onnx", "pytorch")

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        input_tensor = preprocess_image_bytes(image_bytes)

        if self.backend == "onnx" and self.ort_session is not None and self.ort_input_name:
            outputs = self.ort_session.run(None, {self.ort_input_name: input_tensor})
            logits = outputs[0][0]
        elif self.pt_model is not None:
            with torch.inference_mode():
                tensor = torch.from_numpy(input_tensor)
                logits = self.pt_model(tensor).squeeze(0).numpy()
        else:
            raise RuntimeError("No inference backend initialized.")

        probs = _softmax(logits)
        top_indices = np.argsort(probs)[::-1][:3]
        top3 = [
            {"label": CLASSES[idx].upper(), "confidence": float(probs[idx])}
            for idx in top_indices
        ]

        return {
            "label": top3[0]["label"],
            "confidence": top3[0]["confidence"],
            "top3": top3,
            "backend": self.backend,
        }
