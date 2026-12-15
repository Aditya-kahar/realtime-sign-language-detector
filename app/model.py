from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

# Exact class mapping from training notebook (sorted folder names: a-z)
CLASSES: list[str] = [
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
]

# Exact image size and dataset normalization stats from training notebook
IMG_SIZE: tuple[int, int] = (224, 224)
MEAN = np.array([0.5063, 0.3159, 0.3034], dtype=np.float32)
STD = np.array([0.1986, 0.2251, 0.2047], dtype=np.float32)

WEIGHT_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("best_eff.onnx", "best_eff.pt"),
    ("best.onnx", "best.pt"),
)


def build_efficientnet_b0(num_classes: int = len(CLASSES)) -> nn.Module:
    """Build the fine-tuned EfficientNet-B0 architecture defined in the training notebook."""
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features=in_features, out_features=num_classes, bias=True)
    return model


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


def load_pytorch_model(weights_path: Path) -> nn.Module:
    """Instantiate EfficientNet-B0 (26 classes) and load trained state_dict weights."""
    model = build_efficientnet_b0()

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
        self.weights_file: str | None = None
        self.pt_model: nn.Module | None = None
        self.ort_session: Any = None
        self.ort_input_name: str | None = None
        self.load_error: str | None = None

        self._load()

    def _load(self) -> None:
        for onnx_name, pt_name in WEIGHT_CANDIDATES:
            onnx_path = self.models_dir / onnx_name
            pt_path = self.models_dir / pt_name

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
                    self.weights_file = onnx_path.name
                    self.load_error = None
                    return
                except Exception as exc:
                    self.load_error = f"ONNX load failed ({exc}); trying PyTorch weights."

            if pt_path.exists():
                try:
                    self.pt_model = load_pytorch_model(pt_path)
                    self.backend = "pytorch"
                    self.weights_file = pt_path.name
                    self.load_error = None
                    return
                except Exception as exc:
                    self.load_error = f"Failed to load {pt_path.name}: {exc}"
                    return

        self.load_error = (
            f"No model weights found in '{self.models_dir}'. "
            "Place your trained 'best_eff.pt' (or 'best.pt') file in the models/ directory and restart the server."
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
