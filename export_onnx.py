"""Optional helper to export models/best_eff.pt (or best.pt) -> ONNX for faster CPU inference."""

from pathlib import Path

import torch

from app.model import IMG_SIZE, load_pytorch_model


def _find_pt_weights(models_dir: Path) -> Path:
    for filename in ("best_eff.pt", "best.pt"):
        candidate = models_dir / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find best_eff.pt or best.pt in {models_dir}. "
        "Place your trained weights inside models/ first."
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    pt_path = _find_pt_weights(models_dir)
    onnx_path = pt_path.with_suffix(".onnx")

    model = load_pytorch_model(pt_path)
    dummy_input = torch.randn(1, 3, IMG_SIZE[0], IMG_SIZE[1], dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    print(f"Exported ONNX model to {onnx_path}")


if __name__ == "__main__":
    main()
