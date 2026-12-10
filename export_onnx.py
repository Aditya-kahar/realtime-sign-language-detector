"""Optional helper to export models/best.pt -> models/best.onnx for faster CPU inference."""

from pathlib import Path

import torch

from app.model import IMG_SIZE, load_pytorch_model


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    pt_path = base_dir / "models" / "best.pt"
    onnx_path = base_dir / "models" / "best.onnx"

    if not pt_path.exists():
        raise FileNotFoundError(
            f"Could not find {pt_path}. Place your trained best.pt inside models/ first."
        )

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
