import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.tamper_unet import TamperUNet


def _find_checkpoint() -> Path | None:
    candidates = [
        Path("checkpoints/tamper_ela4_best.pt"),
        Path("checkpoints/tamper_aug_best.pt"),
        Path("checkpoints/tamper_best.pt"),
        Path("models/tamper_unet.pt"),
    ]
    for p in candidates:
        if p.exists():
            return p
    for folder in [Path("checkpoints"), Path("models")]:
        if folder.exists():
            pts = sorted(folder.glob("*tamper*.pt"))
            if pts:
                return pts[0]
    return None


def export_and_benchmark(
    onnx_path: Path = Path("models/tamper_unet.onnx"),
    report_path: Path = Path("reports/onnx_benchmark.json"),
    n_runs: int = 20,
) -> dict:
    device = torch.device("cpu")
    ckpt_path = _find_checkpoint()
    state = torch.load(ckpt_path, map_location=device) if ckpt_path else None
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    # Auto-detect 3-channel RGB vs 4-channel RGB+ELA from checkpoint weights
    in_channels = 3
    if isinstance(state, dict):
        for k, v in state.items():
            if hasattr(v, "ndim") and v.ndim == 4 and v.shape[1] in (3, 4):
                in_channels = int(v.shape[1])
                break

    model = TamperUNet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=in_channels,
    ).to(device)

    if isinstance(state, dict):
        model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, in_channels, 256, 256, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )

    with torch.no_grad():
        pt_out = torch.sigmoid(model(dummy)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(["logits"], {"image": dummy.numpy()})[0]
    ort_out = 1.0 / (1.0 + np.exp(-ort_logits))

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_abs_diff < 1e-4, f"ONNX parity mismatch: {max_abs_diff}"

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(dummy)
    for _ in range(3):
        _ = sess.run(["logits"], {"image": dummy.numpy()})

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy)
    pt_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    t1 = time.perf_counter()
    for _ in range(n_runs):
        _ = sess.run(["logits"], {"image": dummy.numpy()})
    ort_ms = ((time.perf_counter() - t1) / n_runs) * 1000.0

    speedup = round(pt_ms / max(ort_ms, 1e-6), 2)
    result = {
        "checkpoint": str(ckpt_path) if ckpt_path else "uninitialized",
        "in_channels": in_channels,
        "onnx_model": str(onnx_path),
        "max_abs_diff": round(max_abs_diff, 8),
        "outputs_match": max_abs_diff < 1e-4,
        "pytorch_cpu_ms": round(pt_ms, 2),
        "onnx_cpu_ms": round(ort_ms, 2),
        "speedup_x": speedup,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    export_and_benchmark()