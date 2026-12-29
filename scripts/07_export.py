"""Export the trained model to ONNX in full (FP32) and half (FP16) precision, and check both against PyTorch.

TensorRT 11 takes the precision from the ONNX file, so FP16 has to be exported here.

The ONNX model takes a normalised 1 x 3 x 1024 x 1024 photo and returns 1 x 3 x 1024 x 1024
probabilities of soil, crop and weed, so upsampling and softmax are part of the timed model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_photo, load_split  # noqa: E402
from sparecrop.decide import decide  # noqa: E402
from sparecrop.model import WithProbabilities, predict, to_tensor  # noqa: E402

SIZE = 1024
CHECKED = 20  # calibration photos compared, spread evenly over the three dates


def compare(config: dict, model: torch.nn.Module, path: Path, names: list[str], limit: float) -> dict:
    """Compare an ONNX file with full-precision PyTorch: probabilities, classes and spray decisions."""
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst, pixels, changed, cells = 0.0, 0, 0, 0
    for name in names:
        photo = load_photo(config["data_root"], "train", name)
        before = predict(model, photo, "cpu")
        after = session.run(None, {"photo": to_tensor(photo)[None].numpy()})[0][0]
        worst = max(worst, float(np.abs(before - after).max()))
        pixels += int((before.argmax(0) != after.argmax(0)).sum())
        a, b = (decide(p[1], p[2], **{**config["decide"], "crop_limit": limit}) for p in (before, after))
        changed, cells = changed + int((a != b).sum()), cells + a.size
    return {"largest probability difference": worst, "pixels with another class": pixels,
            "pixels": len(names) * SIZE * SIZE, "cells with another decision": changed, "cells": cells,
            "onnx size MB": round(path.stat().st_size / 1e6, 1)}


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    limit = json.loads((ROOT / "results" / "chosen_setting.json").read_text())["chosen"]["SpareCrop"]["crop_limit"]
    model = SegformerForSemanticSegmentation.from_pretrained(config["model_dir"]).eval()
    names = load_split(ROOT / "results" / "split.json")["calibration"]
    names = [names[i] for i in np.linspace(0, len(names) - 1, CHECKED).astype(int)]
    report = {"compared": f"{CHECKED} calibration photos, PyTorch FP32 against ONNX Runtime, both on CPU"}
    for precision in ("fp32", "fp16"):
        path = config["model_dir"] / f"segformer_b0_{precision}.onnx"
        copy = SegformerForSemanticSegmentation.from_pretrained(config["model_dir"]).eval()
        if precision == "fp16":
            copy = copy.half()
        torch.onnx.export(WithProbabilities(copy).eval(), (torch.zeros(1, 3, SIZE, SIZE),), str(path),
                          input_names=["photo"], output_names=["probabilities"], opset_version=18,
                          dynamo=True, external_data=False)
        report[precision] = compare(config, model, path, names, limit)
    (ROOT / "results" / "onnx_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
