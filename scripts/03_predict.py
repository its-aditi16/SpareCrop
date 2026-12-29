"""Save crop and weed probabilities for the calibration and validation images as 8-bit files."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_photo, load_split  # noqa: E402
from sparecrop.model import predict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--model", type=Path, help="folder with the trained model")
    parser.add_argument("--out", type=Path, help="where the probabilities are saved")
    args = parser.parse_args()
    config = load_config(ROOT / "config.yaml")
    root, model_dir = args.data_root or config["data_root"], args.model or config["model_dir"]
    out = args.out or config["predictions_dir"]
    weights = model_dir / "model.safetensors"
    if not weights.exists():
        sys.exit(f"No trained model at {weights}. Run 02_train_segmentation.py first.")
    out.mkdir(parents=True, exist_ok=True)
    fingerprint, stamp = hashlib.sha256(weights.read_bytes()).hexdigest(), out / "model.sha256"
    if stamp.exists() and stamp.read_text() != fingerprint:
        sys.exit(f"{out} holds predictions from another model. Move or delete that folder first.")
    stamp.write_text(fingerprint)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(device).eval()
    split = load_split(ROOT / "results" / "split.json")
    jobs = [("train", n) for n in split["calibration"]] + [("val", n) for n in split["validation"]]
    for i, (folder, name) in enumerate(jobs, 1):
        path = out / folder / f"{Path(name).stem}.npz"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            p = np.round(predict(model, load_photo(root, folder, name), device) * 255).astype(np.uint8)
            partial = path.with_suffix(".tmp.npz")
            np.savez_compressed(partial, crop=p[1], weed=p[2])
            partial.replace(path)
        if i % 50 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
