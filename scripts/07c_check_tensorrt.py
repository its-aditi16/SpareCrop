"""Check that TensorRT FP16 gives the same spray decisions and crop losses as PyTorch on validation photos.

Uses the crop limit chosen in Milestone 2, unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_split  # noqa: E402
from sparecrop.decide import summary  # noqa: E402
from sparecrop.evaluate import count, read_images, spray_cells  # noqa: E402


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    limit = json.loads((ROOT / "results" / "chosen_setting.json").read_text())["chosen"]["SpareCrop"]["crop_limit"]
    rule, names = config["decide"], load_split(ROOT / "results" / "split.json")["validation"]
    folders = {"PyTorch FP32": config["predictions_dir"], "TensorRT FP16": config["predictions_dir"].with_name("tensorrt_fp16")}
    rows, actions = [], []
    for name, folder in folders.items():
        digests, _ = read_images({**config, "predictions_dir": folder}, "val", names)
        cells = [spray_cells(d, limit, rule["margin"], rule["weed_min"]) for d in digests]
        counts = [count(d, *c, **config["score"]) for d, c in zip(digests, cells)]
        rows.append({"model": name, "crop_limit": limit, "crops_hit": sum(c["crops_hit"] for c in counts), **summary(counts)})
        actions.append(np.array(cells))
    changed = (actions[0] != actions[1]).any(axis=1)
    table = pd.DataFrame(rows)
    table["cells with another decision"] = [0, int(changed.sum())]
    table["cells"] = changed.size
    table.to_csv(ROOT / "results" / "tensorrt_check.csv", index=False, float_format="%.3f")
    speed = json.loads((folders["TensorRT FP16"] / "speed.json").read_text())
    (ROOT / "results" / "speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    print(table.round(3).to_string(index=False))
    print(json.dumps(speed, indent=2))


if __name__ == "__main__":
    main()
