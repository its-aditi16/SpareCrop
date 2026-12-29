"""Follow-up to Milestone 2: does the drift margin earn its cost once spray really drifts?

Planned after the main validation results were seen, so report it as a follow-up and not as the
main result. The rules were fixed before running:
- each sprayed cell also puts a share of its dose on the 8 cells touching it (DRIFTS, assumed values)
- a crop is lost if it receives crop_hit of a full dose; drift never counts as treating a weed
- both methods try the same fine steps, chosen on calibration images for each drift level
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_labels, load_split, perfect_probabilities  # noqa: E402
from sparecrop.evaluate import best_limit, curve, digest, read_images  # noqa: E402
from sparecrop.plots import draw_drift  # noqa: E402

DRIFTS = (0.0, 0.05, 0.10, 0.20)
FINE_LIMITS = np.arange(256) / 255  # every value an 8-bit probability can take
METHODS = {"SpareCrop": 1, "SpareCrop without drift margin": 0}


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    split = load_split(ROOT / "results" / "split.json")
    weed_min, hits, target = config["decide"]["weed_min"], config["score"], config["max_crops_lost"]
    calibration, _ = read_images(config, "train", split["calibration"])
    validation, _ = read_images(config, "val", split["validation"])

    rows = []
    for drift in DRIFTS:
        choices = [("Naive", 0, 1.0)]
        for method, margin in METHODS.items():
            choices.append((method, margin, best_limit(
                curve(calibration, margin, weed_min, FINE_LIMITS, **hits, drift=drift), target)))
        for method, margin, limit in choices:
            row = {"drift %": 100 * drift, "method": method}
            if limit is not None:  # None: no limit met the target on calibration images
                for part, digests in (("calibration", calibration), ("validation", validation)):
                    point = curve(digests, margin, weed_min, np.array([limit]), **hits, drift=drift)[0]
                    row["crop_limit"] = point.pop("crop_limit")
                    row |= {f"{part}: {k}": v for k, v in point.items()}
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "followup_drift.csv", index=False, float_format="%.3f")
    draw_drift(table, target, ROOT / "results" / "followup_drift.png")
    print(table.round(2).to_string(index=False))

    perfect = []
    for name in split["validation"]:
        semantics, instances = load_labels(config["data_root"], "val", name)
        perfect.append(digest(*perfect_probabilities(semantics), semantics, instances, config["decide"]["cell"]))
    limit = np.array([config["decide"]["crop_limit"]])
    ceiling = pd.DataFrame([{"method": m, **curve(perfect, g, weed_min, limit, **hits)[0]} for m, g in METHODS.items()])
    ceiling.to_csv(ROOT / "results" / "perfect_model.csv", index=False, float_format="%.3f")
    print("with perfect labels, validation images, no drift:\n", ceiling.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
