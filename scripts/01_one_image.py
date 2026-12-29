"""Milestone 1: draw the spray map for one image, using the true labels as a perfect model.

Usage: python scripts/01_one_image.py IMAGE_NAME.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_sample, perfect_probabilities  # noqa: E402
from sparecrop.decide import decide, score, summary  # noqa: E402
from sparecrop.plots import draw_spray_map  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="image file name")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    args = parser.parse_args()

    config = load_config(ROOT / "config.yaml")
    photo, semantics, instances = load_sample(config["data_root"], args.split, args.name)
    p_crop, p_weed = perfect_probabilities(semantics)
    action = decide(p_crop, p_weed, **config["decide"])
    counts = score(action, semantics, instances, cell=config["decide"]["cell"], **config["score"])
    result = {"image": f"{args.split}/{args.name}", "model": "true labels (perfect model)",
              "settings": {**config["decide"], **config["score"]}, "counts": counts, "summary": summary([counts])}

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    draw_spray_map(photo, semantics, action, config["decide"]["cell"],
                   "Spray map from true labels (a perfect model)", out / "one_image.png")
    (out / "one_image.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
