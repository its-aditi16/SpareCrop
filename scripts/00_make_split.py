"""Write results/split.json: which images train the model and which choose the safety setting."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import CROP_LABELS, group_of, load_config, load_labels, make_split  # noqa: E402


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    root = config["data_root"]
    crops = {}
    for path in sorted((root / "train" / "images").glob("*.png")):
        semantics, instances = load_labels(root, "train", path.name)
        crops[path.name] = set(np.unique(instances[np.isin(semantics, CROP_LABELS)]).tolist()) - {0}
    split = make_split(crops, **config["split"])
    split["validation"] = sorted(p.name for p in (root / "val" / "images").glob("*.png"))
    out = ROOT / "results" / "split.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(split, indent=1), encoding="utf-8")
    for part, names in split.items():
        print(part, len(names), dict(Counter(group_of(n) for n in names)))


if __name__ == "__main__":
    main()
