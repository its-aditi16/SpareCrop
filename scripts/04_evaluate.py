"""Choose the safety setting on calibration images, then measure it on validation images.

Writes every Milestone 2 table and figure to results/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_labels, load_photo, load_split  # noqa: E402
from sparecrop.decide import SPRAY, decide, summary  # noqa: E402
from sparecrop.evaluate import best_limit, count, curve, iou, load_probabilities, read_images, spray_cells  # noqa: E402
from sparecrop.plots import draw_lost_crop, draw_tradeoff  # noqa: E402

RESULTS = ROOT / "results"


def measure(digests: list, method: str, limit: float | None, margin: int, weed_min: float, hits: dict) -> dict:
    """The four farmer's numbers for one method."""
    rows = []
    for d in digests:
        if method == "Blanket":
            sprayed = np.ones_like(d.weed_share, bool)
            unsure = ~sprayed
        else:
            sprayed, unsure = spray_cells(d, limit, margin, weed_min)
        rows.append(count(d, sprayed, unsure, **hits))
    return {"method": method, "crop_limit": limit, **summary(rows),
            "crops": sum(r["crops"] for r in rows), "weeds": sum(r["weeds"] for r in rows)}


def sensitivity(calibration: list, validation: list, base: dict) -> pd.DataFrame:
    """Change one assumption at a time, choose the limit again on calibration images, and measure."""
    changes = [("as configured", {})]
    for key, values in (("crop_hit", (0.05, 0.10, 0.20)), ("weed_hit", (0.30, 0.50, 0.70)),
                        ("weed_min", (0.02, 0.05, 0.10)), ("max_crops_lost", (0.5, 1.0, 2.0))):
        changes += [(f"{key} = {v}", {key: v}) for v in values if v != base[key]]
    rows = []
    for name, change in changes:
        s = {**base, **change}
        hits = {k: s[k] for k in ("crop_hit", "weed_hit")}
        limit = best_limit(curve(calibration, s["margin"], s["weed_min"], **hits), s["max_crops_lost"])
        row = {"assumption": name, "crop_limit": limit}
        if limit is not None:
            row = {"assumption": name, **measure(validation, "SpareCrop", limit, s["margin"], s["weed_min"], hits)}
            row.pop("method")
        rows.append(row)
    return pd.DataFrame(rows)


def save_lost_crops(config: dict, names: list[str], digests: list, limit: float) -> int:
    """List every crop that SpareCrop lost, and draw ten picked at random."""
    lost = []
    for name, d in zip(names, digests):
        sprayed, _ = spray_cells(d, limit, config["decide"]["margin"], config["decide"]["weed_min"])
        covered = d.share["crop"] @ sprayed.ravel()
        lost += [{"image": name, "crop": int(i), "sprayed %": round(100 * c, 1)}
                 for i, c in zip(d.ids["crop"], covered) if c >= config["score"]["crop_hit"] - 1e-9]
    pd.DataFrame(lost, columns=["image", "crop", "sprayed %"]).to_csv(RESULTS / "lost_crops.csv", index=False)
    folder = RESULTS / "lost_crops"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    picked = np.random.default_rng(0).permutation(len(lost))[:10]
    for n, k in enumerate(picked, 1):
        row = lost[k]
        p_crop, p_weed = load_probabilities(config["predictions_dir"] / "val", row["image"])
        semantics, instances = load_labels(config["data_root"], "val", row["image"])
        action = decide(p_crop, p_weed, **{**config["decide"], "crop_limit": limit})
        plant = np.isin(semantics, (1, 3)) & (instances == row["crop"])
        draw_lost_crop(load_photo(config["data_root"], "val", row["image"]), semantics, plant, p_crop, p_weed,
                       action == SPRAY, config["decide"]["cell"], f"{n}. {row['image']}, crop {row['crop']}: "
                       f"{row['sprayed %']}% sprayed", folder / f"{n:02d}.png")
    return len(lost)


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    split = load_split(RESULTS / "split.json")
    rule, hits, target = config["decide"], config["score"], config["max_crops_lost"]

    # Step 1: choose the settings. Only calibration images are read here.
    calibration, _ = read_images(config, "train", split["calibration"])
    limits, chosen = {}, {}
    for method, margin in (("SpareCrop without drift margin", 0), ("SpareCrop", rule["margin"])):
        points = curve(calibration, margin, rule["weed_min"], **hits)
        limits[method] = best_limit(points, target)
        chosen[method] = next((p for p in points if p["crop_limit"] == limits[method]), None)
    (RESULTS / "chosen_setting.json").write_text(
        json.dumps({"target: crops lost %": target, "calibration images": len(calibration), "chosen": chosen}, indent=2),
        encoding="utf-8")
    print("chosen on calibration images:", json.dumps(chosen, indent=2))
    if None in limits.values():
        sys.exit("No crop limit meets the safety target. Improve the model; do not loosen the target.")

    # Step 2: measure once on validation images with those settings.
    names = split["validation"]
    validation, pixels = read_images(config, "val", names)
    methods = [("Blanket", None, 0), ("Naive", 1.0, 0),
               ("SpareCrop without drift margin", limits["SpareCrop without drift margin"], 0),
               ("SpareCrop", limits["SpareCrop"], rule["margin"])]
    main_table = pd.DataFrame([measure(validation, m, x, g, rule["weed_min"], hits) for m, x, g in methods])
    main_table.to_csv(RESULTS / "main.csv", index=False, float_format="%.2f")

    dates = sorted({n[:5] for n in names})
    by_date = []
    for date in dates:
        part = [d for n, d in zip(names, validation) if n.startswith(date)]
        by_date += [{"date": date, "images": len(part), **measure(part, m, x, g, rule["weed_min"], hits)}
                    for m, x, g in methods]
    pd.DataFrame(by_date).to_csv(RESULTS / "by_date.csv", index=False, float_format="%.2f")
    pd.DataFrame([{"date": "all", **iou(sum(pixels.values()))}, *({"date": d, **iou(pixels[d])} for d in dates)]
                 ).to_csv(RESULTS / "iou.csv", index=False, float_format="%.2f")

    curves = {"SpareCrop": curve(validation, rule["margin"], rule["weed_min"], **hits),
              "SpareCrop without drift margin": curve(validation, 0, rule["weed_min"], **hits)}
    pd.concat([pd.DataFrame(c).assign(method=m) for m, c in curves.items()]).to_csv(
        RESULTS / "tradeoff.csv", index=False, float_format="%.3f")
    draw_tradeoff(curves, limits, target, len(names), RESULTS / "tradeoff.png")

    base = {**{k: rule[k] for k in ("margin", "weed_min")}, **hits, "max_crops_lost": target}
    sensitivity(calibration, validation, base).to_csv(RESULTS / "sensitivity.csv", index=False, float_format="%.2f")
    lost = save_lost_crops(config, names, validation, limits["SpareCrop"])

    print(main_table.round(2).to_string(index=False))
    print(pd.read_csv(RESULTS / "iou.csv").to_string(index=False))
    print(lost, "crops lost by SpareCrop, listed in results/lost_crops.csv")


if __name__ == "__main__":
    main()
