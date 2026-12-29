"""Load PhenoBench images and their hand-made labels, and split them."""
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

CROP_LABELS = (1, 3)  # 3 = crop partly outside the image
WEED_LABELS = (2, 4)  # 4 = weed partly outside the image
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet, as in pretraining
TILES_PER_ROW = 21    # each photo is a tile of a larger drone picture, 512 pixels apart


def load_config(path: Path) -> dict:
    """Read config.yaml and expand "~" in the paths."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("data_root", "model_dir", "predictions_dir"):
        config[key] = Path(config[key]).expanduser()
    return config


def load_labels(root: Path, split: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (semantics, plant instances) for one labelled image."""
    folder = Path(root) / split
    semantics = np.array(Image.open(folder / "semantics" / name)).astype(int)
    instances = np.array(Image.open(folder / "plant_instances" / name)).astype(int)
    if semantics.shape != instances.shape:
        raise ValueError(f"{name}: label files have different sizes")
    return semantics, instances


def load_photo(root: Path, split: str, name: str) -> np.ndarray:
    """Return one photo as an H x W x 3 array."""
    return np.array(Image.open(Path(root) / split / "images" / name).convert("RGB"))


def load_sample(root: Path, split: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (photo, semantics, plant instances) for one labelled image."""
    photo = load_photo(root, split, name)
    semantics, instances = load_labels(root, split, name)
    if photo.shape[:2] != semantics.shape:
        raise ValueError(f"{name}: photo and labels have different sizes")
    return photo, semantics, instances


def normalise(photo: np.ndarray) -> np.ndarray:
    """Turn an H x W x 3 photo (0 to 255) into the 3 x H x W float array the model expects."""
    return ((photo / 255 - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def perfect_probabilities(semantics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn true labels into (p_crop, p_weed), as a model that is never wrong would give."""
    return np.isin(semantics, CROP_LABELS).astype(float), np.isin(semantics, WEED_LABELS).astype(float)


def three_classes(semantics: np.ndarray) -> np.ndarray:
    """Merge the partial plants: 0 = soil, 1 = crop, 2 = weed."""
    return np.array([0, 1, 2, 1, 2])[semantics]


def group_of(name: str) -> str:
    """Date and source photo of an image: 05-15_00028_P0030852.png gives 05-15/P0030852."""
    date, _, photo = Path(name).stem.split("_")
    return f"{date}/{photo}"


def field_passes(names: list[str]) -> list[list[str]]:
    """Order the tiles of one drone picture as a robot would drive: down the crop rows, strip by strip.

    Every second tile is used, so photos touch but never overlap and no ground is sprayed twice.
    """
    tile = {int(Path(n).stem.split("_")[1]): n for n in names}
    rows, cols = [i // TILES_PER_ROW for i in tile], [i % TILES_PER_ROW for i in tile]
    passes = []
    for col in range(min(cols), max(cols) + 1, 2):
        strip = []
        for row in range(min(rows), max(rows) + 3, 2):  # goes past the end, to close the last strip
            name = tile.get(row * TILES_PER_ROW + col)
            if name:
                strip.append(name)
            elif strip:
                passes.append(strip)
                strip = []
    return passes


def make_split(crops: dict[str, set[int]], calibration_groups: list[str], linked_groups: list[str]) -> dict:
    """Split image names into train, calibration and dropped. crops: crop numbers seen in each image."""
    calibration = sorted(n for n in crops if group_of(n) in calibration_groups)
    held_out = set().union(*(crops[n] for n in calibration))
    dropped = sorted(n for n in crops if group_of(n) in linked_groups and crops[n] & held_out)
    train = sorted(set(crops) - set(calibration) - set(dropped))
    return {"train": train, "calibration": calibration, "dropped": dropped}


def load_split(path: Path) -> dict[str, list[str]]:
    """Read the saved split."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
