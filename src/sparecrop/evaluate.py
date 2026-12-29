"""Measure crops lost and weeds treated for many settings at once.

decide() and score() in decide.py are the reference, but they are slow to repeat for every
setting. Here each image is boiled down once to a few numbers per cell and per plant.
tests/test_evaluate.py checks that both ways give identical answers.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sparecrop.data import CROP_LABELS, WEED_LABELS, load_labels, three_classes
from sparecrop.decide import cells, summary

LIMITS = np.linspace(0, 1, 21)  # the same settings choose_limit() tries


@dataclass
class Digest:
    """Everything about one image that the decision and the score need."""
    weed_share: np.ndarray            # per cell: share of pixels with weed probability above 0.5
    risk: dict[int, np.ndarray]       # per margin: crop risk of each cell
    share: dict[str, np.ndarray]      # "crop" and "weed": plants x cells, share of the plant in each cell
    ids: dict[str, np.ndarray]        # plant numbers, in the same order


def digest(p_crop: np.ndarray, p_weed: np.ndarray, semantics: np.ndarray, instances: np.ndarray,
           cell: int = 32, margins: tuple[int, ...] = (0, 1)) -> Digest:
    """Boil one image down to numbers per cell and per plant."""
    weed_share = (cells(p_weed, cell) > 0.5).mean(-1)
    base = np.percentile(cells(p_crop, cell), 99, axis=-1)
    rows, cols = base.shape
    risk = {}
    for m in margins:
        padded = np.pad(base, m, mode="edge")
        risk[m] = np.max([padded[i:i + rows, j:j + cols] for i in range(2 * m + 1) for j in range(2 * m + 1)], axis=0)
    h, w = rows * cell, cols * cell
    sem, inst = semantics[:h, :w], instances[:h, :w]
    cell_number = np.kron(np.arange(rows * cols).reshape(rows, cols), np.ones((cell, cell), int))
    share, ids = {}, {}
    for name, labels in (("crop", CROP_LABELS), ("weed", WEED_LABELS)):
        mask = np.isin(sem, labels) & (inst > 0)
        ids[name], plant = np.unique(inst[mask], return_inverse=True)
        n = len(ids[name])
        counts = np.bincount(plant * rows * cols + cell_number[mask], minlength=n * rows * cols).reshape(n, rows * cols)
        share[name] = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    return Digest(weed_share, risk, share, ids)


def spray_cells(d: Digest, limit: float, margin: int, weed_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (sprayed, not sure) cells, following the same rule as decide()."""
    has_weed = d.weed_share >= weed_min
    return has_weed & (d.risk[margin] <= limit), has_weed & (d.risk[margin] > limit)


def dose(sprayed: np.ndarray, drift: float) -> np.ndarray:
    """Share of a full dose landing on each cell: 1 if sprayed, plus `drift` from each sprayed neighbour, up to 1."""
    padded = np.pad(sprayed.astype(float), 1)
    rows, cols = sprayed.shape
    near = sum(padded[i:i + rows, j:j + cols] for i in range(3) for j in range(3)) - sprayed
    return np.minimum(sprayed + drift * near, 1)


def count(d: Digest, sprayed: np.ndarray, unsure: np.ndarray, crop_hit: float = 0.10, weed_hit: float = 0.50,
          drift: float = 0.0) -> dict:
    """Farmer's numbers for one image, in the same form as score().

    With drift above 0, crops are judged by the dose they receive. Weeds must still be sprayed directly.
    """
    landed = {"crop": dose(sprayed, drift) if drift else sprayed, "weed": sprayed}
    out = {"cells": sprayed.size, "sprayed": int(sprayed.sum()), "unsure": int(unsure.sum())}
    for name, hit in (("crop", crop_hit), ("weed", weed_hit)):
        covered = d.share[name] @ landed[name].ravel()
        out[f"{name}s"] = len(covered)
        out[f"{name}s_hit"] = int((covered >= hit - 1e-9).sum())
    return out


def curve(digests: list[Digest], margin: int, weed_min: float = 0.05, limits: np.ndarray = LIMITS, **hits) -> list[dict]:
    """Return the four farmer's numbers for every crop limit."""
    return [{"crop_limit": float(x),
             **summary([count(d, *spray_cells(d, x, margin, weed_min), **hits) for d in digests])} for x in limits]


def best_limit(points: list[dict], max_crops_lost: float) -> float | None:
    """Pick the limit that treats most weeds within the safety target. None means nothing is safe enough."""
    safe = [p for p in points if p["crops lost %"] <= max_crops_lost]
    return max(safe, key=lambda p: p["weeds treated %"])["crop_limit"] if safe else None


def confusion(p_crop: np.ndarray, p_weed: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """3 x 3 pixel counts: true class by predicted class (soil, crop, weed)."""
    predicted = np.argmax([1 - p_crop - p_weed, p_crop, p_weed], axis=0)
    return np.bincount(3 * truth.ravel() + predicted.ravel(), minlength=9).reshape(3, 3)


def iou(matrix: np.ndarray) -> dict[str, float]:
    """IoU in percent for each class."""
    both = np.diag(matrix)
    values = 100 * both / np.maximum(matrix.sum(0) + matrix.sum(1) - both, 1)
    return dict(zip(("soil", "crop", "weed"), values.tolist()))


def load_probabilities(folder: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read saved 8-bit probabilities as numbers from 0 to 1."""
    with np.load(folder / f"{Path(name).stem}.npz") as f:
        return f["crop"] / 255, f["weed"] / 255


def read_images(config: dict, folder: str, names: list[str]) -> tuple[list, dict[str, np.ndarray]]:
    """Return a digest per image, and pixel counts for IoU per date."""
    digests, pixels = [], {}
    for i, name in enumerate(names, 1):
        p_crop, p_weed = load_probabilities(config["predictions_dir"] / folder, name)
        semantics, instances = load_labels(config["data_root"], folder, name)
        digests.append(digest(p_crop, p_weed, semantics, instances, config["decide"]["cell"]))
        date = name[:5]
        pixels[date] = pixels.get(date, 0) + confusion(p_crop, p_weed, three_classes(semantics))
        if i % 100 == 0 or i == len(names):
            print(f"{folder}: read {i}/{len(names)}", flush=True)
    return digests, pixels
