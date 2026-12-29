"""Draw spray maps."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from sparecrop.data import CROP_LABELS, WEED_LABELS
from sparecrop.overlay import GREEN, MAGENTA, RED, YELLOW, paint_decisions, tint


def draw_spray_map(photo: np.ndarray, semantics: np.ndarray, action: np.ndarray, cell: int,
                   title: str, path: Path) -> None:
    """Save the photo, its true labels and the spray map side by side."""
    crop, weed = np.isin(semantics, CROP_LABELS), np.isin(semantics, WEED_LABELS)
    labels = tint(tint(photo, crop, GREEN, 0.6), weed, MAGENTA, 0.75)

    h, w = action.shape[0] * cell, action.shape[1] * cell
    spray_map = paint_decisions(photo, action, cell)

    fig, axes = plt.subplots(1, 3, figsize=(21, 8.2))
    for ax, picture, name in zip(axes, (photo, labels, spray_map), ("Photo", "True labels", "Spray map")):
        ax.imshow(picture)
        ax.set_title(name, fontsize=16)
        ax.axis("off")
    axes[2].contour(crop[:h, :w], levels=[0.5], colors="white", linewidths=0.8)

    def key(ax, items):
        handles = [Patch(facecolor=np.array(c) / 255, edgecolor="grey", label=text) for c, text in items]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=12, frameon=False)

    key(axes[1], [(GREEN, "crop"), (MAGENTA, "weed")])
    key(axes[2], [(RED, "spray"), (YELLOW, "not sure, skip"), ((255, 255, 255), "crop outline")])
    fig.suptitle(title, fontsize=17)
    fig.text(0.01, 0.02, "Image: PhenoBench (Weyler et al.), CC BY-NC-SA 4.0", ha="left", fontsize=10, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def draw_tradeoff(curves: dict[str, list[dict]], chosen: dict[str, float], target: float, images: int,
                  path: Path) -> None:
    """Plot crops lost against weeds treated for every crop limit, and mark the chosen ones."""
    ink, grey = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(9, 6))
    for (method, points), colour in zip(curves.items(), ("#257de0", "#f47230")):
        x, y = [p["crops lost %"] for p in points], [p["weeds treated %"] for p in points]
        ax.plot(x, y, "-", color=colour, linewidth=2, label=method)
        ax.plot(x, y, "o", color=colour, markersize=4)
        p = next(p for p in points if p["crop_limit"] == chosen[method])
        ax.plot(p["crops lost %"], p["weeds treated %"], "o", color=colour, markersize=13,
                markeredgecolor="white", markeredgewidth=2, zorder=5, clip_on=False)
    ax.plot([], [], "o", color="#999999", markersize=11, label="chosen on calibration images")
    ax.axvline(target, color=grey, linestyle="--", linewidth=1, label=f"safety target ({target:g}% of crops)")
    ax.set_xlabel("Crops lost (%), lower is better", color=grey)
    ax.set_ylabel("Weeds treated (%), higher is better", color=grey)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)
    ax.set_title(f"Safety costs weeds: every crop limit on {images} validation images", color=ink, loc="left")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=grey)
    ax.legend(frameon=False, labelcolor=ink, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_lost_crop(photo: np.ndarray, semantics: np.ndarray, plant: np.ndarray, p_crop: np.ndarray,
                   p_weed: np.ndarray, sprayed: np.ndarray, cell: int, title: str, path: Path) -> None:
    """Show one lost crop close up: photo, true labels, what the model saw, and the spray."""
    rows, cols = np.nonzero(plant)
    half = max(np.ptp(rows), np.ptp(cols)) // 2 + 2 * cell
    r, c = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    window = slice(max(r - half, 0), r + half), slice(max(c - half, 0), c + half)
    labels = tint(tint(photo, np.isin(semantics, CROP_LABELS), GREEN, 0.6), np.isin(semantics, WEED_LABELS), MAGENTA, 0.75)
    model = tint(tint(photo, (p_crop > p_weed) & (p_crop > 0.5), GREEN, 0.6), p_weed > 0.5, MAGENTA, 0.75)
    h, w = sprayed.shape[0] * cell, sprayed.shape[1] * cell
    area = np.zeros(photo.shape[:2], bool)
    area[:h, :w] = np.kron(sprayed, np.ones((cell, cell), bool))
    pictures = {"Photo": photo, "True labels": labels, "What the model saw": model, "Sprayed": tint(photo, area, RED, 0.5)}
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.4))
    for ax, (name, picture) in zip(axes, pictures.items()):
        ax.imshow(picture[window])
        ax.contour(plant[window], levels=[0.5], colors="white", linewidths=1.5)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(f"{title}   (white outline: the lost crop; green: crop; pink: weed)", fontsize=12)
    fig.text(0.01, 0.01, "Image: PhenoBench (Weyler et al.), CC BY-NC-SA 4.0", fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def draw_drift(table, target: float, path: Path) -> None:
    """Plot weeds treated and crops lost on validation images against the amount of drift."""
    grey = "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (("weeds treated %", "Weeds treated (%), higher is better"), ("crops lost %", "Crops lost (%), lower is better"))
    for ax, (column, title) in zip(axes, panels):
        for method, colour in (("SpareCrop", "#257de0"), ("SpareCrop without drift margin", "#f47230")):
            part = table[table["method"] == method]
            ax.plot(part["drift %"], part[f"validation: {column}"], "o-", color=colour, linewidth=2, markersize=8, label=method)
        ax.set_title(title, loc="left", color="#191919", fontsize=12)
        ax.set_xlabel("Drift onto each touching square (% of a full dose)", color=grey)
        ax.set_ylim(bottom=0)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.tick_params(colors=grey)
    axes[1].axhline(target, color=grey, linestyle="--", linewidth=1, label=f"safety target ({target:g}%)")
    axes[1].set_ylim(0, max(axes[1].get_ylim()[1], 1.3 * target))
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Follow-up: 772 validation images, limits chosen on calibration images", x=0.01, ha="left", color="#191919")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
