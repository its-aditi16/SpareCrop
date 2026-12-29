"""Colour spray decisions onto a photo. Needs only numpy, so the robot can use it too."""
import numpy as np

from sparecrop.decide import SPRAY, UNSURE

RED, YELLOW = (230, 30, 30), (255, 215, 0)
GREEN, MAGENTA = (40, 200, 70), (230, 60, 220)


def tint(photo: np.ndarray, mask: np.ndarray, colour: tuple, strength: float) -> np.ndarray:
    """Blend a colour into the masked pixels of a photo."""
    out = photo.astype(float)
    out[mask] = (1 - strength) * out[mask] + strength * np.array(colour)
    return out.astype(np.uint8)


def paint_decisions(photo: np.ndarray, action: np.ndarray, cell: int) -> np.ndarray:
    """Colour sprayed cells red and not-sure cells yellow."""
    out = photo[:action.shape[0] * cell, :action.shape[1] * cell]
    for decision, colour in ((SPRAY, RED), (UNSURE, YELLOW)):
        out = tint(out, np.kron(action == decision, np.ones((cell, cell), bool)), colour, 0.55)
    return out
