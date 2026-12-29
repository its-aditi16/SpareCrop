"""Run the segmentation model."""
import numpy as np
import torch
from torch.nn.functional import interpolate

from sparecrop.data import normalise

CLASSES = ("soil", "crop", "weed")


def to_tensor(photo: np.ndarray) -> torch.Tensor:
    """Turn an H x W x 3 photo (0 to 255) into a normalised 3 x H x W tensor."""
    return torch.from_numpy(normalise(photo))


@torch.inference_mode()
def predict(model: torch.nn.Module, photo: np.ndarray, device: str) -> np.ndarray:
    """Return 3 x H x W probabilities of soil, crop and weed."""
    scores = model(pixel_values=to_tensor(photo)[None].to(device)).logits
    scores = interpolate(scores, size=photo.shape[:2], mode="bilinear", align_corners=False)
    return scores.softmax(1)[0].cpu().numpy()


class WithProbabilities(torch.nn.Module):
    """The model followed by the same upsampling and softmax that predict() uses.

    Photos and probabilities stay in full precision; only the network itself may run in half.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        scores = self.model(pixel_values=photo.to(self.model.dtype)).logits.float()
        return interpolate(scores, size=photo.shape[-2:], mode="bilinear", align_corners=False).softmax(1)
