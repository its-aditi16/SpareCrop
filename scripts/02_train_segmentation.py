"""Fine-tune SegFormer-B0 to label soil, crop and weed. Needs a GPU (Colab or Kaggle).

Calibration and validation images are never read here. The number of epochs is fixed in
advance and the last model is kept, so nothing is tuned on held-out images.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import cross_entropy, interpolate
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config, load_photo, load_split, three_classes  # noqa: E402
from sparecrop.model import CLASSES, to_tensor  # noqa: E402


class FieldCrops(Dataset):
    """Random square pieces of the training photos, randomly flipped, turned and brightened."""

    def __init__(self, root: Path, names: list[str], size: int):
        self.root, self.names, self.size = root, names, size

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        photo = load_photo(self.root, "train", self.names[i])
        labels = three_classes(np.array(Image.open(self.root / "train" / "semantics" / self.names[i])).astype(int))
        h, w = labels.shape
        top, left = random.randint(0, h - self.size), random.randint(0, w - self.size)
        weeds = np.flatnonzero(labels == 2)
        if len(weeds) and random.random() < 0.5:  # weeds are rare, so aim half the pieces at one
            y, x = divmod(int(weeds[random.randrange(len(weeds))]), w)
            top = min(max(y - random.randrange(self.size), 0), h - self.size)
            left = min(max(x - random.randrange(self.size), 0), w - self.size)
        area = slice(top, top + self.size), slice(left, left + self.size)
        photo, labels = photo[area], labels[area]
        turns = random.randrange(4)
        photo, labels = np.rot90(photo, turns), np.rot90(labels, turns)
        if random.random() < 0.5:
            photo, labels = photo[:, ::-1], labels[:, ::-1]
        photo = np.clip(photo * random.uniform(0.75, 1.25), 0, 255)
        return to_tensor(photo), torch.from_numpy(labels.copy()).long()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path, help="where the model is saved")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, help="use only this many images, to check that the code runs")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    config = load_config(ROOT / "config.yaml")
    settings = {**config["train"], **({"epochs": args.epochs} if args.epochs else {})}
    root, out = args.data_root or config["data_root"], args.out or config["model_dir"]
    out.mkdir(parents=True, exist_ok=True)
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name() if device == "cuda" else "cpu (very slow)")

    names = load_split(ROOT / "results" / "split.json")["train"][: args.limit]
    loader = DataLoader(FieldCrops(root, names, settings["crop_size"]), settings["batch_size"],
                        shuffle=True, drop_last=True, num_workers=args.workers)
    model = SegformerForSemanticSegmentation.from_pretrained(
        settings["base_model"], num_labels=len(CLASSES), id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)}).to(device)
    rate = settings["learning_rate"]
    optimiser = torch.optim.AdamW([{"params": model.segformer.parameters(), "lr": rate},
                                   {"params": model.decode_head.parameters(), "lr": 10 * rate}], weight_decay=0.01)
    steps = settings["epochs"] * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: max(1 - s / steps, 0) ** 0.9)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    first, history, resume = 0, [], out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["settings"] != settings or state["images"] != len(names):
            sys.exit(f"{resume} came from a run with other settings. Delete it or choose another --out.")
        for part, key in ((model, "model"), (optimiser, "optimiser"), (schedule, "schedule"), (scaler, "scaler")):
            part.load_state_dict(state[key])
        first, history = state["epoch"], state["history"]
        print("continuing after epoch", first)

    for epoch in range(first, settings["epochs"]):
        model.train()
        start, total = time.time(), 0.0
        for photos, labels in loader:
            photos, labels = photos.to(device), labels.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                scores = model(pixel_values=photos).logits
            scores = interpolate(scores.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = cross_entropy(scores, labels)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        history.append(total / len(loader))
        print(f"epoch {epoch + 1}/{settings['epochs']}  loss {history[-1]:.4f}  {time.time() - start:.0f}s", flush=True)
        partial = out / "resume.tmp"
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1,
                    "history": history, "settings": settings, "images": len(names)}, partial)
        partial.replace(resume)  # so a disconnect cannot leave a half-written file

    model.save_pretrained(out)
    (out / "training.json").write_text(json.dumps({"settings": settings, "images": len(names), "device": device,
                                                   "loss": history}, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
