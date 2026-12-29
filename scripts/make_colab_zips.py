"""Build the two small zip files that the Colab notebooks ask for. The second needs the trained and exported model."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_config  # noqa: E402

SHARED = ["config.yaml", "results/split.json", *(f"src/sparecrop/{n}.py" for n in ("__init__", "data", "model"))]
TRAIN = ["scripts/02_train_segmentation.py", "scripts/03_predict.py"]
SPEED = ["scripts/07a_fetch_val_photos.py", "scripts/07b_tensorrt.py"]
MODEL = ["config.json", "model.safetensors", "segformer_b0_fp32.onnx", "segformer_b0_fp16.onnx"]


def main() -> None:
    model = load_config(ROOT / "config.yaml")["model_dir"]
    with zipfile.ZipFile(ROOT / "colab" / "sparecrop_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in SHARED + TRAIN:
            z.write(ROOT / name, name)
    print("built colab/sparecrop_colab.zip")
    if not all((model / n).exists() for n in MODEL):
        print("no exported model yet, so sparecrop_tensorrt.zip was not built")
        return
    with zipfile.ZipFile(ROOT / "colab" / "sparecrop_tensorrt.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in SHARED + SPEED:
            z.write(ROOT / name, name)
        for name in MODEL:
            z.write(model / name, f"model/{name}")
    print("built colab/sparecrop_tensorrt.zip")


if __name__ == "__main__":
    main()
