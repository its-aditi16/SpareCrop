"""Time PyTorch and TensorRT on an NVIDIA GPU, and save TensorRT's validation predictions.

Written for TensorRT 11. What is timed: one 1024 x 1024 photo already on the GPU, in, and
full-size probabilities on the GPU, out. Reading files and the spray decision are not included.
Run 07c_check_tensorrt.py afterwards to see whether the spray decisions changed.
"""
import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from transformers import SegformerForSemanticSegmentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import load_photo, load_split  # noqa: E402
from sparecrop.model import WithProbabilities, to_tensor  # noqa: E402

SIZE, WARMUP, RUNS = 1024, 50, 300
Model = Callable[[torch.Tensor], torch.Tensor]


def pytorch(folder: Path, half: bool) -> Model:
    """The original model on the GPU."""
    model = SegformerForSemanticSegmentation.from_pretrained(folder).eval()
    model = WithProbabilities(model.half() if half else model).cuda()
    return torch.inference_mode()(model.forward)


def tensorrt(path: Path) -> Model:
    """Build a TensorRT engine from an ONNX file and return a function that runs it."""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # the precision comes from the ONNX file
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    if plan is None:
        raise RuntimeError(f"TensorRT could not build an engine from {path.name}")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    output = torch.empty((1, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()

    def run(photo: torch.Tensor) -> torch.Tensor:
        photo = photo.contiguous()
        context.set_tensor_address("photo", photo.data_ptr())
        context.set_tensor_address("probabilities", output.data_ptr())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT failed to run")
        return output

    run.keep = (runtime, engine, context, plan)  # these must stay alive as long as the function does
    return run


def timing(model: Model, photo: torch.Tensor) -> dict:
    """Milliseconds per photo, waiting for the GPU to finish every time."""
    times = []
    for i in range(WARMUP + RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(photo)
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(1000 * (time.perf_counter() - start))
    return {"mean ms": round(float(np.mean(times)), 2), "median ms": round(float(np.median(times)), 2),
            "95th percentile ms": round(float(np.percentile(times, 95)), 2), "photos per second": round(1000 / np.mean(times), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names = load_split(ROOT / "results" / "split.json")["validation"]
    photo = to_tensor(load_photo(args.data_root, "val", names[0]))[None].cuda()
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "tensorrt": trt.__version__, "python": platform.python_version(),
              "timed": f"one {SIZE} x {SIZE} photo, batch 1, GPU to GPU, {RUNS} runs after {WARMUP} warm-up runs", "speed": {}}
    fastest = None
    for name, load in (("PyTorch FP32", lambda: pytorch(args.model, False)), ("PyTorch FP16", lambda: pytorch(args.model, True)),
                       ("TensorRT FP32", lambda: tensorrt(args.model / "segformer_b0_fp32.onnx")),
                       ("TensorRT FP16", lambda: tensorrt(args.model / "segformer_b0_fp16.onnx"))):
        fastest = load()
        report["speed"][name] = timing(fastest, photo)
        print(name, report["speed"][name], flush=True)

    # TensorRT FP16, the last one loaded, is the version we would deploy.
    folder = args.out / "val"
    folder.mkdir(exist_ok=True)
    for i, name in enumerate(names, 1):
        p = fastest(to_tensor(load_photo(args.data_root, "val", name))[None].cuda())[0].cpu().numpy()
        p = np.round(p * 255).astype(np.uint8)
        np.savez_compressed(folder / f"{Path(name).stem}.npz", crop=p[1], weed=p[2])
        if i % 100 == 0 or i == len(names):
            print(f"{i}/{len(names)}", flush=True)
    (args.out / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
