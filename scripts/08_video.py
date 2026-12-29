"""Turn a recorded ROS 2 run (results/ros_run.json) into a 60-second video, and save its measured speed.

The ground is real: touching validation photos are joined into strips. The red and yellow squares are
the decisions the ROS 2 node sent during the run. Run in Ubuntu: python3 scripts/08_video.py PHOTO_FOLDER
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparecrop.data import field_passes, group_of  # noqa: E402
from sparecrop.overlay import RED, YELLOW, paint_decisions  # noqa: E402

WIDTH, HEIGHT, FPS, SECONDS = 1280, 720, 30, 60
TILE, BAR, CELL = 600, 800, 32  # photo size on screen, where the nozzles are, cell size in the photo
WHITE, GREY, DARK = (240, 240, 240), (165, 165, 165), (28, 28, 28)


def save_speed(run: list[dict]) -> dict:
    """Average speed of the node. The first photo is left out because the model is still warming up."""
    speed = {"computer": "12th Gen Intel Core i5-1235U laptop CPU, Ubuntu 24.04 in WSL, ROS 2 Jazzy, ONNX Runtime FP32",
             "photos": len(run) - 1}
    for key in ("model_ms", "decide_ms", "round_trip_ms"):
        values = [r[key] for r in run[1:]]
        speed[key] = {"mean": round(float(np.mean(values)), 1), "median": round(float(np.median(values)), 1),
                      "slowest": round(max(values), 1)}
    speed["photos per second"] = round(1000 / speed["round_trip_ms"]["mean"], 2)
    (ROOT / "results" / "ros_speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    return speed


def strips(run: list[dict]) -> list[list[dict]]:
    """Group the run back into straight drives down the field."""
    by_name = {r["photo"]: r for r in run}
    groups = list(dict.fromkeys(group_of(r["photo"]) for r in run))
    return [[by_name[n] for n in p] for g in groups for p in field_passes([n for n in by_name if group_of(n) == g])]


def turned(picture: np.ndarray) -> np.ndarray:
    """Turn a photo so that driving down the crop row goes from left to right on screen."""
    return cv2.resize(np.rot90(picture).copy(), (TILE, TILE), interpolation=cv2.INTER_AREA)


def write(frame: np.ndarray, text: str, x: int, y: int, size: float = 0.6, colour=WHITE, weight: int = 1) -> None:
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)


def main() -> None:
    photos = Path(sys.argv[1])
    run = json.loads((ROOT / "results" / "ros_run.json").read_text())
    speed = save_speed(run)
    print(json.dumps(speed, indent=2))
    faster = len(run) * speed["round_trip_ms"]["mean"] / 1000 / SECONDS
    note = f"Speed on a laptop CPU: {speed['round_trip_ms']['mean'] / 1000:.1f} s per photo. Video played about {faster:.1f}x faster."
    path = ROOT / "results" / "demo.mp4"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (WIDTH, HEIGHT))
    if not video.isOpened():
        sys.exit("This OpenCV cannot write H.264 video.")

    done = {"sprayed": 0, "unsure": 0, "cells": 0}
    step, position, frames = len(run) * TILE / (FPS * SECONDS), 0.0, 0
    for strip in strips(run):
        actions = [np.rot90(np.array(r["action"], np.uint8)) for r in strip]
        plain, painted = [], []
        for r in strip:
            photo = np.array(Image.open(photos / r["photo"]).convert("RGB"))
            plain.append(turned(photo))
            painted.append(turned(paint_decisions(photo, np.array(r["action"]), CELL)))
        plain, painted, action = np.hstack(plain), np.hstack(painted), np.hstack(actions)
        length = plain.shape[1]
        while position < length:
            passed = int(position)
            ground = np.hstack([painted[:, :passed], plain[:, passed:]])
            frame = np.full((HEIGHT, WIDTH, 3), DARK, np.uint8)
            left = passed - BAR
            a, b = max(left, 0), min(left + WIDTH, length)
            frame[:TILE, a - left:b - left] = ground[:, a:b]
            cv2.line(frame, (BAR, 0), (BAR, TILE), WHITE, 3)
            write(frame, "nozzles", BAR + 10, 24)

            part = action[:, :int(passed / length * action.shape[1])]
            sprayed, unsure = done["sprayed"] + int((part == 1).sum()), done["unsure"] + int((part == 2).sum())
            cells = max(done["cells"] + part.size, 1)
            write(frame, f"Spray used: {100 * sprayed / cells:.1f}% of blanket spraying", 24, 636, 0.75, WHITE, 2)
            write(frame, f"Squares sprayed {sprayed}   skipped as not sure {unsure}   passed {cells}", 24, 666)
            write(frame, note, 24, 692, 0.45, GREY)
            write(frame, "Simulated sprayer. Photos: PhenoBench (Weyler et al.), CC BY-NC-SA 4.0. Drives joined with cuts.", 24, 711, 0.4, GREY)
            for y, colour, text in ((622, RED, "spray"), (654, YELLOW, "not sure, skip")):
                cv2.rectangle(frame, (1060, y), (1084, y + 20), colour, -1)
                write(frame, text, 1096, y + 16)
            write(frame, f"Date: {strip[0]['photo'][:5]}", 880, 638)
            video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            position, frames = position + step, frames + 1
        position -= length
        done = {"sprayed": done["sprayed"] + int((action == 1).sum()), "unsure": done["unsure"] + int((action == 2).sum()),
                "cells": done["cells"] + action.size}
    video.release()
    print(f"saved {path}: {frames / FPS:.1f} s, totals {done}, sprayer counted {run[-1]['cells_sprayed']}")


if __name__ == "__main__":
    main()
