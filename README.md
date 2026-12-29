# SpareCrop

**A weed sprayer that knows when to stop.** It looks at a field photo from above, sprays the weeds it is sure about, and skips any weed where a crop might be hit.

![Photo, true labels and spray map](results/one_image.png)

*Red: spray. Yellow: a weed is there, but a crop is too close, so skip it. This picture uses the true labels as a perfect model, to show the rule itself.*

On 772 labelled validation photos, with a real model:

| Crops lost | Weeds treated | Spray saved | Not sure |
|---|---|---|---|
| **0.15%** (10 of 6,482) | **35.8%** | **99.2%** | 0.9% of squares |

## Why hitting a crop is worse than missing a weed

A missed weed can be treated on the next pass. A sprayed crop is gone for good. Ordinary accuracy scores count both as one mistake, so a robot that kills crops can still look good on paper. SpareCrop reports what a farmer would care about: crops lost, weeds treated and spray saved.

## Demo

[![Watch the 60-second demo](results/demo.jpg)](results/demo.mp4)

A ROS 2 node decides where to spray while a simulated sprayer counts the spray used. The ground is real: neighbouring photos are joined into strips. The video plays about 2.5 times faster than the laptop ran.

## Results

All four numbers have to be read together: a robot that never sprays loses no crops and is useless.

| Method | Crops lost | Weeds treated | Spray saved | Not sure |
|---|---|---|---|---|
| Blanket: spray everything | 100% | 100% | 0% | 0% |
| Naive: spray every weed | 5.38% | 77.6% | 98.4% | 0% |
| SpareCrop without drift margin | 0% | 14.4% | 99.6% | 1.2% |
| **SpareCrop** | **0.15%** | **35.8%** | **99.2%** | **0.9%** |

- **Safety costs weeds.** SpareCrop lost 10 crops where naive spraying lost 349, but treated less than half as many weeds.
- **Much of that cost comes from the rules, not the model.** With perfect labels, the same rules would treat 62.9% of these weeds, because many grow too close to a crop.
- **Spray saved is high for any targeted method,** because most of this field is bare soil.
- **The 14.4% is misleading.** The settings were tried in steps of 0.05, which was too coarse for that method. See the follow-up below.

![Crops lost against weeds treated for every setting](results/tradeoff.png)

**How good is the model?** IoU on the validation photos is 95.6 for crop, 72.1 for weed and 99.5 for soil. Weeds are hardest on the earliest date (50.7), when plants are smallest. Published PhenoBench scores use a different, hidden test set, so they are not directly comparable.

### Follow-up: is the drift margin worth it?

SpareCrop also avoids weeds in squares *next to* a crop, because spray drifts. This test simulates drift and tries finer settings. It was planned after the results above were seen, so those stay the main result.

![Weeds treated and crops lost as drift grows](results/followup_drift.png)

The margin only pays off when spray drifts a lot. At 10% drift onto each touching square, leaving it out still treats more weeds (41.8% against 36.3%). At 20%, keeping it is better (36.3% against 29.6%). The drift amounts are assumed, not measured.

### Speed

One 1024 x 1024 photo on a Tesla T4. This is the model only, without loading photos or deciding where to spray.

| Version | Time per photo | Photos per second |
|---|---|---|
| PyTorch FP32 | 67.5 ms | 14.8 |
| PyTorch FP16 | 33.9 ms | 29.5 |
| TensorRT FP32 | 52.6 ms | 19.0 |
| **TensorRT FP16** | **13.4 ms** | **74.9** |

Crops lost stayed at 10 with TensorRT FP16, and 11 of 790,528 squares got a different decision.

The ROS 2 node was tested separately, on a laptop CPU (Intel i5-1235U) with ONNX Runtime. It took 2.6 s per photo, too slow for a real robot. TensorRT has not been run inside the ROS 2 node yet.

## How it works

1. **Predict.** SegFormer-B0, fine-tuned on 1,156 photos, gives every pixel a probability of soil, crop and weed.
2. **Divide.** The photo is cut into 32 x 32 pixel squares, one per nozzle position.
3. **Find weeds.** A square has a weed if at least 5% of its pixels are probably weed.
4. **Measure the risk.** Crop risk is the 99th percentile of crop probability in the square and the squares touching it.
5. **Decide.** Weed and low risk: spray. Weed and high risk: not sure, skip. No weed: leave.

What counts as "low risk" is chosen on 229 calibration photos: the setting that treats the most weeds while losing at most 1% of crops. It is then used unchanged on the validation photos.

**Avoiding a hidden leak.** The same strips of field were photographed on three dates, so the same plants appear at different ages. A random split would put them in both training and calibration. One whole strip was held out on all three dates, and 22 more photos showing its plants were dropped.

## What happens in a new field

**Not tested yet.** The model has only seen one sugar beet field in Germany. The next step is to test it on photos of a field near Tumkur, India. The 1% target only holds when new photos look like the calibration photos, so expect it to do worse there at first.

## Where it fails

![A pale seedling mistaken for a weed](results/lost_crops/03.png)
![The tip of a crop leaf, cut off by the edge of the photo, beside a real weed](results/lost_crops/07.png)

The ten lost crops are only 7 different plants, because the photos overlap. All are far smaller than a typical crop: most are tiny or unhealthy, and one is cut off by the edge of the photo.

**The model was wrong without being unsure.** It gave these plants at most a 7% chance of being a crop. Skipping when unsure protects against doubt, not against confident mistakes. See the [notes on all ten](results/lost_crops/notes.md).

## Assumptions and limits

- **These values are assumptions, not farming facts:** a crop is lost if 10% of it is sprayed, a weed is treated if 50% of it is sprayed, a square needs 5% weed pixels, and the safety target is 1%. They are in [config.yaml](config.yaml).
- **Changing them changes the result.** With a 0.5% target, only 4.8% of weeds are treated. With 2%, it is 40.5%. See [sensitivity.csv](results/sensitivity.csv).
- **The sprayer is simulated.** No real sprayer was controlled.
- **Plants are counted once per photo,** so a plant in several overlapping photos counts several times.
- **0.15% is not guaranteed.** The same setting lost 0.70% on the calibration photos.

## How to run it

You need Python 3.10 or newer, and 16 GB of disk space for the data.

1. Install the packages: `pip install -r requirements.txt`
2. Download [PhenoBench](https://www.phenobench.org/dataset.html) (7.6 GB), unzip it, and set `data_root` in `config.yaml`.
3. Run the tests: `python -m pytest`
4. Draw one spray map. This needs no trained model: `python scripts/01_one_image.py 06-05_00129_P0037820.png`

To repeat the full results:

| Step | Command |
|---|---|
| Split the photos | `python scripts/00_make_split.py` |
| Train and predict (needs a GPU) | `python scripts/make_colab_zips.py`, then run [train_segformer.ipynb](colab/train_segformer.ipynb) in Colab |
| Main results | `python scripts/04_evaluate.py` |
| Drift follow-up | `python scripts/04b_drift_followup.py` |
| Export to ONNX | `python scripts/07_export.py` |
| Speed with TensorRT (needs an NVIDIA GPU) | `python scripts/make_colab_zips.py`, then run [tensorrt_speed.ipynb](colab/tensorrt_speed.ipynb) in Colab, then `python scripts/07c_check_tensorrt.py` |
| ROS 2 demo (Ubuntu 24.04, ROS 2 Jazzy) | `bash ros2/run_demo.sh DATA_FOLDER "05-15/P0030686,05-26/P0034016,06-05/P0037822"` |
| Video | `python3 scripts/08_video.py PHOTO_FOLDER` |

Unzip the files Colab gives you into `model_dir` and `predictions_dir` from `config.yaml`. The TensorRT results go in a folder called `tensorrt_fp16`, next to `predictions_dir`. `DATA_FOLDER` holds the `PhenoBench` and `models` folders.

## What is borrowed and what is new

**Borrowed**

| What | From | Licence |
|---|---|---|
| Photos and labels | [PhenoBench](https://www.phenobench.org), Weyler et al. ([paper](https://arxiv.org/abs/2306.04557)) | The website says CC BY-SA 4.0; the README inside the download says CC BY-NC-SA 4.0. This project follows the stricter one. |
| Model design and starting weights | [SegFormer](https://github.com/NVlabs/SegFormer), Xie et al. ([paper](https://arxiv.org/abs/2105.15203)) | NVIDIA licence, non-commercial use only |

**Related work.** Melki et al. ([paper](https://arxiv.org/abs/2501.07185)) use conformal prediction to guarantee that most weeds are sprayed. SpareCrop starts from the other side, with a limit on crops lost, but its limit is measured on calibration photos and is not a mathematical guarantee.

**Made for this project:** the spray, skip or leave decision, the farmer's measures, the choice of safety setting, the split by field strip, the drift test, and the ROS 2 nodes.

Built by Aditi Chauhan with help from Claude, an AI coding assistant.
