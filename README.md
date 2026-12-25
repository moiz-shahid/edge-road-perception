# Small-Object-Aware Model Compression for Real-Time Road Perception

Road-perception detectors have to run on small computers, so they are compressed to 8-bit integers (INT8).
Compression is known to hurt small objects most, and on the road the small objects are the traffic signs
and traffic lights. This project

1. **measures** what INT8 costs a YOLO11n detector on BDD100K, separately for small, medium and large objects;
2. **reduces** that cost with *small-object-aware knowledge distillation* (SO-KD): the student copies a larger
   teacher's features, with extra weight on the image regions that contain small objects;
3. **chooses** the model and input size that give the best small-object accuracy within a time budget
   (hardware co-design);
4. ships a **live demo** and a **benchmark** that run on an ordinary CPU with ONNX Runtime.

Course project for CS867 Computer Vision. Detector: YOLO11n (student), YOLO11s (teacher). Classes: car,
pedestrian, traffic sign, traffic light.

![Demo: original model next to the compressed model trained with our method](docs/img/demo.jpg)

*The demo view. Frame from BDD100K. Time per frame is live; the accuracy figures are the test-set results below.*

## Results

One training run on BDD100K: 10,000 training images, 20 epochs, evaluated on 1,000 validation images at
640 px input. AP is COCO-style (IoU 0.50:0.95) in percent; "small" means under 32×32 pixels. Speed is the
median end-to-end time per image with ONNX Runtime on an AMD Ryzen 7 7700 (PC stand-in, not an edge board).

| Model | mAP | AP small | AP medium | AP large | File size | ms, 4 threads | ms, 1 thread |
|---|---|---|---|---|---|---|---|
| Baseline, FP32 | 24.6 | 11.5 | 39.1 | 65.3 | 10.1 MB | 11.6 | 31.9 |
| Baseline, INT8 | 23.6 | 11.0 | 37.9 | 63.4 | 2.9 MB | 9.6 | 18.7 |
| Uniform distillation, INT8 | 23.9 | 11.1 | 38.3 | 63.1 | 2.9 MB | 9.5 | 18.6 |
| **SO-KD (ours), INT8** | **24.1** | **11.5** | 38.3 | 64.0 | 2.9 MB | 9.5 | 18.9 |
| Baseline + QAT, INT8 | 24.0 | 11.0 | 38.5 | 64.4 | 2.9 MB | 9.5 | 18.6 |
| SO-KD + QAT, INT8 | 23.8 | 11.1 | 38.1 | 63.8 | 2.9 MB | 9.8 | 18.8 |
| Teacher (YOLO11s), FP32 | 29.6 | 16.2 | 45.2 | 69.0 | 36.1 MB | 28.1 | 92.6 |

What the paired comparisons say (difference in small-object AP, 95% bootstrap interval over images):

| Comparison | Difference | Interval | Reading |
|---|---|---|---|
| Baseline: INT8 vs FP32 | −0.52 | −0.67 to −0.40 | INT8 costs about half a point on small objects |
| SO-KD vs baseline, both INT8 | +0.51 | +0.21 to +0.76 | our method recovers that loss |
| SO-KD vs uniform distillation, both INT8 | +0.42 | +0.15 to +0.63 | the size weighting is what helps |
| Uniform distillation vs baseline, both INT8 | +0.09 | −0.11 to +0.41 | no reliable gain without it |
| QAT vs plain INT8, baseline | 0.00 | −0.19 to +0.19 | QAT did not help small objects |

Other findings from the same run:

- **Input size matters far more than quantization or distillation.** Baseline small-object AP is 11.5 at
  640 px, 6.7 at 480 px and 1.9 at 320 px.
- **Co-design.** With a budget of 60% of the baseline's time on four threads, the selected model is SO-KD FP32
  at 480 px; with 40% on one thread it is SO-KD INT8 at 480 px.
- **The data supports the premise.** In the training subset 88% of traffic lights and 74% of traffic signs
  are small objects.
- **INT8 speed depends on how you quantize.** The INT8 file exported by Ultralytics ran slower than FP32 on
  an x86 laptop. The recipe used here (unsigned activations, signed per-channel weights, QOperator format,
  head and attention left in float) is faster than FP32; see `docs/METHOD.md` and `tools/int8_study.py`.

![Small-object AP of every model at 640 px](docs/img/fig_small_ap.png)

**How far to trust this.** The effects are small (about half a point) and come from a single training run
per model on one seventh of the training set. The intervals cover the choice of test images, not training
randomness; confirming the gain needs two or three seeds and the full dataset. Nothing has been measured on
a Raspberry Pi or Jetson yet.

Everything behind these numbers is in [`results/quick_bdd100k/`](results/quick_bdd100k/): open
`report/index.html` in a browser for the full report (accuracy by size and by class, day and night, both
speed profiles, co-design, example frames).

## Quick start

You need Python 3.10 to 3.12 (3.12 recommended) and a few GB of disk space for the packages. No GPU is
needed for the demo, the benchmark or the report.

**Windows:** double-click `setup_and_smoke.bat`. It creates a private environment in `.venv`, installs the
packages and runs a short self-check. Then double-click `demo.bat` (see below).

**Any system:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py doctor          # checks the installation
python -m pytest -q tests     # 19 unit tests, a few seconds
```

On Windows PowerShell, if activating the environment is blocked, skip activation and call
`.venv\Scripts\python.exe run.py ...` directly.

## How to use it

### 1. Run the demo with the trained models

Four trained models are included in `bundle/quick_demo/`, so the demo works straight after installation.
You only need a road video (any dashcam clip) or a webcam.

```bash
python run.py demo --preset bundle/quick_demo/demo.yaml --source road.mp4
```

- Windows: put a video named `road.mp4` next to the project folder and double-click `demo.bat`, or drag a
  video file onto `demo.bat`.
- It opens full screen. Keys: `q` quit, `space` pause, `s` snapshot, `f` full screen on/off.
- `--detail` switches to the analysis view: three models, confidence scores and the smallest detections
  magnified. `--models sokd_int8_640 sokd_int8_320` compares two input sizes.
- `--width 1280` opens a window instead of full screen.

### 2. Record the demo as a video

```bash
python run.py demo --preset bundle/quick_demo/demo.yaml --source road.mp4 --no-show --save demo_video.mp4
```

Windows: double-click `record_demo.bat`. The result is a 1920×1080 `demo_video.mp4` that plays at the speed
of the source video.

### 3. Check that everything runs (no dataset, no GPU)

```bash
python run.py selftest               # measurement code on hand-made stand-in models, about a minute
python run.py all --preset smoke     # the whole pipeline, training included, on synthetic shapes (CPU)
```

The `smoke` preset draws coloured rectangles and trains for a few minutes. Its numbers and pictures mean
nothing; it only proves that every stage works on your machine.

### 4. Instant demo with a pretrained model

```bash
python run.py instant --source road.mp4
```

Downloads the COCO-pretrained YOLO11n, makes an INT8 version calibrated on your video, and shows FP32 next to
INT8. Useful to see the compression effect without any training. It is not a result of this project.

### 5. Reproduce the experiment on BDD100K (needs an NVIDIA GPU)

1. **Get BDD100K.** In December 2026 the official site (bdd-data.berkeley.edu) answered "403 Forbidden". The
   Kaggle copy `solesensei/solesensei_bdd100k` works: download it and unzip it into one folder without
   rearranging anything. The loader searches that folder for `images/100k/{train,val}` and the label files
   (`bdd100k_labels_images_{train,val}.json`, or the 2020 `det_{train,val}.json`).
2. **Install the GPU build of PyTorch** before `requirements.txt`. On Windows, `setup_gpu.bat` does this and
   checks that the card computes.
3. **Run:**

   ```bash
   python run.py all --preset quick --bdd-root /path/to/bdd100k --device 0
   ```

   On Windows, `train_quick_gpu.bat` asks for the dataset folder and runs this. `GPU_PC_STEPS.txt` is a
   step-by-step sheet for doing it on someone else's PC.

The `quick` preset (10,000 images, 20 epochs, six trainings, 22 exported models) took 2 hours 20 minutes on
an RTX 5060 Ti with a Ryzen 7 7700. The run can be interrupted: the same command continues with what is not
finished. `--preset full` uses all 70,000 images and a larger teacher.

### 6. Move the results to a laptop or a Raspberry Pi

```bash
python run.py pack --preset quick            # on the training PC -> work/quick_pi.zip (about 250 MB)
```

Unzip that file into `work/` on the other machine, then:

```bash
python run.py bench    --preset work/quick_pi/pi.yaml    # speed of every model on this machine
python run.py codesign --preset work/quick_pi/pi.yaml    # best model within the time budget
python run.py report   --preset work/quick_pi/pi.yaml    # work/quick_pi/report/index.html
python run.py demo     --preset work/quick_pi/pi.yaml --source road.mp4
```

A measurement-only device needs just `requirements-pi.txt` (no PyTorch). Details for Raspberry Pi and Jetson
are in `docs/HARDWARE.md`.

## Commands

`python run.py <command> [options]`

| Command | What it does |
|---|---|
| `doctor` | Checks Python packages and hardware (`--runtime-only` for a device that only measures) |
| `selftest` | Runs evaluation, benchmark, co-design, report and demo rendering on stand-in models |
| `all` | Runs every stage below in order |
| `prepare` | Converts BDD100K to the four classes, picks the training, validation and calibration images |
| `train` | Trains teacher, baseline, uniform distillation, SO-KD and the two QAT fine-tunes |
| `export` | Exports ONNX in FP32 and INT8 at each input size |
| `evaluate` | Accuracy by object size, class and time of day, with bootstrap intervals |
| `bench` | Time per image, memory and file size for each model and device profile |
| `codesign` | Picks the model with the best small-object accuracy within each profile's time budget |
| `report` | Builds the HTML report |
| `demo` | Live side-by-side demo, or a recorded video with `--no-show --save` |
| `instant` | Demo with a COCO-pretrained model, no training |
| `pack` | Bundles models, test images and results for another machine |

Common options: `--preset smoke|quick|full|<file.yaml>`, `--bdd-root <folder>`, `--device cpu|0`,
`--work-dir <folder>`, `--force` (redo a stage), `--only <variants>` (train stage),
`--set key=value` (override any setting, for example `--set train.epochs=30`). `python run.py -h` lists all.

## What is in the repository

| Path | Contents |
|---|---|
| `run.py` | Command-line entry point for everything |
| `soac/pipeline.py` | The stages and the order they run in |
| `soac/bdd.py` | BDD100K loader and conversion to YOLO labels |
| `soac/synth.py` | Synthetic scenes for the `smoke` check |
| `soac/train.py` | Training of each model variant |
| `soac/distill.py` | **The method:** feature distillation, small-object weighting, QAT |
| `soac/kdmask.py` | The spatial weight maps that emphasise small objects |
| `soac/export.py`, `soac/quant.py` | ONNX export and the INT8 quantization recipes |
| `soac/ortrun.py` | ONNX Runtime detector: preprocessing, decoding, NMS |
| `soac/evaluate.py` | COCO-style evaluator with size breakdown and bootstrap intervals |
| `soac/bench.py` | Speed and memory measurement, one process per model |
| `soac/codesign.py` | Pareto front and model choice under a time budget |
| `soac/report.py` | HTML report and figures |
| `soac/demo.py` | Demo views and video recording |
| `soac/pack.py` | Bundle for a measurement-only machine |
| `soac/fixtures.py` | Hand-made stand-in models for `selftest` |
| `soac/common.py` | Configuration, paths and shared helpers |
| `configs/` | `defaults.yaml` (every setting, commented) and the `smoke`, `quick`, `full` presets |
| `tools/int8_study.py` | Compares INT8 quantization recipes for speed and accuracy |
| `tests/test_core.py` | Unit tests |
| `bundle/quick_demo/` | Four trained ONNX models and their accuracy, for the demo |
| `results/quick_bdd100k/` | Report, figures and raw numbers of the BDD100K run |
| `docs/METHOD.md` | How each part works and why |
| `docs/RELATED_WORK.md` | Earlier work and the gap this project addresses |
| `docs/HARDWARE.md` | Running on Raspberry Pi and Jetson |
| `setup_and_smoke.bat` | Windows: install and self-check on CPU |
| `setup_gpu.bat`, `train_quick_gpu.bat`, `GPU_PC_STEPS.txt` | Windows: training on a PC with an NVIDIA card |
| `demo.bat`, `record_demo.bat` | Windows: show the demo, record it as a video |
| `run_int8_study.bat` | Windows: run the INT8 recipe comparison |
| `requirements.txt`, `requirements-pi.txt` | Packages for a full install and for a measurement-only device |

Files in `results/quick_bdd100k/`: `report/` (the HTML report and its figures), `eval.json` (accuracy of all
22 models), `pairs.json` (paired comparisons with intervals), `bench.json` and `codesign.json` (Ryzen 7 7700),
`bench_laptop_i5-13420H.json` (the same models on a laptop), `config.json`, `status.json`, `dataset_stats.json`.

Everything the pipeline writes goes to `work/`, which is not tracked.

## Not done yet

- Measurements on a Raspberry Pi or Jetson (TensorRT, TFLite); all speeds here are from PC processors.
- The SSDLite-MobileNetV3 baseline named in the proposal.
- More seeds and the full 70,000-image training set.
- Tuning of the distillation settings; the values used are first choices.

## Data and third-party software

- **BDD100K** (Yu et al., CVPR 2020) is not included. The trained weights and the example frames in the
  report and README derive from it and are for research and educational use under its licence.
- **Ultralytics YOLO11** provides the detector and training loop (AGPL-3.0).
- **ONNX Runtime** runs every accuracy and speed measurement.

This repository does not yet carry a licence file of its own.
