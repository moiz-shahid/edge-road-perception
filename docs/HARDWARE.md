# When the boards arrive

These steps have not been run on a board yet (none was available). The same bundle workflow was used to
move the BDD100K results from the training PC to a laptop. The benchmark worker itself is the same code
that produced the laptop numbers.

## Raspberry Pi (CPU)

The Pi only measures. Training and export stay on the PC or Colab. Tested by the author only as far as
moving a bundle between two folders on one x86 machine; not on a real Pi.

**On the training PC**, after the export stage has finished:

```bash
python run.py pack --preset quick --n-images 200      # -> work/quick_pi/ and work/quick_pi.zip
```

The bundle holds the `.onnx` files, 200 validation images with their ground truth, the accuracy results
measured on the PC, and `pi.yaml` (a preset with one device profile, `pi`, 4 threads).

**On the Pi** (64-bit Raspberry Pi OS):

```bash
# copy the project folder (run.py, soac/, configs/, requirements-pi.txt) and quick_pi.zip to the Pi
python3 -m venv ~/soac-env && source ~/soac-env/bin/activate
pip install -r requirements-pi.txt
cd edge-road-perception && mkdir -p work && unzip quick_pi.zip -d work/
python run.py doctor --runtime-only
python run.py selftest                                   # optional: checks the code on the Pi itself
python run.py bench    --preset work/quick_pi/pi.yaml    # latency, FPS, RAM of every model on the Pi
python run.py codesign --preset work/quick_pi/pi.yaml    # model choice under the Pi's budget
python run.py report   --preset work/quick_pi/pi.yaml    # work/quick_pi/report/index.html
python run.py demo     --preset work/quick_pi/pi.yaml --threads 4
```

- Absolute budget instead of the relative one: add `--set profiles.pi.budget.ms=150` to `codesign`
  (remove `relative_to_baseline` by editing `pi.yaml` if you prefer).
- To confirm that the ARM build of ONNX Runtime gives the same accuracy, re-run
  `python run.py evaluate --preset work/quick_pi/pi.yaml --force`. It scores every model on the packed
  images only, so the numbers will differ slightly from the PC's larger evaluation set.
- One model by hand: `python -m soac.bench --worker --model work/quick_pi/models/sokd_int8_640.onnx --threads 4 --runs 200 --images work/quick_pi/data/images/*.jpg`
- If you switch runtime (TFLite, NCNN), re-evaluate: a different quantizer gives a different model.
- Energy: a USB-C power meter between supply and board; energy per frame = (average power while running
  minus idle power) / FPS. Report both raw and idle-subtracted.
- Keep the governor fixed (`performance`), let the board reach a steady temperature, and note whether a
  fan or heat-sink is fitted. Throttling changes p95 far more than the median.
- A USB webcam works with `--source 0`. A CSI camera module may not open through OpenCV; record a video
  with the camera tools and pass the file instead.

TFLite, as named in the proposal: `YOLO("best.pt").export(format="litert", quantize=8, data="calib.yaml")`
(Ultralytics 8.4 calls the format LiteRT). That file needs its own evaluation and benchmark loop.

## Jetson (GPU, TensorRT)

Build engines on the Jetson itself; engines are not portable between devices or TensorRT versions.

```python
from ultralytics import YOLO
m = YOLO("runs/sokd/weights/best.pt")
m.export(format="engine", imgsz=[384, 640], quantize=16)                      # FP16
m.export(format="engine", imgsz=[384, 640], quantize=8, data="calib.yaml")    # INT8, calibrated
YOLO("best.engine").val(data="data.yaml", imgsz=640)                           # accuracy of the engine
```

- Fix the power mode (`sudo nvpmodel -m <mode>`, `sudo jetson_clocks`) and record it.
- Power and memory: `tegrastats` while the benchmark loops.
- QAT for TensorRT: Ultralytics 8.4.143+ has a native route, `model.train(..., quantize=8)`, which stores
  the learned ranges and exports Q/DQ engines without calibration. That is the right tool on the Jetson
  side; our hook-based QAT targets the ONNX Runtime CPU path.
- Our evaluator can score any Ultralytics ONNX export; for engines use Ultralytics `val` and report that
  the AP integration differs slightly from ours.

## What to change in the report

Replace the profile labels with the real board names, set absolute budgets in milliseconds, and delete
the sentence that says the profiles are stand-ins - but only for the profiles you actually re-measured.
