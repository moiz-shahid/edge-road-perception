# Method: what is implemented and why

## 1. Data

BDD100K detection labels are reduced to four classes: car, pedestrian ("person" in the 2018 labels),
traffic sign, traffic light. Other categories are dropped, not merged. Frames are 1280x720.
`soac/bdd.py` writes YOLO labels, a ground-truth file with the time-of-day tag, and a calibration list
of `n_calib` images taken from the **training** subset. Subsets are drawn with a fixed seed.

Object size uses the COCO convention on original pixels: small < 32x32, medium < 96x96, large above.
The report prints the share of small objects per class from your own subset.

## 2. Models and training variants (`soac/train.py`)

| Name | What it is |
|---|---|
| `teacher` | YOLO11s (`quick`) or YOLO11m (`full`), fine-tuned on the same data |
| `base` | YOLO11n, detection loss only |
| `kd` | YOLO11n + uniform feature distillation |
| `fgkd` | YOLO11n + distillation weighted on all object regions (size-blind ablation, `full` preset) |
| `sokd` | YOLO11n + small-object-aware distillation (ours) |
| `base_qat`, `sokd_qat` | short quantization-aware fine-tune of `base` / `sokd` |

All students start from the same COCO weights and share data, epochs, augmentation, optimizer
(AdamW, lr 0.001, cosine) and seed. The distillation term is the only difference between them.

## 3. Small-object-aware distillation (`soac/distill.py`, `soac/kdmask.py`)

For each batch the frozen teacher and the student see the same augmented images. Let `S_l`, `T_l` be the
neck feature maps at level `l` (P3, P4, P5: strides 8, 16, 32), read at the input of the Detect head.

1. A 1x1 convolution `A_l` maps student channels to teacher channels (trained with the student, discarded after).
2. Each channel is standardised over batch and space: `x_hat = (x - mean) / std` (as in PKD).
3. Per-cell error `e_l = mean over channels of (A_l(S_l)_hat - T_l_hat)^2`.
4. Weighted average with a spatial weight map `w_l`:

   `L_kd = (1/3) * sum_l [ sum(w_l * e_l) / sum(w_l) ]`,  `L = L_det + lambda * L_kd`.

Weight maps (unit-tested in `tests/test_core.py`):

- `kd`: `w = 1` everywhere.
- `fgkd`: `w = 1 + alpha` inside every ground-truth box.
- `sokd`: `w = 1 + alpha * s(b)` inside box `b`, where `s(b) = clip((tau_hi - sqrt(w_b * h_b)) / (tau_hi - tau_lo), 0, 1)`
  in network-input pixels. Defaults: `alpha = 8`, `tau_lo = 16`, `tau_hi = 64`, boxes enlarged by one cell,
  at least one cell per level, overlapping boxes take the larger weight.

Because the loss is normalised by `sum(w)`, the three variants have the same scale and one `lambda`
(default 2.0) is used for all. The training log prints, per epoch, the mean `L_kd` and the share of the
total weight that sat on boosted cells (`runs/<variant>/kd_log.csv`).

Why features and not logits: the neck is shared by classification and box regression, so one term
supervises both; and it is the place where small objects are easiest to lose (few cells, weak response).

## 4. Quantization

**PTQ** (`soac/quant.py`, called by `soac/export.py`): the FP32 ONNX export is quantized with ONNX
Runtime static quantization, recipe `u8s8_full_qop`: unsigned 8-bit activations (asymmetric), signed
8-bit weights (symmetric, per channel), QOperator format, MinMax calibration over the calibration images
letterboxed as at run time. Convolutions, activation functions, additions, concatenations, pooling and
resizing are all quantized, so data stays in integers between layers. Three groups of nodes stay in
float: the box-decoding tail of the head, the final 1x1 prediction convolutions, and the attention
MatMul/Softmax. The pipeline refuses to label a file INT8 if it contains no quantization nodes.

Why not the Ultralytics INT8 export (`export.int8_recipe: ultralytics`)? It uses signed activations and
quantizes convolutions only. On x86, ONNX Runtime does not execute signed-activation convolutions as
integer convolutions by default, so that file runs in float with quantize/dequantize steps added.
Measured with `tools/int8_study.py` on an i5-13420H (ONNX Runtime 1.32, YOLO11n trained on the synthetic
smoke data, forward pass only):

| Recipe | 384x640, 4 threads | 384x640, 1 thread | 192x320, 4 threads | 192x320, 1 thread |
|---|---|---|---|---|
| FP32 | 17.1 ms | 53.4 ms | 5.1 ms | 13.3 ms |
| Ultralytics INT8 (S8S8, conv only) | 35.4 ms | 90.5 ms | 11.8 ms | 22.0 ms |
| `u8s8_conv` | 21.0 ms | 42.8 ms | 6.6 ms | 10.6 ms |
| `u8s8_full_qop` (default) | 13.7 ms | 29.9 ms | 5.2 ms | 10.0 ms |

Accuracy on those synthetic images differed by at most 1.8 mAP between recipes; that says nothing about
BDD100K. ARM CPUs accept signed activations, so the ranking may differ on a Raspberry Pi; rerun the study
there (`python tools/int8_study.py` needs `onnx`, so do the quantization on the PC and benchmark the
files on the Pi).

**QAT** (`soac/distill.py`, class `QATState`): a short fine-tune in which the forward pass simulates that
scheme with straight-through gradients:

- weights: per-output-channel symmetric 8-bit, scale = max|w| / 127. Per-channel symmetric rounding of the
  un-fused weight equals rounding the BatchNorm-fused weight, because fusing multiplies each output
  channel by one constant;
- activations: per-tensor asymmetric 8-bit at the input and at the (BatchNorm) output of every quantized
  convolution, ranges tracked by an exponential moving average of batch min/max;
- BatchNorm statistics frozen, so training matches the fused deployment graph.

The simulation lives only in the live training model (hooks). The saved EMA checkpoint is ordinary FP32
and goes through the same INT8 quantization as every other variant, which re-derives the ranges by calibration.
For `sokd_qat` the distillation term stays on, so the quantized student is still pulled towards the
full-precision teacher. Recipe: AdamW, lr 2e-5, cosine, 3-5 epochs, no warm-up, last checkpoint.

Not simulated: the quantized activation functions themselves (the default recipe also quantizes the
Sigmoid and Mul of SiLU), and re-quantization at concatenations. Learned step sizes (LSQ) are not used. Treat the QAT rows as "quantization-robust
fine-tuning", and report whichever way they come out; prior work shows QAT can fail to help nano models.

## 5. Evaluation (`soac/evaluate.py`)

Every number is computed on the exported **ONNX file** with ONNX Runtime, not on the PyTorch checkpoint.
Protocol = COCO bbox: IoU 0.50:0.05:0.95, top 100 detections per class and image, 101-point AP, ground
truth outside the size range ignored. Inference settings: confidence 0.001, NMS IoU 0.7, class-aware NMS,
multi-label candidates. Reported: mAP, AP50, AP75, AP by size, per-class AP, and "small recall" (share of
small ground-truth objects found at confidence 0.25 and IoU 0.5).

Detections are matched once per image; day/night subsets and bootstrap resamples reuse the matches.
**Paired bootstrap**: the same resampled image set is applied to both models and the 95% percentile
interval of the difference is reported. It answers "would this difference survive another draw of
validation images?" It does not cover training randomness; use several seeds for that.

Cross-check: the report prints Ultralytics' own validation mAP of each checkpoint next to ours. They
should be close, not equal (different AP integration, rectangular batching, image subset).

## 6. Deployment emulation and co-design (`soac/bench.py`, `soac/codesign.py`)

One process per model: ONNX Runtime, batch 1, fixed thread count, warm-up then timed runs. Every model is
timed in `bench.passes` separate rounds over all models (default 3) and the round with the lowest end-to-end
median is kept, because laptops slow down in episodes (thermal limits, background work) that last longer than one
model's measurement: a single round on an i5-13420H laptop reported identical networks at 17 ms and 62 ms. A
model whose two best rounds differ by more than 15 % is flagged as unstable in the log and the report. Reported:
forward-pass and end-to-end (letterbox + forward + decode + NMS) median and p95, FPS, peak process
memory, file size, CPU package energy where RAPL counters are readable.

Device profiles limit threads (4 and 1) and optionally use a CUDA GPU. They are stand-ins. Search space:
variant x resolution {320, 480, 640} (16:9-aware, e.g. 384x640) x precision. Budget: relative to the
uncompressed baseline on the same profile (default) or absolute milliseconds. Choice: best small-object
AP among candidates whose p95 end-to-end latency fits; the report also draws the Pareto front.

The 16:9-aware input is itself a co-design decision: BDD100K frames letterboxed into 640x640 waste about
40% of the pixels on padding.

## 7. Assumptions about Ultralytics (for whoever debugs the training half)

The custom code touches the library in these places. They were checked against the 8.4 reference pages
and then exercised by a complete smoke run on Windows (CPU) and by the BDD100K `quick` run on an
RTX 5060 Ti (GPU, mixed precision), both with Ultralytics 8.4.255 (25 December 2026):

1. `model.train(trainer=SoacTrainer)` accepts a `DetectionTrainer` subclass.
2. `BaseTrainer.build_optimizer(...)` returns a torch optimizer before the scheduler is created; we append
   one parameter group (copied from the group tagged `param_group == "weight"`, else the first group).
3. Callbacks `on_train_start`, `on_train_batch_start`, `on_fit_epoch_end`, `on_train_end` exist and
   `on_train_start` runs after the EMA copy is made.
4. `BaseModel.loss()` calls `self.criterion(preds, batch)` and the trainer sums the first returned value;
   we wrap the criterion and append one element to that loss vector, leaving the logged items untouched.
5. `model.model[-1]` is the Detect head and its forward input is the list of neck feature maps.
6. `ultralytics.nn.modules.conv.Conv` has `.conv` and `.bn`; the checkpoint that is saved is the EMA model.
7. `batch["img"]`, `batch["bboxes"]` (normalised xywh), `batch["batch_idx"]` are in the batch dict.
8. `model.export(format="onnx", ...)` returns the path of the `.onnx`, whose node names follow `/model.N/...`
   (the INT8 recipes use those names to keep the head's decoding in float).

If the smoke run fails in `train` for `kd`/`sokd`/`*_qat` while `teacher` and `base` pass, the cause is in
this list.

## 8. Differences from the proposal

| Proposal | This package | Reason |
|---|---|---|
| YOLO11n and SSDLite-MobileNetV3 | YOLO11n (+ YOLO11s/m) | SSDLite needs a separate training/decoding path; planned |
| Jetson (TensorRT), Pi (TFLite) | ONNX Runtime on the host, thread-limited profiles | No boards yet; one runtime keeps variants comparable |
| FP16 or INT8 per board | FP32 and INT8 on CPU | FP16 brings nothing on CPU; it belongs to the Jetson phase |
| Energy per frame where measurable | RAPL on Linux hosts, otherwise blank | No power meter without the boards |
