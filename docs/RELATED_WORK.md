# Related work, the gap, and where this project sits

Sources marked **[checked]** were opened while preparing this document (December 2026) and the facts
quoted from them were read there. Sources marked **[standard]** are well-known references cited from
memory: confirm the venue and year against the paper before putting them in a bibliography.

## 1. What is already known

### 1.1 Quantization hurts detection, and small objects first

- Integer-only inference and the training procedure that goes with it (QAT) come from Jacob et al. [1];
  Krishnamoorthi [2] and Nagel et al. [3] are the standard overviews of PTQ and QAT. **[standard]**
- Karimov, Imani and Kazakov [4] benchmarked YOLO from nano to extra-large on COCO in FP32, FP16, dynamic
  UINT8 and static INT8. Their static INT8 TensorRT engines ran about 1.5-3.3x faster for a drop of
  about 3-7% mAP50-95 on clean images. Overall mAP only; no breakdown by object size. **[checked]**
- Johannsen [5] (MSc thesis, Leiden, 2026) is the closest study of the first half of our question. With
  YOLOv11n on the XS-VID small-object video benchmark, INT8 PTQ lowered overall AP from 0.181 to 0.162
  (about 10%) but AP for the smallest size class from 0.034 to 0.022 (about 35%). QAT did not recover
  the loss in that study; it ended below PTQ. No distillation, and no edge-board latency. **[checked]**
- Chu et al. [6] show that the architecture matters: YOLOv6s with RepVGG blocks lost about 7.4% mAP
  under PTQ, and a quantization-friendly re-design kept the loss within 1.3%. **[checked]**
- Ultralytics' own notes on QAT (2026) report, for TensorRT on COCO, YOLO26m at 0.527 FP32, 0.470 after
  PTQ and 0.514 after QAT, while for the nano model PTQ lost only 0.010 and QAT added nothing [7]. **[checked]**

Take-away: the INT8 penalty is small on average, larger for small objects, model-dependent, and QAT is
not guaranteed to help a nano model. Both outcomes are plausible for our QAT rows.

### 1.2 Knowledge distillation for detectors

- Hinton et al. [8] introduced distillation; Chen et al. [9] brought it to detection. **[standard]**
- Wang et al. [10] imitate teacher features only near object locations ("fine-grained feature
  imitation") instead of everywhere. **[checked]**
- FGD, Yang et al. [11], separates foreground from background in the feature loss and adds a global
  relation term. **[checked]**
- PKD, Cao et al. [12], observes that teacher and student feature magnitudes differ and that large-magnitude
  levels dominate the gradient; it standardises features before comparing them. We use this
  normalisation. **[checked]**
- ScaleKD, Zhu et al. [13], targets small objects directly with a scale-decoupled feature distillation
  module and a cross-scale assistant. **[checked]**
- CSCWD, Zamani and Ghasemi-Naraghi [14] (2026), distils a YOLO11m teacher with an extra P2 branch into
  YOLO11n for tiny aerial targets and reports about 82 ms per frame on a Raspberry Pi 5 with NCNN in
  FP16. Aerial data, no INT8. **[checked]**

Take-away: weighting the distillation loss by region, including by object scale, is established. None of
[10]-[14] evaluates the student after INT8 quantization.

### 1.3 Distillation together with quantization

- Mishra and Marr [15] and Polino et al. [16] combine a full-precision teacher with a low-precision
  student for classification. **[standard]**
- Karjol and Hanna [17] (April 2026) are the closest work to our second half. YOLOv8-L teacher,
  YOLOv8-S student, BDD100K, TensorRT INT8 PTQ. The teacher's mAP50 fell from 0.595 to 0.456 under INT8
  while both students went from about 0.53 to 0.502; the distilled student kept higher precision. Their
  focus is vulnerable road users. Per their paper: no size-stratified AP, traffic signs and lights are
  not evaluated, speed was measured on a desktop RTX 5070, and Jetson deployment is future work. **[checked]**
- Q-YOLOP [18] applies QAT to a multi-task driving model trained on BDD100K. **[checked]**

### 1.4 Edge measurements and co-design

- Shrestha [19] (MSc thesis, Turku, 2026) deploys an INT8 EfficientDet-Lite2 trained on a seven-class
  BDD100K subset on four accelerators (Coral, Khadas VIM3, Jetson Nano, Kria KV260). One model per
  board; compression method is not the variable. **[checked]**
- Ultralytics publishes board timings: on a Raspberry Pi 5 at 640 px with ONNX, YOLO11n reached 6.79 FPS
  and YOLO26n 7.79 FPS; YOLO26n with NCNN took 67 ms; on a Jetson Orin Nano Super with TensorRT FP16
  it took 4.57 ms (separate tests) [20]. Useful as an order-of-magnitude reference for our budgets. **[checked]**
- Hardware-aware model search (HAQ [21], Once-for-All [22]) chooses bit-widths or sub-networks per device
  with latency in the loop. We do the small, exhaustive version of that idea. **[standard]**

### 1.5 Dataset and metric

- BDD100K, Yu et al. [23]: 100k driving images with day/night and weather tags. **[checked]**
- COCO, Lin et al. [24]: the small / medium / large area thresholds (32^2, 96^2 px) and the AP protocol
  our evaluator follows. **[standard]**

## 2. The gap

| Question | Closest prior work | What it leaves open |
|---|---|---|
| Does INT8 hurt small objects more than overall mAP shows? | [5] on a small-object video benchmark | Road scenes; per-class view of signs and lights; day vs night |
| Does distillation survive INT8? | [17] on BDD100K | Whether the *small-object* part survives; nano models for CPU-class boards; no size breakdown |
| Does size-aware distillation help small objects? | [13], [14] | Evaluated in FP32/FP16 only |
| What does each compressed variant cost on a board? | [4], [19], [20] | One model or one method at a time; no choice per device under a budget |

No single study we found crosses these: **size-aware distillation, then INT8 (PTQ or QAT), reported per
object size and per class on road data, with the result fed into a per-device model choice.** That
crossing is the project.

## 3. What to claim, precisely

- The size-aware weight map is a simple variant of ideas in [10], [11], [13]. Do not present it as a
  new distillation method. The contribution is the **evaluation design** (does the benefit survive INT8,
  measured where it matters) and the **budgeted per-device selection**.
- The research gap list in the proposal says results on low-power boards are "often not reported".
  With [14], [19], [20] that should now read: board results exist for single models, but not as a
  function of compression method and object size.
- Until the boards arrive, latency claims are about a thread-limited laptop. Say so on every slide that
  shows milliseconds.

## References

1. B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018. arXiv:1712.05877
2. R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper", 2018. arXiv:1806.08342
3. M. Nagel et al., "A White Paper on Neural Network Quantization", 2021. arXiv:2106.08295
4. T. Karimov, H. Imani, A. Kazakov, "Quantization Robustness to Input Degradations for Object Detection", 2025. https://arxiv.org/abs/2508.19600
5. L. Johannsen, "Efficient small-object Video Detection via Quantization-Aware Training", MSc thesis, LIACS, Leiden University, 2026. https://theses.liacs.nl/pdf/2025-2026-JohannsenL.pdf
6. X. Chu, L. Li, B. Zhang, "Make RepVGG Greater Again: A Quantization-aware Approach", 2022. https://arxiv.org/abs/2212.01593
7. Ultralytics, "Quantization-Aware Training (QAT)", glossary, 2026. https://www.ultralytics.com/glossary/quantization-aware-training-qat
8. G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network", 2015. arXiv:1503.02531
9. G. Chen et al., "Learning Efficient Object Detection Models with Knowledge Distillation", NeurIPS 2017.
10. T. Wang et al., "Distilling Object Detectors with Fine-grained Feature Imitation", CVPR 2019. https://arxiv.org/abs/1906.03609
11. Z. Yang et al., "Focal and Global Knowledge Distillation for Detectors", CVPR 2022. https://arxiv.org/abs/2111.11837
12. W. Cao et al., "PKD: General Distillation Framework for Object Detectors via Pearson Correlation Coefficient", NeurIPS 2022. https://arxiv.org/abs/2207.02039
13. Y. Zhu et al., "ScaleKD: Distilling Scale-Aware Knowledge in Small Object Detector", CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Zhu_ScaleKD_Distilling_Scale-Aware_Knowledge_in_Small_Object_Detector_CVPR_2023_paper.html
14. A. Zamani, Z. Ghasemi-Naraghi, "CSCWD: Cross-Scale Channel-wise Knowledge Distillation for Lightweight Tiny Object Detection on Edge Devices", 2026. https://arxiv.org/abs/2609.30395
15. A. Mishra, D. Marr, "Apprentice: Using Knowledge Distillation Techniques To Improve Low-Precision Network Accuracy", ICLR 2018. arXiv:1711.05852
16. A. Polino, R. Pascanu, D. Alistarh, "Model compression via distillation and quantization", ICLR 2018. arXiv:1802.05668
17. A. Karjol, D. M. Hanna, "Edge AI for Automotive Vulnerable Road User Safety: Deployable Detection via Knowledge Distillation", 2026. https://arxiv.org/abs/2604.26857
18. "Q-YOLOP: Quantization-aware You Only Look Once for Panoptic Driving Perception", 2023. https://arxiv.org/abs/2307.04537
19. A. Shrestha, "A Controlled Benchmark of Edge AI Accelerators for Traffic Object Detection", MSc thesis, University of Turku, 2026. https://www.utupub.fi/bitstreams/91232e76-4083-49c3-8c9b-7b982dd6b2d7/download
20. Ultralytics, "Quick Start Guide: Raspberry Pi with Ultralytics YOLO26" and "Raspberry Pi object detection" (2026). https://docs.ultralytics.com/guides/raspberry-pi , https://www.ultralytics.com/blog/raspberry-pi-object-detection , https://www.ultralytics.com/ja/blog/jetson-vs-raspberry-pi-5 (Jetson figure)
21. K. Wang et al., "HAQ: Hardware-Aware Automated Quantization with Mixed Precision", CVPR 2019. arXiv:1811.08886
22. H. Cai et al., "Once-for-All: Train One Network and Specialize it for Efficient Deployment", ICLR 2020. arXiv:1908.09791
23. F. Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020. https://arxiv.org/abs/1805.04687
24. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. arXiv:1405.0312
