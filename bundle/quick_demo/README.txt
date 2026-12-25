Four trained models from the BDD100K 'quick' run, enough for the demo:
  base_fp32_640   baseline student, not compressed
  base_int8_640   baseline student, INT8
  sokd_int8_640   small-object-aware distillation (ours), INT8
  sokd_int8_320   the same at 320 px input (shows what a small input does to small objects)

  python run.py demo --preset bundle/quick_demo/demo.yaml --source your_video.mp4

results/eval.json holds their accuracy on 1000 BDD100K validation images. The full set of 22 models,
the test images and every measurement are in the 250 MB bundle made by `python run.py pack` (not in git);
all numbers and the report are in results/quick_bdd100k/.
