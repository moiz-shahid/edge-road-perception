"""Unit tests for the parts that produce numbers: evaluator, decoding, NMS, weight maps, conversion,
co-design. None of them needs PyTorch.   Run:  python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soac.codesign import codesign_profile, pareto_front  # noqa: E402
from soac.common import Paths, rect_hw  # noqa: E402
from soac.evaluate import DetEvaluator, bootstrap_diff, box_iou  # noqa: E402
from soac.kdmask import build_weight_maps, size_score  # noqa: E402
from soac.ortrun import decode, letterbox, nms  # noqa: E402

CLS = ["car", "pedestrian", "traffic sign", "traffic light"]


def det(box, score, c=0):
    return [*box, score, c]


# ------------------------------------------------------------------------------------- evaluator
def test_perfect_detections_give_ap_one():
    ev = DetEvaluator(CLS)
    gt = [[100, 100, 300, 300], [400, 100, 600, 300]]
    ev.add(gt, [0, 0], [det(gt[0], 0.9), det(gt[1], 0.8)])
    s = ev.summarize()
    assert s["mAP"] == pytest.approx(1.0) and s["AP50"] == pytest.approx(1.0)
    assert s["per_class"]["car"]["recall_all"] == pytest.approx(1.0)
    assert s["per_class"]["pedestrian"]["AP"] is None  # no ground truth of that class: excluded from the mean


def test_half_recall_gives_51_of_101():
    ev = DetEvaluator(CLS)
    gt = [[100, 100, 300, 300], [400, 100, 600, 300]]
    ev.add(gt, [0, 0], [det(gt[0], 0.9)])
    assert ev.summarize()["mAP"] == pytest.approx(51 / 101)  # precision 1 up to recall 0.5, then 0


def test_false_positive_ranked_first_halves_precision():
    ev = DetEvaluator(CLS)
    gt = [[100, 100, 300, 300]]
    ev.add(gt, [0], [det([700, 500, 900, 700], 0.9), det(gt[0], 0.8)])
    assert ev.summarize()["mAP"] == pytest.approx(0.5)


def test_localisation_quality_counts_per_iou_threshold():
    ev = DetEvaluator(CLS)
    gt = [0, 0, 200, 200]
    shifted = [0, 0, 200, 124]  # IoU = 0.62 with the ground truth
    assert box_iou(np.array([shifted], np.float32), np.array([gt], np.float32))[0, 0] == pytest.approx(0.62, abs=1e-4)
    ev.add([gt], [0], [det(shifted, 0.9)])
    s = ev.summarize()
    assert s["AP50"] == pytest.approx(1.0)
    assert s["AP75"] == pytest.approx(0.0)
    assert s["mAP"] == pytest.approx(0.3)  # counted at IoU 0.50, 0.55, 0.60 only


def test_size_buckets_follow_coco_areas():
    small, large = [10, 10, 30, 30], [100, 100, 300, 300]  # 400 px^2 and 40000 px^2
    ev = DetEvaluator(CLS)
    ev.add([small, large], [2, 2], [det(large, 0.9, 2)])  # the small sign is missed
    s = ev.summarize()
    assert s["AP_small"] == pytest.approx(0.0) and s["AP_large"] == pytest.approx(1.0)
    assert s["AP_medium"] is None
    assert s["mAP"] == pytest.approx(51 / 101)
    pc = s["per_class"]["traffic sign"]
    assert pc["recall_small"] == pytest.approx(0.0) and pc["n_gt_small"] == 1 and pc["recall_large"] == pytest.approx(1.0)


def test_out_of_range_detection_is_ignored_not_a_false_positive():
    small = [10, 10, 30, 30]
    ev = DetEvaluator(CLS)
    ev.add([small], [3], [det([100, 100, 400, 400], 0.95, 3), det(small, 0.5, 3)])  # a big false alarm ranked first
    s = ev.summarize()
    assert s["AP_small"] == pytest.approx(1.0)  # the big box is outside the small range and unmatched: ignored there
    assert s["mAP"] == pytest.approx(0.5)  # but it is a false positive overall


def test_duplicate_detection_is_a_false_positive():
    ev = DetEvaluator(CLS)
    gt = [[100, 100, 300, 300], [400, 100, 600, 300]]
    ev.add(gt, [0, 0], [det(gt[0], 0.9), det(gt[0], 0.8), det(gt[1], 0.7)])
    # precision 1 until recall 0.5, then 2/3 at recall 1.0
    assert ev.summarize()["AP50"] == pytest.approx((51 * 1.0 + 50 * 2 / 3) / 101)


def test_subsets_and_bootstrap():
    good, bad = DetEvaluator(CLS), DetEvaluator(CLS)
    gt = [[100, 100, 300, 300]]
    for i in range(20):
        meta = {"timeofday": "daytime" if i % 2 else "night"}
        good.add(gt, [0], [det(gt[0], 0.9)], meta)
        bad.add(gt, [0], [det(gt[0], 0.9)] if i % 2 else [], meta)  # the worse model misses every night image
    assert bad.summarize(bad.subset_weights("timeofday", "daytime"))["mAP"] == pytest.approx(1.0)
    assert bad.summarize(bad.subset_weights("timeofday", "night"))["mAP"] == pytest.approx(0.0)
    d = bootstrap_diff(bad, good, n=100, seed=1)["mAP"]
    assert d["delta"] == pytest.approx(1.0 - 51 / 101)
    assert d["lo"] > 0  # the improvement is not explained by which images were drawn


# --------------------------------------------------------------------------- decoding and geometry
def test_letterbox_matches_ultralytics_geometry():
    img = np.zeros((720, 1280, 3), np.uint8)
    out, r, (left, top) = letterbox(img, (384, 640))
    assert out.shape == (384, 640, 3) and r == pytest.approx(0.5) and (left, top) == (0, 12)
    assert (out[:12] == 114).all() and (out[12:372] == 0).all() and (out[372:] == 114).all()
    assert rect_hw(640) == (384, 640) and rect_hw(320) == (192, 320) and rect_hw(640, False) == (640, 640)


def test_decode_raw_head_output():
    nc, n = 4, 50
    out = np.zeros((1, 4 + nc, n), np.float32)
    out[0, :4, 7] = [100, 60, 40, 20]  # cx, cy, w, h
    out[0, 4 + 3, 7] = 0.9
    out[0, 4 + 0, 7] = 0.4  # same anchor, second label
    boxes, scores, cls, needs_nms = decode(out, nc, conf=0.25)
    assert needs_nms and len(boxes) == 2
    i = int(np.argmax(scores))
    assert cls[i] == 3 and scores[i] == pytest.approx(0.9)
    assert boxes[i].tolist() == pytest.approx([80, 50, 120, 70])
    b2, s2, c2, needs2 = decode(np.array([[[10, 10, 20, 20, 0.8, 2], [0, 0, 5, 5, 0.1, 1]]], np.float32), nc, conf=0.25)
    assert not needs2 and len(b2) == 1 and c2[0] == 2


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 400, 400]], np.float32)
    keep = nms(boxes, np.array([0.8, 0.9, 0.7], np.float32), 0.5, 10)
    assert keep.tolist() == [1, 2]


# ---------------------------------------------------------------------------------- weight maps
def test_weight_maps_boost_small_objects_only():
    # one image 640x640: a 16 px object (full boost) and a 200 px object (no boost)
    boxes = np.array([[168 / 640, 168 / 640, 16 / 640, 16 / 640], [0.7, 0.7, 200 / 640, 200 / 640]], np.float32)
    idx = np.zeros(2)
    hws = [(80, 80), (40, 40), (20, 20)]
    uni = build_weight_maps(boxes, idx, 1, (640, 640), hws, mode="uniform")
    assert all((m == 1).all() for m in uni)
    small = build_weight_maps(boxes, idx, 1, (640, 640), hws, mode="small", alpha=8, dilate=0)
    assert small[0][0, 0, 20:22, 20:22].min() == pytest.approx(9.0)  # 16 px box at 160..176 on the stride-8 map: cells 20..21
    assert small[0].max() == pytest.approx(9.0) and (small[0] > 1).sum() == 4
    assert small[0][0, 0, 50:60, 50:60].max() == pytest.approx(1.0)  # the large object is not boosted
    assert (small[2] > 1).sum() == 1  # still covers one cell on the coarsest level
    fg = build_weight_maps(boxes, idx, 1, (640, 640), hws, mode="fg", alpha=8, dilate=0)
    assert fg[0][0, 0, 50:60, 50:60].min() == pytest.approx(9.0)  # the size-blind ablation boosts it too
    assert size_score(np.array([16.0, 40.0, 64.0]), np.array([16.0, 40.0, 64.0])).tolist() == pytest.approx([1.0, 0.5, 0.0])


def test_weight_maps_respect_batch_index_and_dilation():
    boxes = np.array([[164 / 320, 164 / 320, 8 / 320, 8 / 320]], np.float32)  # exactly one stride-8 cell
    maps = build_weight_maps(boxes, np.array([1]), 2, (320, 320), [(40, 40)], mode="small", alpha=4, dilate=1)
    assert (maps[0][0] == 1).all() and (maps[0][1] > 1).sum() == 9  # 1 cell + 1 cell of context each side


# ------------------------------------------------------------------------------------ conversion
def test_bdd_conversion_handles_both_label_releases(tmp_path):
    from PIL import Image

    from soac.bdd import prepare_bdd

    root = tmp_path / "bdd"
    for split in ("train", "val"):
        d = root / "images" / "100k" / split
        d.mkdir(parents=True)
        frames = []
        for i in range(3):
            Image.new("RGB", (1280, 720), (90, 90, 90)).save(d / f"{split}{i}.jpg")
            frames.append({"name": f"{split}{i}.jpg", "attributes": {"timeofday": "night"}, "labels": [
                {"category": "person", "box2d": {"x1": 100, "y1": 200, "x2": 140, "y2": 300}},  # 2018 name for pedestrian
                {"category": "traffic light", "box2d": {"x1": 600, "y1": 50, "x2": 612, "y2": 80}},
                {"category": "truck", "box2d": {"x1": 0, "y1": 0, "x2": 500, "y2": 400}},  # not one of our classes
                {"category": "lane", "poly2d": []},  # no box
            ]})
        frames.append({"name": "missing.jpg", "attributes": {}})  # listed but not on disk, and without labels
        (root / "labels").mkdir(exist_ok=True)
        (root / "labels" / f"bdd100k_labels_images_{split}.json").write_text(json.dumps(frames))
    paths = Paths({"work_dir": str(tmp_path / "work")})
    with pytest.raises(RuntimeError, match="images are missing"):  # 3 of 4 listed images exist: refuse by default
        prepare_bdd(root, paths, CLS, n_calib=2)
    stats = prepare_bdd(root, paths, CLS, n_calib=2, allow_missing=True)
    assert stats["train"]["images"] == 3 and stats["val"]["objects"]["pedestrian"]["medium"] == 3
    assert stats["val"]["objects"]["traffic light"]["small"] == 3 and stats["val"]["objects"]["car"] == {"small": 0, "medium": 0, "large": 0}
    label = (root / "labels" / "100k" / "val" / "val0.txt").read_text().split("\n")
    assert label[0].split() == ["1", "0.093750", "0.347222", "0.031250", "0.138889"]
    gt = json.loads(paths.gt_val.read_text())
    assert gt["images"][0]["labels"] == [1, 3] and gt["images"][0]["timeofday"] == "night"
    calib = (paths.data / "calib.txt").read_text().split()
    assert len(calib) == 2 and all("train" in c for c in calib)  # calibration images come from the training split


def test_bdd_mirror_layout_subfolders_and_rerun(tmp_path):
    """Kaggle-style nesting, part of the split in sub-folders, and a second run after YOLO labels exist."""
    from PIL import Image

    from soac.bdd import find_bdd, prepare_bdd

    root = tmp_path / "archive"
    lab_dir = root / "bdd100k_labels_release" / "bdd100k" / "labels"
    lab_dir.mkdir(parents=True)
    (root / "bdd100k_seg" / "bdd100k" / "seg" / "images" / "train").mkdir(parents=True)
    for split in ("train", "val"):
        d = root / "bdd100k" / "bdd100k" / "images" / "100k" / split
        (d / "trainA").mkdir(parents=True)
        frames = []
        for i in range(10):
            sub = d / "trainA" if i % 2 else d
            Image.new("RGB", (1280, 720), (90, 90, 90)).save(sub / f"{split}{i}.jpg")
            frames.append({"name": f"{split}{i}.jpg", "attributes": {"timeofday": "daytime"}, "labels": [
                {"category": "car", "box2d": {"x1": 100, "y1": 200, "x2": 400, "y2": 500}}]})
        (lab_dir / f"bdd100k_labels_images_{split}.json").write_text(json.dumps(frames))
    for run in range(2):  # the first run writes .../labels/100k/<split>/ next to the images; the second must not mistake it for images
        paths = Paths({"work_dir": str(tmp_path / f"work{run}")})
        stats = prepare_bdd(root, paths, CLS, n_train=8, n_val=4, n_calib=2)
        assert stats["train"]["images"] == 8 and stats["val"]["images"] == 4
        assert find_bdd(root)["train"][0] == root / "bdd100k" / "bdd100k" / "images" / "100k" / "train"
    assert (root / "bdd100k" / "bdd100k" / "labels" / "100k" / "train").is_dir()


def test_bench_keeps_least_disturbed_pass():
    from soac.pipeline import pick_bench_pass

    def t(ms):
        return {"e2e": {"median": ms, "p95": ms * 1.1}, "infer": {"median": ms - 3}}

    a, b = t(49.9), t(52.0)
    a["infer"]["median"], b["infer"]["median"] = 171.0, 47.5  # forward-pass loop disturbed in the round with the best e2e
    assert pick_bench_pass([a, b])["infer"]["median"] == 47.5 and pick_bench_pass([a, b])["e2e"]["median"] == 49.9
    r = pick_bench_pass([t(74.4), t(20.8), t(21.0)])  # one round hit by a slow episode
    assert r["e2e"]["median"] == 20.8 and r["passes"] == 3 and not r["unstable"] and r["pass_e2e_medians"] == [74.4, 20.8, 21.0]
    assert pick_bench_pass([t(74.4), t(20.8), t(40.0)])["unstable"]  # no two rounds agree
    r = pick_bench_pass([t(30.0)])
    assert r["passes"] == 1 and not r["unstable"]


def test_demo_window_fits_the_screen():
    from soac.demo import fit_to_screen

    canvas = np.zeros((520, 1932, 3), np.uint8)  # three 640-px panels side by side
    assert fit_to_screen(canvas, None, (1280, 720)).shape[1] <= 1280 * 0.96 + 1
    assert fit_to_screen(canvas, None, (2560, 1440)).shape == canvas.shape  # never enlarged
    assert fit_to_screen(canvas, 0, (1280, 720)).shape == canvas.shape  # 0 = full size
    assert fit_to_screen(canvas, 1000, (1920, 1080)).shape[1] == 1000
    tall = np.zeros((2000, 800, 3), np.uint8)
    assert fit_to_screen(tall, None, (1920, 1080)).shape[0] <= 1080 * 0.86 + 1


def test_demo_views_fill_the_requested_size():
    from soac.demo import render_screen, render_simple

    frame = np.full((720, 1280, 3), 90, np.uint8)
    dets = np.array([[100, 200, 400, 500, 0.9, 0], [600, 100, 615, 118, 0.5, 2], [700, 90, 712, 120, 0.4, 3]], np.float32)
    names = ["car", "pedestrian", "traffic sign", "traffic light"]
    for size in ((1920, 1080), (1366, 768), (1280, 720)):
        for n in (1, 2, 3):
            simple = render_simple(frame, [dets] * n, [names] * n, [f"model {i}" for i in range(n)], [20.0] * n, [{"size_mb": 2.9, "AP_small": 0.115, "mAP": 0.24}] * n, size)
            detail = render_screen(frame, [dets] * n, [names] * n, [(f"model {i}", "sub") for i in range(n)], [20.0] * n, size, "note")
            assert simple.shape == detail.shape == (size[1], size[0], 3)
    empty = np.zeros((0, 6), np.float32)
    assert render_simple(frame, [empty, empty], [names] * 2, ["a", "b"], [None, None], None, (1366, 768)).shape == (768, 1366, 3)


# --------------------------------------------------------------------------------------- co-design
def test_pareto_and_budgeted_choice():
    assert pareto_front([("a", 10, 0.30), ("b", 20, 0.25), ("c", 30, 0.40), ("d", 5, 0.10)]) == {"d", "a", "c"}
    models = {k: {"variant": k, "precision": "int8", "imgsz": 640} for k in ("base", "fast", "accurate")}
    evals = {"base": {"all": {"AP_small": 0.20, "mAP": 0.30}}, "fast": {"all": {"AP_small": 0.15, "mAP": 0.25}}, "accurate": {"all": {"AP_small": 0.26, "mAP": 0.33}}}

    def b(ms):
        return {"e2e": {"p95": ms, "median": ms}, "fps_e2e": 1000 / ms, "size_mb": 3.0, "peak_rss_mb": 100.0}

    bench = {"base": b(100.0), "fast": b(40.0), "accurate": b(70.0)}
    r = codesign_profile({"budget": {"relative_to_baseline": 0.8}}, models, evals, bench, "base")
    assert r["budget_ms"] == pytest.approx(80.0) and r["recommended"] == "accurate" and r["recommended_within_budget"]
    r = codesign_profile({"budget": {"ms": 50}}, models, evals, bench, "base")
    assert r["recommended"] == "fast"
    r = codesign_profile({"budget": {"ms": 10}}, models, evals, bench, "base")
    assert r["recommended"] == "fast" and not r["recommended_within_budget"]
