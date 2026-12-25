"""Live side-by-side demo: the same frame through two or three models, with small objects made visible.

Each panel shows one model's detections, its measured per-frame time, and a strip of magnified crops of
the smallest detected signs and lights - the objects this project is about and the ones nobody can see
in a 720p frame from the back of a room.

    python run.py demo --preset quick                       # presentation view: original model vs ours
    python run.py demo --preset quick --detail              # analysis view: three models + magnified small objects
    python run.py demo --preset quick --source drive.mp4    # a dashcam video
    python run.py demo --preset quick --source 0            # webcam
    python run.py demo --preset quick --no-show --save demo.mp4   # headless (Colab)

The window opens full screen and the layout is built for the screen's size (three models: a 2 x 2
grid whose fourth cell shows every model's magnified small detections).

Keys: q / Esc quit, space pause, s save a snapshot, f full screen on/off.  --width N opens a window instead.
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .common import log

# BGR colours per class index (blue, orange, aqua, yellow, then spare hues) - identity only.
CLASS_BGR = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238), (23, 138, 0), (226, 76, 106), (71, 70, 236)]
INK, MUTED, PANEL_BG = (25, 25, 25), (102, 102, 102), (255, 255, 255)
SMALL_AREA = 32.0**2
FONT = cv2.FONT_HERSHEY_SIMPLEX
SHORT_NAMES = {"traffic sign": "sign", "traffic light": "light"}


def _text(img, text, org, scale=0.5, color=INK, thick=1):
    # OpenCV's built-in fonts are ASCII only
    text = text.replace("·", "|").replace("×", "x").encode("ascii", "replace").decode()
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_detections(frame_bgr: np.ndarray, dets: np.ndarray, names, out_w: int, k: float = 1.0, scores: bool = True) -> np.ndarray:
    """Resize the frame to out_w and draw boxes; small objects get a heavier outline and a white ring."""
    h, w = frame_bgr.shape[:2]
    s = out_w / w
    img = cv2.resize(frame_bgr, (out_w, int(round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    for x1, y1, x2, y2, score, c in dets:
        c = int(c)
        col = CLASS_BGR[c % len(CLASS_BGR)]
        small = (x2 - x1) * (y2 - y1) < SMALL_AREA
        p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
        if small:
            cv2.rectangle(img, (p1[0] - 2, p1[1] - 2), (p2[0] + 2, p2[1] + 2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, p1, p2, col, 2 if small else 1, cv2.LINE_AA)
        if not small:
            label = f"{names[c]} {score:.2f}" if scores else SHORT_NAMES.get(names[c], names[c])
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.38 * k, 1)
            y = max(p1[1], th + 4)
            cv2.rectangle(img, (p1[0], y - th - 4), (p1[0] + tw + 4, y), col, -1)
            _text(img, label, (p1[0] + 2, y - 3), 0.38 * k, (255, 255, 255))
    return img


def zoom_strip(frame_bgr: np.ndarray, dets: np.ndarray, names, out_w: int, tile: int = 72, max_tiles: int = 8,
               caption: str = "smallest detections, magnified:", x0: int = 215) -> np.ndarray:
    """Magnified crops of the smallest detections (smallest first), with class and confidence."""
    strip = np.full((tile + 22, out_w, 3), 255, np.uint8)
    if caption:
        _text(strip, caption, (6, 14), 0.4, MUTED)
    if not len(dets):
        return strip
    area = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
    order = [i for i in np.argsort(area) if area[i] < SMALL_AREA][:max_tiles]
    H, W = frame_bgr.shape[:2]
    x = x0
    for i in order:
        x1, y1, x2, y2, score, c = dets[i]
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.9 + 4
        a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
        c2, d = int(min(cx + half, W)), int(min(cy + half, H))
        if c2 - a < 2 or d - b < 2 or x + tile + 4 > out_w:
            continue
        crop = cv2.resize(frame_bgr[b:d, a:c2], (tile, tile), interpolation=cv2.INTER_CUBIC)
        col = CLASS_BGR[int(c) % len(CLASS_BGR)]
        cv2.rectangle(crop, (0, 0), (tile - 1, tile - 1), col, 2)
        strip[20 : 20 + tile, x : x + tile] = crop
        _text(strip, f"{names[int(c)].replace('traffic ', '')[:7]} {score:.2f}", (x, 14), 0.36, INK)
        x += tile + 8
    return strip


def _stats_text(dets: np.ndarray, ms: float | None) -> str:
    n_small = int(((dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]) < SMALL_AREA).sum()) if len(dets) else 0
    right = f"{len(dets)} objects, {n_small} small"
    if ms is not None:
        right = f"{ms:.1f} ms  ({1000.0 / max(ms, 1e-6):.0f} FPS)   " + right
    return right


def render_panel(frame_bgr: np.ndarray, dets: np.ndarray, names, title: str, subtitle: str, ms: float | None, out_w: int = 640,
                 k: float = 1.0, strip: bool = True, tile: int = 72) -> np.ndarray:
    """One model's column: header, annotated frame and (optionally) the magnified strip. k scales the text."""
    body = draw_detections(frame_bgr, dets, names, out_w, k)
    head = np.full((int(58 * k), out_w, 3), 255, np.uint8)
    _text(head, title, (8, int(22 * k)), 0.62 * k, INK, 2)
    _text(head, subtitle, (8, int(44 * k)), 0.44 * k, MUTED)
    right = _stats_text(dets, ms)
    (tw, _), _ = cv2.getTextSize(right, FONT, 0.46 * k, 1)
    _text(head, right, (out_w - tw - 8, int(44 * k)), 0.46 * k, INK)
    parts = [head, body]
    if strip:
        parts.append(zoom_strip(frame_bgr, dets, names, out_w, tile=tile))
    return np.vstack(parts)


def compose(panels: list, footer: str = "") -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    cols = []
    for i, p in enumerate(panels):
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)])
        cols.append(p)
        if i < len(panels) - 1:
            cols.append(np.full((h, 6, 3), 235, np.uint8))
    img = np.hstack(cols)
    if footer:
        bar = np.full((26, img.shape[1], 3), 255, np.uint8)
        _text(bar, footer, (8, 18), 0.42, MUTED)
        img = np.vstack([img, bar])
    return img


SCREEN_BG, CARD_GAP, FOOT_H = (40, 40, 40), 8, 30
KEYS_HINT = "keys:  q quit   space pause   s snapshot   f full screen on/off"


def screen_layout(n: int) -> tuple[int, int, bool]:
    """(columns, rows, summary card?) for n models. Three models use a 2 x 2 grid whose fourth cell
    collects the magnified small detections of all three, which gives far larger pictures on a 16:9
    screen than three narrow panels in a row."""
    if n <= 2:
        return max(n, 1), 1, False
    if n == 3:
        return 2, 2, True
    if n == 4:
        return 2, 2, False
    return 3, -(-n // 3), False


def _summary_card(frame_bgr, dets_list, names_list, labels, ms_list, w: int, h: int, k: float) -> np.ndarray:
    card = np.full((h, w, 3), 255, np.uint8)
    _text(card, "Smallest detections, magnified", (10, int(24 * k)), 0.62 * k, INK, 2)
    top = int(36 * k)
    row_h = (h - top) // max(len(dets_list), 1)
    line = int(20 * k)
    tile = int(np.clip(row_h - line - 22 - 10, 40, 132))
    for i, dets in enumerate(dets_list):
        y = top + i * row_h
        cv2.line(card, (10, y), (w - 10, y), (225, 225, 225), 1)
        _text(card, labels[i][0], (10, y + line), 0.5 * k, INK, 1)
        right = _stats_text(dets, ms_list[i])
        (tw, _), _ = cv2.getTextSize(right, FONT, 0.44 * k, 1)
        _text(card, right, (w - tw - 10, y + line), 0.44 * k, MUTED)
        strip = zoom_strip(frame_bgr, dets, names_list[i], w - 20, tile=tile, max_tiles=12, caption="", x0=0)
        y0 = y + line + 6
        hh = min(strip.shape[0], h - y0)
        if hh > 0:
            card[y0 : y0 + hh, 10 : 10 + strip.shape[1]] = strip[:hh]
    return card


def render_screen(frame_bgr: np.ndarray, dets_list: list, names_list: list, labels: list, ms_list: list, size: tuple[int, int], footer: str = "") -> np.ndarray:
    """All models on one canvas of exactly size = (width, height), laid out to fill it."""
    W, H = int(size[0]), int(size[1])
    n = len(dets_list)
    cols, rows, summary = screen_layout(n)
    fh, fw = frame_bgr.shape[:2]
    cell_w = (W - CARD_GAP * (cols + 1)) // cols
    cell_h = (H - FOOT_H - CARD_GAP * (rows + 1)) // rows
    k = float(np.clip(cell_w / 640.0, 0.8, 1.5))
    head_h = int(58 * k)
    with_strip = rows == 1
    min_strip = (72 + 22) if with_strip else 0
    panel_w = int(max(160, min(cell_w, (cell_h - head_h - min_strip) * fw / fh)))
    img_h = int(round(fh * panel_w / fw))
    tile = int(np.clip(cell_h - head_h - img_h - 22, 72, 150)) if with_strip else 72
    cards = [render_panel(frame_bgr, dets_list[i], names_list[i], labels[i][0], labels[i][1], ms_list[i], panel_w, k, with_strip, tile) for i in range(n)]
    ph = max(c.shape[0] for c in cards)
    if summary:
        cards.append(_summary_card(frame_bgr, dets_list, names_list, labels, ms_list, panel_w, ph, k))
    canvas = np.full((H, W, 3), SCREEN_BG, np.uint8)
    block_w = cols * panel_w + CARD_GAP * (cols - 1)
    block_h = rows * ph + CARD_GAP * (rows - 1)
    x0 = max(0, (W - block_w) // 2)
    y0 = max(0, (H - FOOT_H - block_h) // 2)
    for i, c in enumerate(cards):
        r, col = divmod(i, cols)
        x, y = x0 + col * (panel_w + CARD_GAP), y0 + r * (ph + CARD_GAP)
        hh, ww = min(c.shape[0], H - y), min(c.shape[1], W - x)
        if hh > 0 and ww > 0:
            canvas[y : y + hh, x : x + ww] = c[:hh, :ww]
    _text(canvas, footer, (x0 + 2, H - 10), 0.45, (190, 190, 190))
    (tw, _), _ = cv2.getTextSize(KEYS_HINT, FONT, 0.45, 1)
    _text(canvas, KEYS_HINT, (max(x0, x0 + block_w - tw - 2), H - 10), 0.45, (190, 190, 190))
    return canvas


def _fit_scale(text: str, scale: float, thick: int, max_w: int) -> float:
    w = cv2.getTextSize(text.encode("ascii", "replace").decode(), FONT, scale, thick)[0][0]
    return scale if w <= max_w else scale * max_w / w


def _stat(card, label: str, value: str, x: int, y: int, k: float, max_w: int) -> None:
    _text(card, label, (x, y), _fit_scale(label, 0.46 * k, 1, max_w), MUTED)
    _text(card, value, (x, y + int(34 * k)), _fit_scale(value, 0.95 * k, 2, max_w), INK, 2)


def render_simple(frame_bgr: np.ndarray, dets_list: list, names_list: list, titles: list, ms_list: list, facts: list | None, size: tuple[int, int], note: str = "") -> np.ndarray:
    """The presentation view: one large picture per model with a plain title, and three numbers under it
    (time per frame, file size, measured accuracy when known). Nothing else."""
    W, H = int(size[0]), int(size[1])
    n = len(dets_list)
    fh, fw = frame_bgr.shape[:2]
    cell_w = (W - CARD_GAP * (n + 1)) // n
    k = float(np.clip(cell_w / 640.0, 0.8, 1.6))
    head_h, stat_h = int(46 * k), int(92 * k)
    avail_h = H - FOOT_H - 2 * CARD_GAP
    panel_w = int(max(160, min(cell_w, (avail_h - head_h - stat_h) * fw / fh)))
    cards = []
    for i in range(n):
        head = np.full((head_h, panel_w, 3), 255, np.uint8)
        _text(head, titles[i], (10, int(31 * k)), 0.8 * k, INK, 2)
        body = draw_detections(frame_bgr, dets_list[i], names_list[i], panel_w, k, scores=False)
        stats = np.full((stat_h, panel_w, 3), 255, np.uint8)
        f = (facts[i] if facts and i < len(facts) else None) or {}
        cols = [("time per frame (live)", "-" if ms_list[i] is None else f"{ms_list[i]:.0f} ms")]
        if f.get("size_mb") is not None:
            cols.append(("file size", f"{f['size_mb']:.1f} MB"))
        if f.get("AP_small") is not None:
            cols.append(("small objects (test set)", f"{100 * f['AP_small']:.1f} AP"))
        if f.get("mAP") is not None:
            cols.append(("all objects (test set)", f"{100 * f['mAP']:.1f} mAP"))
        step = (panel_w - 20) // len(cols)
        for j, (label, value) in enumerate(cols):
            _stat(stats, label, value, 12 + j * step, int(28 * k), k, step - 18)
        cards.append(np.vstack([head, body, stats]))
    ph = cards[0].shape[0]
    canvas = np.full((H, W, 3), SCREEN_BG, np.uint8)
    block_w = n * panel_w + CARD_GAP * (n - 1)
    x0, y0 = max(0, (W - block_w) // 2), max(0, (H - FOOT_H - ph) // 2)
    for i, c in enumerate(cards):
        x = x0 + i * (panel_w + CARD_GAP)
        hh, ww = min(c.shape[0], H - y0), min(c.shape[1], W - x)
        canvas[y0 : y0 + hh, x : x + ww] = c[:hh, :ww]
    # colour legend (boxes of small objects carry no text) and the keys
    x, y = x0 + 2, H - 10
    for ci, name in enumerate(names_list[0][:6]):
        cv2.rectangle(canvas, (x, y - 11), (x + 12, y + 1), CLASS_BGR[ci % len(CLASS_BGR)], -1)
        _text(canvas, name, (x + 18, y), 0.45, (210, 210, 210))
        x += 18 + cv2.getTextSize(name, FONT, 0.45, 1)[0][0] + 22
    right = (note + "     " if note else "") + "q quit   space pause   f full screen"
    (tw, _), _ = cv2.getTextSize(right, FONT, 0.45, 1)
    if x0 + block_w - tw - 2 > x:
        _text(canvas, right, (x0 + block_w - tw - 2, H - 10), 0.45, (170, 170, 170))
    return canvas


# ------------------------------------------------------------------------------------------- sources
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def frame_source(source, gt_images: list | None = None):
    """Yield BGR frames from a webcam index, a video file, an image folder / glob, or the validation list."""
    if source is None:
        files = list(gt_images or [])
    elif str(source).isdigit():
        files = None
    elif os.path.isdir(str(source)):
        files = sorted(f for f in glob.glob(os.path.join(str(source), "*")) if f.lower().endswith(IMG_EXT))
    elif any(ch in str(source) for ch in "*?"):
        files = sorted(glob.glob(str(source)))
    elif str(source).lower().endswith(IMG_EXT):
        files = [str(source)]
    else:
        files = None
    if files is not None:
        if not files:
            raise SystemExit(f"no images found for source {source!r}")
        for f in files:
            im = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if im is not None:
                yield im
        return
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source {source!r}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def _screen_size() -> tuple[int, int]:
    """Usable desktop size in the units windows are created in (Windows display scaling included)."""
    try:
        import ctypes

        u = ctypes.windll.user32
        w, h = int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    try:
        import tkinter

        r = tkinter.Tk()
        r.withdraw()
        size = (int(r.winfo_screenwidth()), int(r.winfo_screenheight()))
        r.destroy()
        return size
    except Exception:
        return 1366, 768


def fit_to_screen(canvas: np.ndarray, width: int | None = None, screen: tuple[int, int] | None = None) -> np.ndarray:
    """Shrink a picture for display only. width=None: fit the screen; width=0: full size; else that many pixels wide
    (never larger than the picture, and never taller than the screen)."""
    h, w = canvas.shape[:2]
    if width == 0:
        return canvas
    sw, sh = screen or _screen_size()
    scale = (width / w) if width else (0.96 * sw / w)
    scale = min(1.0, scale, 0.86 * sh / h)  # leave room for the title bar and the task bar
    if scale >= 0.999:
        return canvas
    return cv2.resize(canvas, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


WIN = "SOAC demo"
MAX_FRAME_W = 1280  # larger video frames are reduced to this width first (BDD100K itself is 1280 x 720)


def _set_window(size: tuple[int, int], fullscreen: bool) -> None:
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, int(size[0]), int(size[1]))
        cv2.moveWindow(WIN, 20, 20)


def source_fps(source) -> float | None:
    """Frame rate of a video file, or None for webcams, image folders and unreadable files."""
    if source is None or str(source).isdigit() or os.path.isdir(str(source)) or any(ch in str(source) for ch in "*?") or str(source).lower().endswith(IMG_EXT):
        return None
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    cap.release()
    return float(fps) if 1.0 <= fps <= 120.0 else None


def run_demo(detectors: list, labels: list, source=None, gt_images=None, conf: float = 0.25, show: bool = True, save: str | None = None, max_frames: int | None = None, panel_w: int = 640, fps_out: float | None = None, footer: str = "",
             display_w: int | None = None, detail: bool = True, facts: list | None = None, note: str = "") -> dict:
    """detectors: [OrtDetector]; labels: [(title, subtitle)]. Returns average milliseconds per model.

    detail=False is the presentation view (render_simple: big pictures, plain titles, three numbers);
    detail=True is the analysis view (render_screen: per-box scores and magnified small detections).

    The picture is laid out for the screen it is shown on and opens full screen (f switches to a window).
    display_w: None = full screen at the screen's size; N = a window N pixels wide (16:9). Without a
    display (show=False) the picture is 1920 x 1080, which is also the size of a saved video."""
    writer, ema, n = None, [None] * len(detectors), 0
    paused = False
    if show:
        sw, sh = _screen_size()
        size = (int(display_w), int(display_w * 9 / 16)) if display_w else (sw, sh)
        fullscreen = not display_w
    else:
        size, fullscreen = (int(display_w), int(display_w * 9 / 16)) if display_w else (1920, 1080), False
    window_open = False
    for frame in frame_source(source, gt_images):
        if frame.shape[1] > MAX_FRAME_W:
            frame = cv2.resize(frame, (MAX_FRAME_W, int(round(frame.shape[0] * MAX_FRAME_W / frame.shape[1]))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        dets_list = []
        for i, det in enumerate(detectors):
            dets, t = det(rgb, conf=conf)
            ms = t["pre"] + t["infer"] + t["post"]
            ema[i] = ms if ema[i] is None else 0.9 * ema[i] + 0.1 * ms
            dets_list.append(dets)
        names_list = [d.names for d in detectors]
        if detail or len(detectors) > 3:
            canvas = render_screen(frame, dets_list, names_list, labels, ema, size, footer)
        else:
            canvas = render_simple(frame, dets_list, names_list, [lab[0] for lab in labels], ema, facts, size, note)
        n += 1
        if save:
            if save.lower().endswith(IMG_EXT):
                cv2.imwrite(save if n == 1 else f"{Path(save).with_suffix('')}_{n:04d}{Path(save).suffix}", canvas)
            else:
                if writer is None:
                    fps = fps_out or source_fps(source) or 10.0  # a saved video plays at the speed of the source video
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas.shape[1], canvas.shape[0]))
                    if not writer.isOpened():
                        raise SystemExit(f"cannot write the video file {save!r} (is the folder writable and the name ending in .mp4?)")
                    log.info(f"recording to {save} at {fps:.0f} frames per second, {canvas.shape[1]}x{canvas.shape[0]}")
                writer.write(canvas)
                if not show and n % 100 == 0:
                    log.info(f"recorded {n} frames")
        if show:
            try:
                if not window_open:
                    _set_window(size, fullscreen)
                    window_open = True
                cv2.imshow(WIN, canvas)
                closed = False
                while True:
                    key = cv2.waitKey(1 if not paused else 50) & 0xFF
                    if key == ord(" "):
                        paused = not paused
                    if key == ord("s"):
                        cv2.imwrite(f"snapshot_{int(time.time())}.png", canvas)
                    if key == ord("f"):
                        fullscreen = not fullscreen
                        _set_window((int(size[0] * 0.8), int(size[1] * 0.8)), fullscreen)
                    try:  # the window's own close button
                        closed = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) == 0
                    except cv2.error:
                        closed = True
                    if key in (ord("q"), 27) or closed or not paused:
                        break
                if key in (ord("q"), 27) or closed:
                    break
            except cv2.error:
                log.warning("no display available: continuing without a window (use --save to keep the output)")
                show = False
        if max_frames and n >= max_frames:
            break
    if writer is not None:
        writer.release()
    if window_open:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    return {labels[i][0]: ema[i] for i in range(len(detectors))}
