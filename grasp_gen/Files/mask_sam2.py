"""
mask_sam2.py
------------
SAM2 providers (via HuggingFace ``transformers``) plus the shared
box/point prompt engine.

Providers
    sam2_auto           - SAM2 grid-point "segment everything".
    manually_detection  - interactive window for drawing a bounding box -> SAM2 segmentation.
    sam_box             - one explicit box per object  (SAM2 preferred, SAM1 fallback).
    sam_points          - one explicit point per object (SAM2 preferred, SAM1 fallback).

First use downloads ``facebook/sam2.1-hiera-small`` once (~180 MB, internet
required); everything afterwards runs offline. ``dino_sam`` in ``mask_sam.py``
uses the same engine, i.e. Grounded-SAM-2 whenever SAM2 is available.
"""

import contextlib
import os
import sys
import warnings

import cv2
import numpy as np

from mask_base import MaskProvider, register_mask_provider

SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"
# 8x8 (64 prompts): denser grids (10/12) were tried on the green-table
# scene and merged nearby tools across the uniform background into huge
# multi-object washes; 8 stays clean and fast. Transparent/thin objects
# missed at 8 are covered by sam_auto (SAM1 at 1024px, 16x16 grid).
AUTO_POINTS_PER_SIDE = 8
AUTO_CHUNK_PROMPTS = 16
# Runaway-object guard, same idea as SAM1's auto mode.
AUTO_MAX_AREA_FRACTION = 0.60

_cache = {}


@contextlib.contextmanager
def _quiet_hf():
    """Silence transformers' logger and warnings during model loading."""
    import transformers.utils.logging as hf_logging

    previous = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        hf_logging.set_verbosity(previous)


def load_sam2():
    """Load SAM2 (cached after first call); returns ``(model, processor, device)``."""
    if _cache.get("model") is not None:
        return _cache["model"], _cache["processor"], _cache["device"]

    try:
        import torch
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise RuntimeError(
            "transformers and torch are required for SAM2 "
            "(pip install transformers torch).") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    quiet = os.environ.get("GRASP_QUIET") == "1"
    if not quiet:
        print(f"Loading SAM2 ({SAM2_MODEL_ID}) on {device} ...")

    # 1. Try local cache first to ensure instant offline load without hanging
    try:
        with _quiet_hf():
            model = Sam2Model.from_pretrained(
                SAM2_MODEL_ID, local_files_only=True)
            processor = Sam2Processor.from_pretrained(
                SAM2_MODEL_ID, local_files_only=True)
        model.to(device)
        model.eval()
        _cache.update(model=model, processor=processor, device=device)
        return model, processor, device
    except Exception:
        pass

    if offline:
        raise RuntimeError(
            f"SAM2 weights '{SAM2_MODEL_ID}' not found in local HF cache (HF_HUB_OFFLINE=1)."
        )

    # 2. Try online download if not already cached
    try:
        with _quiet_hf():
            model = Sam2Model.from_pretrained(SAM2_MODEL_ID)
            processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
    except Exception as online_exc:
        raise RuntimeError(
            f"SAM2 weights '{SAM2_MODEL_ID}' could not be loaded or "
            "downloaded. Internet is needed only once - afterwards the "
            "model is cached (or set HF_HUB_OFFLINE=1 to force offline "
            f"use). Original error: {online_exc}") from online_exc

    model.to(device)
    model.eval()
    _cache.update(model=model, processor=processor, device=device)
    return model, processor, device


def sam2_available() -> bool:
    try:
        load_sam2()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# SAM2 prediction core
# ---------------------------------------------------------------------------

def _predict_sam2(image_bgr: np.ndarray, boxes=None, points=None):
    """One SAM2 forward pass.

    Returns ``(masks (N, 3, H, W) uint8*255, scores (N, 3))`` at source
    resolution - 3 candidates per prompt, like SAM1's multimask output.
    """
    import torch

    model, processor, device = load_sam2()
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    kwargs = {}
    if boxes is not None and len(boxes) > 0:
        kwargs["input_boxes"] = [[[float(x) for x in box] for box in boxes]]
    if points is not None and len(points) > 0:
        kwargs["input_points"] = [[[[float(x), float(y)]] for x, y in points]]
        kwargs["input_labels"] = [[[1] for _ in points]]

    inputs = processor(images=image_rgb, return_tensors="pt", **kwargs)
    if hasattr(inputs, "to"):
        inputs = inputs.to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    count = len(boxes) if boxes is not None else len(points)
    processed = processor.post_process_masks(
        outputs.pred_masks, inputs["original_sizes"])
    masks = processed[0].detach().cpu().numpy()
    masks = (masks > 0).astype(np.uint8) * 255  # (N, 3, H, W)
    assert masks.shape[0] == count
    scores = outputs.iou_scores[0].detach().cpu().numpy().reshape(count, 3)
    return masks, scores


def _sam2_point_candidates(image_bgr, points) -> list:
    """Candidates per point, processed in chunks to bound memory."""
    results = []
    for start in range(0, len(points), AUTO_CHUNK_PROMPTS):
        chunk = points[start:start + AUTO_CHUNK_PROMPTS]
        masks, scores = _predict_sam2(image_bgr, points=chunk)
        for i in range(len(chunk)):
            results.append([
                (masks[i, k], float(scores[i, k])) for k in range(3)
            ])
    return results


# ---------------------------------------------------------------------------
# SAM1 fallback (local ``sam_vit_b_01ec64.pth`` checkpoint)
# ---------------------------------------------------------------------------

def _load_sam1():
    if _cache.get("sam1") is None:
        import torch

        from mask_sam import load_sam

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _cache["sam1"] = load_sam(device)
    return _cache["sam1"]


def _sam1_box_candidates(image_bgr, boxes, sam1=None) -> list:
    from mask_sam import (PROMPTED_MAX_IMAGE_DIM, _predict_boxes,
                          _scale_box, _to_source_size, resize_for_inference)

    sam = sam1 if sam1 is not None else _load_sam1()
    sam_img, x_scale, y_scale = resize_for_inference(
        image_bgr, PROMPTED_MAX_IMAGE_DIM)
    sam_h, sam_w = sam_img.shape[:2]
    scaled = [_scale_box(box, x_scale, y_scale, sam_w, sam_h)
              for box in boxes]
    candidates = _predict_boxes(sam, sam_img, scaled)
    source_shape = image_bgr.shape[:2]
    return [
        [(_to_source_size(mask, source_shape), score)
         for mask, score in per_box]
        for per_box in candidates
    ]


def _sam1_point_candidates(image_bgr, points) -> list:
    import torch

    from mask_sam import (PROMPTED_MAX_IMAGE_DIM, _to_source_size,
                          resize_for_inference)
    from segment_anything import SamPredictor

    sam = _load_sam1()
    sam_img, x_scale, y_scale = resize_for_inference(
        image_bgr, PROMPTED_MAX_IMAGE_DIM)
    predictor = SamPredictor(sam)
    predictor.set_image(cv2.cvtColor(sam_img, cv2.COLOR_BGR2RGB))
    source_shape = image_bgr.shape[:2]
    results = []
    for x, y in points:
        coords = np.asarray([[x * x_scale, y * y_scale]], dtype=np.float32)
        labels = np.asarray([1], dtype=np.int32)
        with torch.inference_mode():
            masks, scores, _ = predictor.predict(
                coords, labels, multimask_output=True)
        results.append([
            (_to_source_size(mask, source_shape), float(score))
            for mask, score in zip(masks, scores)
        ])
    return results


# ---------------------------------------------------------------------------
# Engine-agnostic entry points (SAM2 preferred, SAM1 fallback)
# ---------------------------------------------------------------------------

def _coerce_box(value) -> list:
    if isinstance(value, str):
        parts = value.split(",")
    else:
        parts = list(value)
    if len(parts) != 4:
        raise ValueError(f"box needs 4 values x1,y1,x2,y2, got {value!r}")
    try:
        x1, y1, x2, y2 = (float(part) for part in parts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"box needs numeric values, got {value!r}") from exc
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError(f"box has no area: {value!r}")
    return [x1, y1, x2, y2]


def _coerce_boxes(value) -> list:
    if isinstance(value, (str, bytes)):
        value = [value]
    value = list(value)
    if len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        value = [value]
    return [_coerce_box(item) for item in value]


def _coerce_point(value) -> list:
    if isinstance(value, str):
        parts = value.split(",")
    else:
        parts = list(value)
    if len(parts) != 2:
        raise ValueError(f"point needs 2 values x,y, got {value!r}")
    try:
        x, y = (float(part) for part in parts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"point needs numeric values, got {value!r}") from exc
    return [x, y]


def predict_box_candidates(image_bgr, boxes, sam1=None,
                           prefer_sam2: bool = True) -> list:
    """One candidate list per box: ``[[(mask, score), ...], ...]``.

    Masks and boxes are in source image resolution. Tries SAM2 first,
    falls back to SAM1 (local checkpoint) when SAM2 is unavailable.
    """
    boxes = _coerce_boxes(boxes)
    if prefer_sam2:
        try:
            masks, scores = _predict_sam2(image_bgr, boxes=boxes)
            return [
                [(masks[i, k], float(scores[i, k])) for k in range(3)]
                for i in range(len(boxes))
            ]
        except Exception as exc:
            print(f"  [SAM] SAM2 unavailable ({type(exc).__name__}: "
                  f"{str(exc)[:100]}); falling back to SAM1.")
    return _sam1_box_candidates(image_bgr, boxes, sam1=sam1)


def predict_point_candidates(image_bgr, points, prefer_sam2: bool = True) -> list:
    """One candidate list per point: ``[[(mask, score), ...], ...]``."""
    points = [_coerce_point(point) for point in points]
    if prefer_sam2:
        try:
            return _sam2_point_candidates(image_bgr, points)
        except Exception as exc:
            print(f"  [SAM] SAM2 unavailable ({type(exc).__name__}: "
                  f"{str(exc)[:100]}); falling back to SAM1.")
    return _sam1_point_candidates(image_bgr, points)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

def _clamp_box(box: list, width: int, height: int) -> list:
    while isinstance(box, (list, tuple)) and len(box) == 1 and isinstance(box[0], (list, tuple)):
        box = box[0]
    x1, y1, x2, y2 = box
    return [
        max(0.0, min(float(width), x1)),
        max(0.0, min(float(height), y1)),
        max(0.0, min(float(width), x2)),
        max(0.0, min(float(height), y2)),
    ]


def _select_box_tkinter(image_bgr: np.ndarray,
                        window_title: str = "Select Object Bounding Box") -> list:
    """Interactive bounding box selector using Tkinter and Pillow.

    Universal GUI selector that works even when OpenCV is built headless
    (e.g. opencv-python-headless).
    """
    try:
        import tkinter as tk
        from PIL import Image, ImageTk
    except ImportError as exc:
        raise RuntimeError(
            "Neither OpenCV HighGUI nor Tkinter/Pillow is available for GUI selection. "
            "Please pass bounding box via --box x1,y1,x2,y2."
        ) from exc

    orig_h, orig_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    root = tk.Tk()
    root.title(window_title)
    root.attributes("-topmost", True)

    screen_w = max(640, root.winfo_screenwidth() - 120)
    screen_h = max(480, root.winfo_screenheight() - 160)
    scale = min(1.0, screen_w / orig_w, screen_h / orig_h)
    disp_w = max(1, int(round(orig_w * scale)))
    disp_h = max(1, int(round(orig_h * scale)))

    if scale < 1.0:
        disp_img = cv2.resize(image_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        disp_img = image_rgb

    pil_img = Image.fromarray(disp_img)
    tk_img = ImageTk.PhotoImage(pil_img)

    info_frame = tk.Frame(root, bg="#24292e", padx=10, pady=8)
    info_frame.pack(side=tk.TOP, fill=tk.X)
    info_label = tk.Label(
        info_frame,
        text="Click and drag with mouse to draw a box around the object. Press ENTER or click 'Confirm Selection' when done.",
        fg="#ffffff",
        bg="#24292e",
        font=("Arial", 10, "bold"),
    )
    info_label.pack()

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="cross", bg="#1a1a1a")
    canvas.pack(side=tk.TOP)
    canvas.create_image(0, 0, anchor="nw", image=tk_img)

    state = {
        "start_x": 0,
        "start_y": 0,
        "rect_id": None,
        "box": None,
        "confirmed": False,
    }

    def on_button_down(event):
        state["start_x"] = event.x
        state["start_y"] = event.y
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])
            state["rect_id"] = None
        state["rect_id"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#00FF00", width=2
        )

    def on_drag(event):
        if state["rect_id"] is not None:
            canvas.coords(
                state["rect_id"],
                state["start_x"], state["start_y"],
                event.x, event.y
            )

    def on_button_up(event):
        x1 = min(state["start_x"], event.x)
        y1 = min(state["start_y"], event.y)
        x2 = max(state["start_x"], event.x)
        y2 = max(state["start_y"], event.y)
        if (x2 - x1) >= 4 and (y2 - y1) >= 4:
            state["box"] = (x1, y1, x2, y2)
        else:
            state["box"] = None
            if state["rect_id"] is not None:
                canvas.delete(state["rect_id"])
                state["rect_id"] = None

    def confirm(event=None):
        if state["box"] is not None:
            state["confirmed"] = True
            root.destroy()
        else:
            info_label.config(text="Please draw a bounding box around the object first!")

    def clear(event=None):
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])
            state["rect_id"] = None
        state["box"] = None
        info_label.config(text="Box cleared. Click and drag to draw a new bounding box.")

    def cancel(event=None):
        state["confirmed"] = False
        root.destroy()

    canvas.bind("<ButtonPress-1>", on_button_down)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_button_up)

    root.bind("<Return>", confirm)
    root.bind("<KP_Enter>", confirm)
    root.bind("<space>", confirm)
    root.bind("<Escape>", cancel)
    root.bind("c", clear)
    root.bind("r", clear)

    btn_frame = tk.Frame(root, pady=8)
    btn_frame.pack(side=tk.BOTTOM, fill=tk.X)
    confirm_btn = tk.Button(
        btn_frame, text="Confirm Selection (Enter)", command=confirm,
        bg="#28a745", fg="white", font=("Arial", 10, "bold"), padx=12, pady=4
    )
    confirm_btn.pack(side=tk.LEFT, padx=15)

    clear_btn = tk.Button(
        btn_frame, text="Clear / Redraw ('c')", command=clear,
        bg="#ffc107", fg="black", font=("Arial", 10), padx=8, pady=4
    )
    clear_btn.pack(side=tk.LEFT, padx=5)

    cancel_btn = tk.Button(
        btn_frame, text="Cancel (Esc)", command=cancel,
        bg="#dc3545", fg="white", font=("Arial", 10), padx=8, pady=4
    )
    cancel_btn.pack(side=tk.RIGHT, padx=15)

    root.update_idletasks()
    win_w = root.winfo_width()
    win_h = root.winfo_height()
    pos_x = max(0, (root.winfo_screenwidth() - win_w) // 2)
    pos_y = max(0, (root.winfo_screenheight() - win_h) // 2)
    root.geometry(f"+{pos_x}+{pos_y}")

    root.mainloop()

    if state["confirmed"] and state["box"] is not None:
        bx1, by1, bx2, by2 = state["box"]
        orig_x1 = max(0.0, min(float(orig_w), bx1 / scale))
        orig_y1 = max(0.0, min(float(orig_h), by1 / scale))
        orig_x2 = max(0.0, min(float(orig_w), bx2 / scale))
        orig_y2 = max(0.0, min(float(orig_h), by2 / scale))
        if orig_x2 > orig_x1 and orig_y2 > orig_y1:
            box = [orig_x1, orig_y1, orig_x2, orig_y2]
            print(f"  [manually_detection] Bounding box selected: [x1={box[0]:.1f}, y1={box[1]:.1f}, x2={box[2]:.1f}, y2={box[3]:.1f}]")
            print("  [manually_detection] Forwarding bounding box to SAM2 for segmentation ...")
            return [box]

    return []


def select_boxes_interactive(image_bgr: np.ndarray,
                             window_name: str = "Select Object Bounding Box") -> list:
    """Open an interactive window for the user to draw a bounding box around the object.

    Tries OpenCV HighGUI first; if headless OpenCV is detected, seamlessly falls back
    to Tkinter GUI.
    """
    print("\n" + "=" * 65)
    print("MANUAL OBJECT DETECTION:")
    print("  1. A window has opened displaying your image.")
    print("  2. Click and drag with mouse to draw a box around the object.")
    print("  3. Press SPACE or ENTER (or click Confirm) to proceed.")
    print("  4. Press 'c' to cancel / redraw.")
    print("=" * 65 + "\n")

    opencv_gui_works = False
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.destroyWindow(window_name)
        opencv_gui_works = True
    except (cv2.error, Exception):
        opencv_gui_works = False

    if not opencv_gui_works:
        return _select_box_tkinter(image_bgr, window_title=window_name)

    # OpenCV HighGUI path
    box_coords = []
    drawing = False
    ix, iy = -1, -1
    clone = image_bgr.copy()

    def draw_box(event, x, y, flags, param):
        nonlocal ix, iy, drawing, clone
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                clone = image_bgr.copy()
                cv2.rectangle(clone, (ix, iy), (x, y), (0, 255, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            clone = image_bgr.copy()
            cv2.rectangle(clone, (ix, iy), (x, y), (0, 255, 0), 2)
            x1, x2 = sorted([ix, x])
            y1, y2 = sorted([iy, y])
            if (x2 - x1) > 5 and (y2 - y1) > 5:
                box_coords.clear()
                box_coords.append([x1, y1, x2, y2])

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, draw_box)

    while True:
        cv2.imshow(window_name, clone)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):  # ENTER or SPACE
            break
        elif key == ord('c'):  # Clear
            clone = image_bgr.copy()
            box_coords.clear()
        elif key == 27:  # ESC
            box_coords.clear()
            break

    cv2.destroyWindow(window_name)
    return box_coords


@register_mask_provider("manually_detection")
class ManuallyDetectionProvider(MaskProvider):
    """Segment object(s) by manual bounding box selection -> SAM2 neural segmentation."""

    def __init__(self, boxes=None, prefer_sam2: bool = True, window_title: str = None):
        self.boxes = _coerce_boxes(boxes) if boxes is not None else None
        self.prefer_sam2 = bool(prefer_sam2)
        self.window_title = window_title

    def get_masks(self, image_bgr: np.ndarray) -> list:
        from mask_sam import MIN_MASK_AREA, _select_candidate

        boxes = self.boxes
        if not boxes:
            win_name = self.window_title or "Select Object Bounding Box"
            boxes = select_boxes_interactive(image_bgr, window_name=win_name)
            if not boxes:
                raise ValueError("No bounding box was selected for manually_detection.")

        height, width = image_bgr.shape[:2]
        clamped = []
        for box in boxes:
            b = _clamp_box(box, width, height)
            if b[2] > b[0] and b[3] > b[1]:
                clamped.append(b)
            else:
                print(f"    Skipping degenerate/out-of-bounds box: {box}")
        if not clamped:
            raise ValueError(f"All {len(boxes)} box(es) were out of bounds.")

        print("  [manually_detection] Segmenting object with SAM2 ...")
        candidates_per_box = predict_box_candidates(
            image_bgr, clamped, prefer_sam2=self.prefer_sam2
        )
        masks = []
        for box, candidates in zip(clamped, candidates_per_box):
            mask = _select_candidate(candidates, box)
            if int(np.count_nonzero(mask > 0)) >= MIN_MASK_AREA:
                masks.append(mask)
        return masks


@register_mask_provider("sam_box")
class SamBoxProvider(MaskProvider):
    """Segment one object per explicit bounding box (image pixels)."""

    def __init__(self, boxes, prefer_sam2: bool = True):
        if boxes is None:
            raise ValueError(
                "sam_box provider requires boxes (x1,y1,x2,y2 in image pixels)")
        self.boxes = _coerce_boxes(boxes)
        self.prefer_sam2 = bool(prefer_sam2)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        from mask_sam import MIN_MASK_AREA, _select_candidate

        height, width = image_bgr.shape[:2]
        boxes = []
        for box in self.boxes:
            clamped = _clamp_box(box, width, height)
            if clamped[2] - clamped[0] >= 1 and clamped[3] - clamped[1] >= 1:
                boxes.append(clamped)
            else:
                print(f"    Skipping box outside the image: {box}")
        if not boxes:
            raise ValueError("sam_box: no valid boxes inside the image")

        print(f"  [SAM] Segmenting {len(boxes)} box prompt(s) ...")
        candidates = predict_box_candidates(
            image_bgr, boxes, prefer_sam2=self.prefer_sam2)
        masks = []
        for box, per_box in zip(boxes, candidates):
            if not per_box:
                continue
            mask = _select_candidate(per_box, box)
            if int(np.count_nonzero(mask)) < MIN_MASK_AREA:
                print("    Skipping a box: below MIN_MASK_AREA")
                continue
            masks.append(mask)
        return masks


def _select_point_candidate(candidates: list, point,
                            image_bgr: np.ndarray = None) -> np.ndarray or None:
    """Whole-object mask covering the point; reject runaway masks.

    SAM's predicted-IoU score often favours a well-cropped part over the
    whole object (a cube tile outscores the whole cube). Among candidates
    scoring at least half of the point's best score the largest wins,
    preferring object-colored masks over background-colored ones.
    """
    from mask_sam import (AUTO_BG_COLOR_DISTANCE, _border_background_color,
                          _mean_color_distance, _point_covered)

    eligible = []
    for mask, score in candidates:
        binary = np.asarray(mask) > 0
        if float(binary.mean()) > AUTO_MAX_AREA_FRACTION:
            continue
        if _point_covered(mask, point) < 0.5:
            continue
        eligible.append((binary, float(score)))
    if not eligible:
        return None
    best_score = max(score for _, score in eligible)
    strong = [binary for binary, score in eligible
              if score >= 0.5 * best_score]
    if image_bgr is not None and len(strong) > 1:
        background = _border_background_color(image_bgr)
        object_colored = [
            binary for binary in strong
            if _mean_color_distance(image_bgr, binary, background)
            >= AUTO_BG_COLOR_DISTANCE]
        if object_colored:
            strong = object_colored
    return (max(strong, key=np.count_nonzero).astype(np.uint8) * 255)


@register_mask_provider("sam_points")
class SamPointsProvider(MaskProvider):
    """Segment one object per explicit point (image pixels, label = object)."""

    def __init__(self, points, prefer_sam2: bool = True):
        if points is None:
            raise ValueError(
                "sam_points provider requires points (x,y in image pixels)")
        self.points = [_coerce_point(point) for point in points]
        self.prefer_sam2 = bool(prefer_sam2)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        height, width = image_bgr.shape[:2]
        points = []
        for x, y in self.points:
            if 0 <= x < width and 0 <= y < height:
                points.append((x, y))
            else:
                print(f"    Skipping point outside the image: ({x}, {y})")
        if not points:
            raise ValueError("sam_points: no valid points inside the image")

        print(f"  [SAM] Segmenting {len(points)} point prompt(s) ...")
        candidates = predict_point_candidates(
            image_bgr, points, prefer_sam2=self.prefer_sam2)
        masks = []
        for point, per_point in zip(points, candidates):
            mask = _select_point_candidate(per_point, point, image_bgr)
            if mask is None:
                print(f"    Skipping point {point}: no sane mask "
                      "(background point?)")
                continue
            masks.append(mask)
        return masks


@register_mask_provider("sam2_auto")
class Sam2AutoProvider(MaskProvider):
    """SAM2 automatic segmentation on a grid of positive points."""

    def __init__(self, points_per_side: int = AUTO_POINTS_PER_SIDE):
        self.points_per_side = int(points_per_side)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        from mask_sam import filter_auto_masks

        height, width = image_bgr.shape[:2]
        side = self.points_per_side
        step_x, step_y = width / side, height / side
        points = [
            ((i + 0.5) * step_x, (j + 0.5) * step_y)
            for j in range(side) for i in range(side)
        ]
        print(f"  [SAM2] Grid {side}x{side} = {len(points)} prompt(s) ...")
        candidates = _sam2_point_candidates(image_bgr, points)

        proposals = []
        for (x, y), per_point in zip(points, candidates):
            mask = _select_point_candidate(per_point, (x, y), image_bgr)
            if mask is None:
                continue
            proposals.append({"segmentation": mask > 0})
        return filter_auto_masks(proposals, image_bgr.shape, image_bgr=image_bgr)
