"""
mask_sam.py
-----------
SAM mask providers (neural segmentation for cluttered scenes).

* ``sam_auto`` - SAM Automatic Mask Generator ("segment everything").
* ``dino_sam`` - Grounding DINO finds boxes from a text prompt, SAM2
  (SAM1 fallback) segments each box - "Grounded-SAM-2".

Prompt-driven providers (``sam_box``, ``sam_points``, ``sam2_auto``) live
in ``mask_sam2.py``.

Example:
    provider = get_mask_provider("dino_sam", prompt="mug . screwdriver")
    masks = provider.get_masks(image_bgr)  # each (H, W) uint8, 255 = object

Setup (one time):
    pip install segment-anything torch torchvision
    pip install transformers accelerate pillow   # only for dino_sam

    Download ``sam_vit_b_01ec64.pth`` into the project root:
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
"""

import re
import unicodedata
import warnings
from pathlib import Path

import cv2
import numpy as np

from mask_base import MaskProvider, register_mask_provider

# transformers<=4.50 emitted `labels` (ints) from
# post_process_grounded_object_detection; >=4.51 emits `text_labels`.
# The call below already prefers `text_labels`, so silence the
# library-side FutureWarning (it comes from inside transformers,
# not from this file).
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=".*labels.*text_labels.*",
)
warnings.filterwarnings(
    "ignore", category=FutureWarning, module=".*grounding_dino.*"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAM_CHECKPOINT = str(PROJECT_ROOT / "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"

GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

# SAM CPU runs resize long images; detail is kept for small objects.
# 1024 keeps thin/transparent objects (toothbrush shaft ~20px) that 640
# would blur away. SAM1 vit_b on 1024px is ~2-3x slower on CPU but the
# recall gain (full screwdriver shaft, cap, toothbrush) is worth it.
AUTO_MAX_IMAGE_DIM = 1024
PROMPTED_MAX_IMAGE_DIM = 1024
# Grounding DINO follows its 1333-pixel long-side convention; boxes are
# scaled into SAM space afterwards.
DETECTOR_MAX_IMAGE_DIM = 1333

# AUTO filtering (areas are measured on the resized SAM image).
# MIN 800 (was 1500): at 1024px a thin toothbrush is ~8-10k px, the small
# clear cap ~3-5k; 1500 dropped cap fragments. Measured on Images/2.jpg.
MIN_MASK_AREA = 800
# Was 4: the test scene alone has 7+ objects (screwdriver, scissors,
# spray can, toothbrush+cap, wrench, pliers, cable). 4 guaranteed misses.
MAX_OBJECTS = 12
# Was 8 (64 prompts): a 20px-wide toothbrush falls between grid points.
# 16 (256 prompts) hits every object; CPU cost ~3-4x, acceptable once.
AUTO_POINTS_PER_SIDE = 16
# Was 0.88/0.92: transparent plastic has low predicted-IoU/stability and
# was never proposed. 0.80/0.85 matches SAM paper defaults for recall;
# the background-color + dedup stages below remove the extra junk.
SAM_IOU_THRESH = 0.80
SAM_STABILITY_THRESH = 0.85
AUTO_MAX_AREA_FRACTION = 0.60
AUTO_BORDER_LARGE_AREA_FRACTION = 0.08
AUTO_MIN_CONTAINMENT_OVERLAP = 0.80
AUTO_MIN_IOU = 0.50
# Mean per-pixel color distance (BGR channels summed) to the border-median
# background below which a proposal counts as background: cast shadows and
# table patches instead of objects. Measured on Images/2.jpg (green table,
# border median dist): background patch ~= 80, transparent toothbrush
# ~= 109, opaque tools 155-260. 90 keeps the toothbrush with margin on
# both sides; 100 nearly dropped it.
AUTO_BG_COLOR_DISTANCE = 90.0

# DINO + SAM prompting.
PROMPTED_MULTIMASK_OUTPUT = True
# The positive point sits above the box centre: DINO boxes can include a
# sliver of a touching object below the named target.
PROMPTED_POSITIVE_POINT_Y_FRACTION = 0.35

# Generic color words usable in prompts ("red mug" must look red).
COLOR_NAMES = (
    "black", "white", "gray", "grey", "red", "orange", "yellow", "green",
    "cyan", "blue", "purple", "pink", "brown",
)
COLOR_MASK_REJECT_FRACTION = 0.08


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_phrase(phrase: str) -> str:
    """Turn separators into plain prompt text (``black_jar`` -> ``black jar``)."""
    phrase = unicodedata.normalize("NFKC", phrase).lower()
    phrase = re.sub(r"[_-]+", " ", phrase)
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase.strip(" .,!?:;\t\r\n")


# Common multi-word / spaced variants users type for one object concept.
# Grounding DINO tokenises "tooth brush" as two words and grounds "brush"
# to any brush-like shape (screwdriver!); the single token "toothbrush"
# is far more discriminative. Likewise "pair of pliers" grounds "pair" to
# scissors' two finger holes. Canonicalising before detection fixes both
# reported failures without any model change.
PHRASE_CANONICAL = {
    "tooth brush": "toothbrush",
    "tooth brushes": "toothbrush",
    "pair of pliers": "pliers",
    "pairs of pliers": "pliers",
    "pair of plier": "pliers",
    "pair of scissors": "scissors",
    "pairs of scissors": "scissors",
    "spray can": "spray can",
    "screw driver": "screwdriver",
}
_LEADING_ARTICLE_RE = re.compile(r"^(a|an|the|one|some|any)\s+", re.IGNORECASE)
_PAIR_OF_RE = re.compile(r"^pairs?\s+of\s+", re.IGNORECASE)


def canonicalize_phrase(phrase: str) -> str:
    """Map user wording to the most DINO-discriminative form."""
    text = normalize_phrase(phrase)
    if text in PHRASE_CANONICAL:
        return PHRASE_CANONICAL[text]
    # "a pair of pliers" -> "pliers"; "the tooth brush" -> "toothbrush".
    text = _LEADING_ARTICLE_RE.sub("", text).strip()
    if text in PHRASE_CANONICAL:
        return PHRASE_CANONICAL[text]
    text2 = _PAIR_OF_RE.sub("", text).strip()
    if text2 in PHRASE_CANONICAL:
        return PHRASE_CANONICAL[text2]
    if text2 and text2 != text:
        text = text2
    # "pair(s) of" ANYWHERE hurts grounding ("red pair of pliers",
    # "red and green pair of plier"): DINO grounds "pair" to scissors'
    # two finger holes. Strip it, keep attributes + noun.
    text = re.sub(r"\bpairs?\s+of\s+", "", text).strip()
    if text in PHRASE_CANONICAL:
        return PHRASE_CANONICAL[text]
    # Singular -> plural for the tool nouns DINO knows best.
    text = re.sub(r"\bplier\b", "pliers", text)
    text = re.sub(r"\bscissor\b", "scissors", text)
    # "tooth brush" with extra adjectives keeps working:
    # "clear tooth brush" -> "clear toothbrush".
    text = re.sub(r"\btooth\s+brush(es)?\b", "toothbrush", text)
    text = re.sub(r"\bscrew\s+driver(s)?\b", "screwdriver", text)
    return text.strip()


def prompt_phrases(text_prompt: str) -> list:
    """Split a ``'mug . screwdriver'`` prompt into canonical phrases."""
    phrases = [canonicalize_phrase(part) for part in text_prompt.split(".")]
    return list(dict.fromkeys(part for part in phrases if part))


def requested_colors(phrase: str) -> list:
    """Explicit color words found in a normalized phrase."""
    tokens = set(normalize_phrase(phrase).split())
    colors = [color for color in COLOR_NAMES if color in tokens]
    if "grey" in colors:
        colors[colors.index("grey")] = "gray"
    return list(dict.fromkeys(colors))


def color_match_fraction(image_bgr: np.ndarray, mask: np.ndarray,
                         color: str) -> float:
    """Fraction of a mask core compatible with one color word.

    A broad attribute check: only rejects strong contradictions.
    """
    binary = (mask > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    core = cv2.erode(binary, kernel, iterations=1)
    if not np.any(core):
        core = binary
    if not np.any(core):
        return 0.0

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    pixels = core > 0

    if color == "black":
        compatible = value < 115
    elif color == "white":
        compatible = (value > 155) & (saturation < 105)
    elif color == "gray":
        compatible = (saturation < 85) & (value >= 45) & (value <= 210)
    elif color == "red":
        compatible = ((hue <= 10) | (hue >= 170)) & (saturation > 65) & (value > 45)
    elif color == "orange":
        compatible = (hue >= 5) & (hue <= 22) & (saturation > 65) & (value > 45)
    elif color == "yellow":
        compatible = (hue >= 18) & (hue <= 42) & (saturation > 60) & (value > 55)
    elif color == "green":
        compatible = (hue >= 35) & (hue <= 90) & (saturation > 45) & (value > 35)
    elif color == "cyan":
        compatible = (hue >= 80) & (hue <= 105) & (saturation > 45) & (value > 35)
    elif color == "blue":
        compatible = (hue >= 90) & (hue <= 140) & (saturation > 45) & (value > 35)
    elif color == "purple":
        compatible = (hue >= 125) & (hue <= 165) & (saturation > 45) & (value > 35)
    elif color == "pink":
        compatible = ((hue >= 145) | (hue <= 178)) & (saturation > 35) & (value > 80)
    elif color == "brown":
        compatible = ((hue >= 3) & (hue <= 28) & (saturation > 45)
                      & (value >= 25) & (value <= 190))
    else:
        return 1.0
    return float(np.mean(compatible[pixels]))


def verify_mask_attributes(image_bgr: np.ndarray, mask: np.ndarray,
                           phrase: str) -> bool:
    """Reject masks strongly contradicting explicit prompt colors."""
    colors = requested_colors(phrase)
    if not colors:
        return True
    for color in colors:
        fraction = color_match_fraction(image_bgr, mask, color)
        if fraction < COLOR_MASK_REJECT_FRACTION:
            print(f"    Rejected: mask contradicts requested color '{color}' "
                  f"({fraction:.2f})")
            return False
    return True


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def resize_for_inference(image_bgr: np.ndarray, max_dim: int) -> tuple:
    """Isotropically resize; return ``(image, x_scale, y_scale)``."""
    height, width = image_bgr.shape[:2]
    if max(height, width) <= max_dim:
        return image_bgr, 1.0, 1.0
    scale = float(max_dim) / max(height, width)
    resized = cv2.resize(
        image_bgr,
        (max(1, int(round(width * scale))),
         max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, resized.shape[1] / width, resized.shape[0] / height


def _scale_box(box, x_scale: float, y_scale: float,
               width: int, height: int) -> list:
    """Scale an xyxy box and clamp it to an image boundary."""
    x1, y1, x2, y2 = box
    return [
        max(0.0, min(float(width), x1 * x_scale)),
        max(0.0, min(float(height), y1 * y_scale)),
        max(0.0, min(float(width), x2 * x_scale)),
        max(0.0, min(float(height), y2 * y_scale)),
    ]


def _to_source_size(mask: np.ndarray, source_shape: tuple) -> np.ndarray:
    """Resize a binary mask back to source resolution."""
    source_h, source_w = int(source_shape[0]), int(source_shape[1])
    if mask.shape[:2] != (source_h, source_w):
        mask = cv2.resize(mask, (source_w, source_h),
                          interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# Model loading (lazy: only when a SAM provider is actually used)
# ---------------------------------------------------------------------------

def load_sam(device: str):
    """Load classic SAM (vit_b) and return ``(sam, device)``."""
    import os
    import sys

    try:
        from segment_anything import sam_model_registry
    except ImportError:
        print("ERROR: segment-anything is not installed.")
        print(f"  Python executable: {sys.executable}")
        print("  Install it with:  python -m pip install segment-anything")
        sys.exit(1)

    if not os.path.exists(SAM_CHECKPOINT):
        print(f"ERROR: SAM checkpoint not found at:\n  {SAM_CHECKPOINT}")
        print("Download sam_vit_b_01ec64.pth from:")
        print("  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")
        sys.exit(1)

    print(f"Loading SAM ({SAM_MODEL_TYPE}) on {device} ...")
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device)
    sam.eval()
    return sam


def load_gdino(device: str):
    """Load Grounding DINO from HuggingFace (auto-downloaded once).

    Works offline after the first download: on any network error the
    local HF cache is retried with ``local_files_only=True`` instead of
    failing. Set ``HF_HUB_OFFLINE=1`` to skip the network attempt
    entirely on machines that block huggingface.co.
    """
    import os as _os
    import sys

    try:
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor)
    except ImportError:
        print("ERROR: transformers is not installed.")
        print("  Run:  pip install transformers accelerate pillow")
        sys.exit(1)

    if _os.environ.get("GRASP_QUIET") != "1":
        print(f"Loading Grounding DINO ({GDINO_MODEL_ID}) ...")

    if _os.environ.get("HF_HUB_OFFLINE") == "1":
        if _os.environ.get("GRASP_QUIET") != "1":
            print("  (HF_HUB_OFFLINE=1: loading from local cache)")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                processor = AutoProcessor.from_pretrained(
                    GDINO_MODEL_ID, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    GDINO_MODEL_ID, local_files_only=True).to(device)
        except Exception as offline_exc:
            print(f"ERROR: weights not in local HF cache: {offline_exc}")
            sys.exit(1)
        model.eval()
        return processor, model
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                GDINO_MODEL_ID).to(device)
    except Exception as online_exc:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                processor = AutoProcessor.from_pretrained(
                    GDINO_MODEL_ID, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    GDINO_MODEL_ID, local_files_only=True).to(device)
            print("  [GDINO] network failed; loaded from local HF cache.")
        except Exception:
            print(f"ERROR: Grounding DINO weights '{GDINO_MODEL_ID}' could "
                  "not be loaded or downloaded. Internet is needed only "
                  "once - afterwards set HF_HUB_OFFLINE=1 to run offline. "
                  f"Original error: {online_exc}")
            sys.exit(1)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# AUTO mode: segment everything
# ---------------------------------------------------------------------------

def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.count_nonzero(first & second)
    union = np.count_nonzero(first | second)
    return float(intersection / union) if union else 0.0


def _touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or
                mask[:, 0].any() or mask[:, -1].any())


def _border_background_color(image_bgr: np.ndarray) -> np.ndarray:
    """Median BGR color of a thin image border (the table/background)."""
    height, width = image_bgr.shape[:2]
    strip = max(2, min(height, width) // 100)
    border = np.concatenate([
        image_bgr[:strip].reshape(-1, 3),
        image_bgr[-strip:].reshape(-1, 3),
        image_bgr[:, :strip].reshape(-1, 3),
        image_bgr[:, -strip:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _mean_color_distance(image_bgr: np.ndarray, segmentation: np.ndarray,
                         background: np.ndarray) -> float:
    """Mean per-pixel L1 color distance of a mask to the background color."""
    pixels = image_bgr[segmentation].astype(np.int32)
    return float(np.abs(pixels - background).sum(axis=1).mean()) if len(pixels) else 0.0


def filter_auto_masks(raw_masks: list, image_shape: tuple,
                      image_bgr: np.ndarray = None) -> list:
    """Keep whole-object proposals; drop background, parts, duplicates.

    When ``image_bgr`` is given, proposals whose mean color is close to the
    border background (shadows, table patches) are dropped as well.
    """
    height, width = image_shape[:2]
    image_area = height * width
    background = _border_background_color(image_bgr) if image_bgr is not None else None
    candidates = []

    for proposal in raw_masks:
        segmentation = proposal["segmentation"].astype(bool)
        area = int(segmentation.sum())
        fraction = area / image_area
        if area < MIN_MASK_AREA:
            continue
        if fraction > AUTO_MAX_AREA_FRACTION:
            continue
        if (fraction > AUTO_BORDER_LARGE_AREA_FRACTION and
                _touches_border(segmentation)):
            continue
        # Sparse background washes (SAM2 leaks spanning half the image
        # with 5% fill) pass the color check because they include object
        # pixels. Bbox fill separates them: tight tools fill 20-77% of
        # their bbox (scissors diagonal ~20%, spray can ~77%, toothbrush
        # ~65%, pliers ~40%), leaks fill <10%. Measured on Images/2.jpg.
        ys, xs = np.nonzero(segmentation)
        if len(xs) == 0:
            continue
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        fill = float(area) / max(1.0, float(bw * bh))
        if fill < 0.12:
            continue
        distance = None
        if background is not None:
            distance = _mean_color_distance(
                image_bgr, segmentation, background)
        candidates.append((area, proposal, segmentation, distance))

    # Drop background-colored proposals (shadows, table patches) - but only
    # when at least one clearly object-colored proposal exists. If everything
    # looks background-colored, the background estimate is unreliable (e.g.
    # a cropped object filling the whole border) and we keep the old result.
    if candidates and all(d is not None and d < AUTO_BG_COLOR_DISTANCE
                          for _, _, _, d in candidates):
        rejected_background = 0
    elif candidates and background is not None:
        rejected_background = sum(1 for _, _, _, d in candidates
                                  if d < AUTO_BG_COLOR_DISTANCE)
        candidates = [item for item in candidates
                      if item[3] >= AUTO_BG_COLOR_DISTANCE]
    else:
        rejected_background = 0

    if rejected_background:
        print(f"  [SAM] Rejected {rejected_background} background-colored "
              "proposal(s).")

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept = []
    for area, proposal, segmentation, _distance in candidates:
        duplicate = False
        for kept_area, _, kept_mask in kept:
            intersection = np.count_nonzero(segmentation & kept_mask)
            smaller = min(area, kept_area)
            containment = intersection / smaller if smaller else 0.0
            if (containment >= AUTO_MIN_CONTAINMENT_OVERLAP or
                    _mask_iou(segmentation, kept_mask) >= AUTO_MIN_IOU):
                duplicate = True
                break
        if not duplicate:
            kept.append((area, proposal, segmentation))
            if MAX_OBJECTS is not None and len(kept) >= MAX_OBJECTS:
                break

    print(f"  [SAM] Kept {len(kept)} object mask(s) after filtering.")
    return [seg.astype(np.uint8) * 255 for _, _, seg in kept]


def run_auto(image_bgr: np.ndarray, sam, generator=None) -> list:
    """Run SAM's automatic mask generator on a (possibly resized) image."""
    from segment_anything import SamAutomaticMaskGenerator

    if generator is None:
        generator = SamAutomaticMaskGenerator(
            sam,
            points_per_side=AUTO_POINTS_PER_SIDE,
            pred_iou_thresh=SAM_IOU_THRESH,
            stability_score_thresh=SAM_STABILITY_THRESH,
            min_mask_region_area=MIN_MASK_AREA,
            crop_n_layers=0,
        )
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    print(f"  [SAM] Generator on {image_rgb.shape[1]}x{image_rgb.shape[0]} ...")
    raw_masks = generator.generate(image_rgb)
    print(f"  [SAM] {len(raw_masks)} raw proposal(s).")
    return filter_auto_masks(raw_masks, image_bgr.shape, image_bgr=image_bgr)


# ---------------------------------------------------------------------------
# PROMPTED mode: Grounding DINO boxes + SAM
# ---------------------------------------------------------------------------

def detect_boxes_for_phrase(image_bgr: np.ndarray, phrase: str,
                            processor, gdino_model, device: str,
                            box_threshold: float, text_threshold: float,
                            max_candidates: int) -> list:
    """Run Grounding DINO once; return ``[(score, box, label)]``.

    The DINO text query uses the canonicalised phrase (``tooth brush``
    -> ``toothbrush``); the returned label keeps that canonical form so
    the debug figure shows what was actually queried.
    """
    import inspect

    import torch
    from PIL import Image as PILImage

    query = canonicalize_phrase(phrase)
    if not query:
        query = normalize_phrase(phrase)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=PILImage.fromarray(image_rgb),
                       text=query + ".",
                       return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = gdino_model(**inputs)

    height, width = image_bgr.shape[:2]
    post_process = processor.post_process_grounded_object_detection
    parameters = inspect.signature(post_process).parameters
    kwargs = {"target_sizes": [(height, width)]}
    if "box_threshold" in parameters:
        kwargs["box_threshold"] = box_threshold
    elif "threshold" in parameters:
        kwargs["threshold"] = box_threshold
    if "text_threshold" in parameters:
        kwargs["text_threshold"] = text_threshold

    with warnings.catch_warnings():
        # transformers' GroundingDINO processor emits:
        # FutureWarning: The key `labels` ... Use `text_labels` ...
        # It comes from *inside* post_process, so the whole call must
        # be wrapped (wrapping only the .get() below does nothing).
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        results = post_process(outputs, inputs.input_ids, **kwargs)[0]
    boxes = results["boxes"].cpu().numpy().tolist()
    scores = results["scores"].cpu().numpy().tolist()
    # Prefer string labels; fall back to int ids on old transformers.
    # .get() itself is warning-free; kept outside the wrapper.
    labels = results.get("text_labels", results.get("labels", []))

    detections = sorted(zip(scores, boxes, labels), reverse=True,
                        key=lambda item: item[0])
    kept = []
    for score, box, label in detections:
        if any(_box_overlap(box, prev) >= 0.80 for _, prev, _ in kept):
            continue
        kept.append((score, box, label))
        if max_candidates is not None and len(kept) >= max_candidates:
            break

    print(f"    Prompt '{phrase}': {len(boxes)} detection(s), "
          f"{len(kept)} retained")
    if len(kept) >= 2:
        gap = kept[0][0] - kept[1][0]
        if gap < 0.15:
            print(f"    Note: top-2 scores close ({kept[0][0]:.2f} vs "
                  f"{kept[1][0]:.2f}); keeping both. If the wrong object "
                  "is on top, re-run with visual attributes, e.g. "
                  "'clear toothbrush' or 'red and blue pliers'.")
    return kept


def _box_overlap(first, second) -> float:
    """Intersection over the smaller box (duplicate suppression)."""
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    first_area = max(1.0, (first[2] - first[0]) * (first[3] - first[1]))
    second_area = max(1.0, (second[2] - second[0]) * (second[3] - second[1]))
    return float(intersection / min(first_area, second_area))


def _prompt_point_for_box(box: list) -> np.ndarray:
    """Positive point above the box centre (avoids touching objects below)."""
    x1, y1, x2, y2 = [float(value) for value in box]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return np.asarray(
        [[0.5 * (x1 + x2), y1 + PROMPTED_POSITIVE_POINT_Y_FRACTION * (y2 - y1)]],
        dtype=np.float32,
    )


def _predict_boxes(sam, image_bgr: np.ndarray, boxes: list) -> list:
    """Predict SAM masks for boxes; keep every candidate per box."""
    import torch

    from segment_anything import SamPredictor

    predictor = SamPredictor(sam)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        predictor.set_image(image_rgb)
        box_tensor = torch.as_tensor(boxes, dtype=torch.float32,
                                     device=sam.device)
        transformed = predictor.transform.apply_boxes_torch(
            box_tensor, image_rgb.shape[:2])
        point_tensor = torch.as_tensor(
            np.stack([_prompt_point_for_box(box) for box in boxes]),
            dtype=torch.float32, device=sam.device)
        point_tensor = predictor.transform.apply_coords_torch(
            point_tensor, image_rgb.shape[:2])
        label_tensor = torch.ones(point_tensor.shape[:2], dtype=torch.int64,
                                  device=sam.device)
        mask_predictions, scores, _ = predictor.predict_torch(
            point_coords=point_tensor,
            point_labels=label_tensor,
            boxes=transformed,
            multimask_output=PROMPTED_MULTIMASK_OUTPUT,
        )
    mask_predictions = mask_predictions.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    return [
        [((mask > 0).astype(np.uint8) * 255, float(score))
         for mask, score in zip(mask_predictions[i], scores[i])]
        for i in range(len(boxes))
    ]


def _point_covered(mask: np.ndarray, point: tuple, radius: int = 4) -> float:
    height, width = mask.shape[:2]
    x = max(0, min(width - 1, int(round(point[0]))))
    y = max(0, min(height - 1, int(round(point[1]))))
    patch = mask[max(0, y - radius):y + radius + 1,
                 max(0, x - radius):x + radius + 1]
    return float(np.mean(patch > 0)) if patch.size else 0.0


def _select_candidate(candidates: list, box: list) -> np.ndarray:
    """Pick the candidate following the prompted box best.

    Terms: SAM predicted-IoU, positive-point coverage (does the mask
    contain the prompted point?), containment (how much of the mask lies
    inside the box?), centroid alignment to the prompt point, and box IoU
    (mask-vs-box rectangle overlap: penalises leaks outside the box and
    tiny fragments inside it). The old code added containment twice
    (0.19 + 0.05); the second term is now a true box IoU, which is what
    separates a tight thin-object mask (toothbrush) from a background
    leak with the same containment.
    """
    height, width = np.asarray(candidates[0][0]).shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
    y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
    positive = _prompt_point_for_box(box)[0]
    diagonal = max(1.0, float(np.hypot(x2 - x1, y2 - y1)))
    box_area = max(1.0, (x2 - x1) * (y2 - y1))

    best, best_score = None, -1.0
    for mask, sam_score in candidates:
        binary = np.asarray(mask) > 0
        area = int(np.count_nonzero(binary))
        if area == 0:
            continue
        inside = np.zeros_like(binary)
        inside[int(np.floor(y1)):int(np.ceil(y2)),
               int(np.floor(x1)):int(np.ceil(x2))] = True
        inter = int(np.count_nonzero(binary & inside))
        containment = inter / max(1, area)
        box_iou = inter / max(1.0, float(area + box_area - inter))
        ys, xs = np.nonzero(binary)
        centroid = np.asarray((float(np.mean(xs)), float(np.mean(ys))))
        alignment = float(np.exp(
            -np.linalg.norm(centroid - positive) / (0.65 * diagonal)))
        positive_frac = _point_covered(mask, positive)
        score = (0.32 * float(sam_score) + 0.27 * positive_frac
                 + 0.19 * containment + 0.17 * alignment
                 + 0.05 * box_iou)
        if score > best_score:
            best, best_score = mask, score
    return best if best is not None else candidates[0][0]


def segment_prompted(sam, detector_img: np.ndarray, sam_img: np.ndarray,
                     text_prompt: str, processor, gdino_model, device: str,
                     box_threshold: float, text_threshold: float,
                     max_per_phrase: int, source_shape: tuple = None) -> tuple:
    """Detect at high resolution, segment scaled boxes, return SAM masks.

    Returns
    -------
    (masks, debug_detections) where ``masks`` is the list of accepted SAM
    masks (in ``sam_img`` resolution, as before) and ``debug_detections``
    is a list of dicts, one per Grounding DINO detection::

        {"box_source": [x1, y1, x2, y2],  # in source image pixels
         "box_sam": [...],               # in sam_img pixels (SAM prompt)
         "box_detector": [...],          # in detector_img pixels (raw DINO)
         "phrase": str, "score": float, "label": str, "kept": bool}

    ``source_shape`` is ``(H, W)`` of the original image. When omitted,
    ``box_source`` falls back to detector coordinates (still useful for
    debugging, but not pixel-exact). ``kept`` is True when a SAM mask was
    accepted for that detection.
    """
    phrases = prompt_phrases(text_prompt)
    sam_h, sam_w = sam_img.shape[:2]
    detector_h, detector_w = detector_img.shape[:2]
    if source_shape is not None:
        src_h, src_w = int(source_shape[0]), int(source_shape[1])
    else:
        src_h, src_w = detector_h, detector_w

    jobs = []  # (sam_box, source_box, detector_box, phrase, score, label)
    for phrase in phrases:
        for score, box, label in detect_boxes_for_phrase(
                detector_img, phrase, processor, gdino_model, device,
                box_threshold, text_threshold, max_per_phrase):
            sam_box = _scale_box(box, sam_w / detector_w,
                                 sam_h / detector_h, sam_w, sam_h)
            source_box = _scale_box(box, src_w / detector_w,
                                    src_h / detector_h, src_w, src_h)
            jobs.append((sam_box, source_box, list(map(float, box)),
                         phrase, float(score), str(label)))
    if not jobs:
        return [], []

    print(f"  [SAM] Predicting {len(jobs)} box prompt(s)...")
    job_boxes = [job[0] for job in jobs]
    try:
        from mask_sam2 import predict_box_candidates
        all_candidates = predict_box_candidates(sam_img, job_boxes, sam1=sam)
    except ImportError:
        all_candidates = _predict_boxes(sam, sam_img, job_boxes)

    accepted = []
    kept_flags = [False] * len(jobs)
    for index, ((box, _source_box, _det_box, phrase, _score, _label),
                candidates) in enumerate(zip(jobs, all_candidates)):
        mask = _select_candidate(candidates, box)
        if int(np.count_nonzero(mask)) < MIN_MASK_AREA:
            print("    Skipping a detection: below MIN_MASK_AREA")
            continue
        if not verify_mask_attributes(sam_img, mask, phrase):
            continue
        accepted.append(mask)
        kept_flags[index] = True

    debug = [
        {"box_source": job[1], "box_sam": job[0], "box_detector": job[2],
         "phrase": job[3], "score": job[4], "label": job[5],
         "kept": kept_flags[i]}
        for i, job in enumerate(jobs)
    ]
    return accepted, debug


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

@register_mask_provider("sam_auto")
class SamAutoProvider(MaskProvider):
    """Segment everything with SAM's automatic mask generator."""

    def __init__(self):
        self._sam = None
        self._device = None

    def _ensure_loaded(self):
        if self._sam is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._sam = load_sam(self._device)

    def get_masks(self, image_bgr: np.ndarray) -> list:
        self._ensure_loaded()
        source_shape = image_bgr.shape[:2]
        sam_img, _, _ = resize_for_inference(image_bgr, AUTO_MAX_IMAGE_DIM)
        masks = run_auto(sam_img, self._sam)
        return [_to_source_size(mask, source_shape) for mask in masks]


@register_mask_provider("dino_sam")
class DinoSamProvider(MaskProvider):
    """Segment named objects: Grounding DINO boxes + SAM.

    Parameters
    ----------
    prompt : str
        Period-separated phrases, e.g. ``"mug . screwdriver"``.
        Spacing variants are canonicalised (``"tooth brush"`` ->
        ``"toothbrush"``, ``"pair of pliers"`` -> ``"pliers"``).
    box_threshold, text_threshold : float
        Grounding DINO thresholds (raise to be stricter). Defaults
        0.25/0.15: the old 0.40 filtered out the true transparent
        toothbrush (score 0.38) while keeping the screwdriver
        confuser (0.51). Lower thresholds keep both; the debug
        figure shows their scores so a descriptive re-prompt
        (``"clear toothbrush"``) can isolate the right one.
    max_objects : int
        Max instances kept per phrase. Default 3 (was 1): visually
        similar tools score close together, so top-1 is often the
        wrong object; top-3 keeps the right one with margin notes.
    """

    def __init__(self, prompt: str, box_threshold: float = 0.25,
                 text_threshold: float = 0.15, max_objects: int = 3):
        if not prompt or not prompt.strip():
            raise ValueError("dino_sam provider requires a text prompt")
        self.prompt = prompt
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.max_objects = int(max_objects)
        self._loaded = False
        self._sam = None
        self._processor = None
        self._gdino = None
        self._device = None
        # Debugging info from the last get_masks() call: DINO boxes in
        # source pixels + which ones produced a kept SAM mask. Consumed
        # by pipeline.run_generic_pipeline to draw the GDINO|S AM figure.
        # Format: {"detections": [...], "prompt": str}
        # Each detection: {"box_source", "box_sam", "box_detector",
        #                  "phrase", "score", "label", "kept"}.
        self.last_debug = {"detections": [], "prompt": prompt}

    def _ensure_loaded(self):
        if self._loaded:
            return
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        # Prefer SAM2 (Grounded-SAM-2); fall back to SAM1 when its
        # weights cannot be loaded (e.g. offline, never downloaded).
        try:
            from mask_sam2 import load_sam2

            load_sam2()
            print("  [dino_sam] segmenter: SAM2 (Grounded-SAM-2)")
        except Exception:
            self._sam = load_sam(self._device)
        self._processor, self._gdino = load_gdino(self._device)
        self._loaded = True

    def get_detection_debug(self) -> dict:
        """Return DINO-vs-SAM debug info from the last ``get_masks`` call."""
        return getattr(self, "last_debug",
                        {"detections": [], "prompt": self.prompt})

    def get_masks(self, image_bgr: np.ndarray) -> list:
        self._ensure_loaded()
        source_shape = image_bgr.shape[:2]
        detector_img, _, _ = resize_for_inference(
            image_bgr, DETECTOR_MAX_IMAGE_DIM)
        sam_img, _, _ = resize_for_inference(image_bgr,
                                             PROMPTED_MAX_IMAGE_DIM)
        result = segment_prompted(
            self._sam, detector_img, sam_img, self.prompt,
            self._processor, self._gdino, self._device,
            self.box_threshold, self.text_threshold, self.max_objects,
            source_shape=source_shape,
        )
        # segment_prompted now returns (masks, debug); stay tolerant to
        # older patched copies that still return just a mask list.
        if isinstance(result, tuple) and len(result) == 2:
            masks, debug = result
        else:  # pragma: no cover - backward compatibility
            masks, debug = result, []
        self.last_debug = {"detections": list(debug), "prompt": self.prompt}
        return [_to_source_size(mask, source_shape) for mask in masks]
