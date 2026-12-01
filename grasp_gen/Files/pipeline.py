"""
pipeline.py
-----------
End-to-end generic grasp pipeline.

Plugs any :class:`mask_base.MaskProvider` into the keypoint-based grasp
generator:

    provider = get_mask_provider("dino_sam", prompt="mug")
    results = generate_grasps_for_masks(image, provider.get_masks(image))

Coordinates are always in *source image pixels*.
"""

import csv
import math
import os
import re

import cv2
import numpy as np

from config import (
    BEST_GRASPS_DIVERSITY_ANGLE,
    BEST_GRASPS_DIVERSITY_DIST,
    BEST_GRASPS_MIN_WIDTH,
    BEST_GRASPS_TOP_K,
    GRASP_GEOMETRY_ANGLE_TOLERANCE,
    GRASP_PRUNE_ANGLE_THRESHOLD,
    GRASP_PRUNE_DISTANCE_THRESHOLD,
    MASK_CLEANUP_MODE,
    SKELETON_MIDDLE_POINTS_DIST,
    TARGET_IMAGE_SIZE,
    TARGET_OBJ_SIZE,
)
from grasp_utils import prune_grasps
from keypoint_generator import KeypointGeneration
from utils import angle_diff, calc_angle, distance, sanitize_mask


def build_keypoint_generator(
    angle_tolerance: float = GRASP_GEOMETRY_ANGLE_TOLERANCE,
    middle_points_dist: float = SKELETON_MIDDLE_POINTS_DIST,
) -> KeypointGeneration:
    """Return the geometric generator with one angular-tolerance knob."""
    if angle_tolerance < 0:
        raise ValueError("angle_tolerance must be non-negative")
    return KeypointGeneration(
        createSkeletonMap=False,
        debugMode=False,
        keypointLayout=False,
        layoutOnImg=False,
        orthogonalAngleThresh=angle_tolerance,
        angleWithCenterThresh=angle_tolerance,
        middlePointsDist=middle_points_dist,
        considerGripperValidity=False,
        validContourSizeThresh=20,
        minvalidPolyArea=200,
        verticesCandidateDensity=50,
        SkeletonOffset=5,
        polygonCreationEpsilon=0.005,
    )


def preprocess_image(original_img, crop_x, crop_y, crop_w, crop_h):
    """Crop, pad and resize so the object fills a 256x256 canvas.

    Returns ``(resized_img, padded_dim, pad_top, pad_left)``.
    """
    cropped_img = original_img[crop_y:crop_y + crop_h,
                               crop_x:crop_x + crop_w]

    max_crop_dim = max(crop_w, crop_h)
    padded_dim = int(max_crop_dim * (TARGET_IMAGE_SIZE / TARGET_OBJ_SIZE))

    pad_top = (padded_dim - crop_h) // 2
    pad_bottom = padded_dim - crop_h - pad_top
    pad_left = (padded_dim - crop_w) // 2
    pad_right = padded_dim - crop_w - pad_left

    padded_mask = cv2.copyMakeBorder(
        cropped_img,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=[255, 255, 255] if cropped_img.ndim == 3 else 255
    )
    resized_img = cv2.resize(
        padded_mask,
        (int(TARGET_IMAGE_SIZE), int(TARGET_IMAGE_SIZE)),
        interpolation=cv2.INTER_NEAREST
    )
    return resized_img, padded_dim, pad_top, pad_left


def backproject_keypoints(keypoints, scale, pad_left, pad_top, crop_x, crop_y):
    """Map grasp keypoints from 256 space to source image coordinates.

    Returns a list of ``(cx, cy, theta, w)``.
    """
    grasps = []
    for p1_raw, p2_raw in keypoints:
        p1_padded = (p1_raw[0] * scale, p1_raw[1] * scale)
        p2_padded = (p2_raw[0] * scale, p2_raw[1] * scale)

        p1_crop = (p1_padded[0] - pad_left, p1_padded[1] - pad_top)
        p2_crop = (p2_padded[0] - pad_left, p2_padded[1] - pad_top)

        p1_global = (p1_crop[0] + crop_x, p1_crop[1] + crop_y)
        p2_global = (p2_crop[0] + crop_x, p2_crop[1] + crop_y)

        cx = (p1_global[0] + p2_global[0]) / 2.0
        cy = (p1_global[1] + p2_global[1]) / 2.0
        theta = calc_angle(p1_global, p2_global)
        w = distance(p1_global, p2_global)

        grasps.append((cx, cy, theta, w))
    return grasps


def _crop_from_mask(obj_mask_255):
    """Bounding rect (x, y, w, h) of object pixels, or full-image crop."""
    points = cv2.findNonZero(obj_mask_255)
    if points is not None and len(points) > 0:
        return cv2.boundingRect(points)
    height, width = obj_mask_255.shape[:2]
    return 0, 0, width, height


def generate_grasps_for_masks(image_bgr: np.ndarray, masks: list,
                              cleanup_mode: str = MASK_CLEANUP_MODE,
                              prune_distance: float = GRASP_PRUNE_DISTANCE_THRESHOLD,
                              prune_angle: float = GRASP_PRUNE_ANGLE_THRESHOLD,
                              geometry_angle_tolerance: float = GRASP_GEOMETRY_ANGLE_TOLERANCE,
                              middle_points_dist: float = SKELETON_MIDDLE_POINTS_DIST) -> list:
    """Run geometric grasp generation for each binary mask.

    Parameters
    ----------
    image_bgr : np.ndarray
        Source image (only used for shape checks; grasps are computed
        from the masks).
    masks : list of np.ndarray
        Binary masks at source resolution, 255 = object.

    Returns
    -------
    list of dicts ``{"object_id", "grasps", "num_raw"}`` where grasps is
    a list of ``(cx, cy, theta, w)`` in source pixels.
    """
    generator = build_keypoint_generator(geometry_angle_tolerance, middle_points_dist)
    results = []

    for obj_id, mask in enumerate(masks, start=1):
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        _, obj_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        if int(cv2.countNonZero(obj_bin)) == 0:
            results.append({"object_id": obj_id, "grasps": [], "num_raw": 0})
            continue

        # Grasp core convention: black object on white background.
        mask_bw = cv2.bitwise_not(obj_bin)
        mask_bw = sanitize_mask(
            cv2.cvtColor(mask_bw, cv2.COLOR_GRAY2BGR), mode=cleanup_mode
        )

        crop_x, crop_y, crop_w, crop_h = _crop_from_mask(obj_bin)
        resized, padded_dim, pad_top, pad_left = preprocess_image(
            mask_bw, crop_x, crop_y, crop_w, crop_h
        )
        try:
            keypoints = generator.returnGraspPoses(resized)["graspPoses"]
        except Exception:
            keypoints = []
        if not keypoints:
            results.append({"object_id": obj_id, "grasps": [], "num_raw": 0})
            continue

        scale = padded_dim / float(TARGET_IMAGE_SIZE)
        grasps = backproject_keypoints(
            keypoints, scale, pad_left, pad_top, crop_x, crop_y
        )
        num_raw = len(grasps)
        grasps = prune_grasps(
            grasps, dist_thresh=prune_distance, angle_thresh=prune_angle
        )
        results.append(
            {"object_id": obj_id, "grasps": grasps, "num_raw": num_raw}
        )

    return results


def draw_grasps(image_bgr: np.ndarray, object_grasps: list,
                box_height: float = 6.0) -> np.ndarray:
    """Draw all grasps on a copy of the image (red boxes, green labels).

    Draws all bounding boxes first and all text labels second to ensure
    that labels always stay on top (higher z-index) without being occluded
    by overlapping boxes.
    """
    vis = image_bgr.copy()

    # Pass 1: Draw all bounding boxes first
    for entry in object_grasps:
        for cx, cy, theta, w in entry.get("grasps", []):
            theta_rad = math.radians(theta)
            cos_t, sin_t = math.cos(theta_rad), math.sin(theta_rad)
            hw, hh = w / 2.0, box_height / 2.0
            corners = []
            for dx, dy in ((hw, hh), (-hw, hh), (-hw, -hh), (hw, -hh)):
                corners.append([
                    int(round(cx + dx * cos_t - dy * sin_t)),
                    int(round(cy + dx * sin_t + dy * cos_t)),
                ])
            cv2.polylines(vis, [np.array(corners, dtype=np.int32)],
                          True, (0, 0, 255), 2)

    # Pass 2: Draw all labels so text is always on top of bounding boxes
    for entry in object_grasps:
        indices = entry.get("indices")
        for i, (cx, cy, _theta, _w) in enumerate(entry.get("grasps", [])):
            index = indices[i] if indices is not None and i < len(indices) else i + 1
            cv2.putText(
                vis, f"o{entry['object_id']}g{index}",
                (int(round(cx)) + 5, int(round(cy)) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
    return vis


def _dino_debug_label_text(detection: dict, index: int) -> str:
    """Short label for a DINO detection: ``#<n> <phrase> <score>``."""
    phrase = str(detection.get("phrase", "") or "").strip()
    try:
        score = float(detection.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    if phrase:
        return f"#{index} {phrase} {score:.2f}"
    return f"#{index} {score:.2f}"


def _draw_text_with_background(image_bgr: np.ndarray, text: str,
                               org: tuple, font_scale: float,
                               text_color: tuple, bg_color: tuple,
                               thickness: int = 2) -> None:
    """Draw text with a filled background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, font_scale, thickness)
    x, y = int(org[0]), int(org[1])
    height, width = image_bgr.shape[:2]
    # Keep the label inside the image; prefer above the box, else below.
    y_top = max(0, y - text_h - baseline - 4)
    y_bottom = min(height, y_top + text_h + baseline + 4)
    x_right = min(width, x + text_w + 6)
    cv2.rectangle(
        image_bgr, (x, y_top), (x_right, y_bottom), bg_color, -1)
    cv2.putText(
        image_bgr, text, (x + 3, y_bottom - baseline - 2),
        font, font_scale, text_color, thickness, cv2.LINE_AA)


def _header_panel(width: int, height: int, title: str) -> np.ndarray:
    """White header strip with a black bold title."""
    header = np.full((height, width, 3), 255, dtype=np.uint8)
    font_scale = max(0.6, min(1.2, width / 700.0))
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), _ = cv2.getTextSize(title, font, font_scale, thickness)
    x = max(10, (width - text_w) // 2)
    y = max(text_h + 8, (height + text_h) // 2)
    cv2.putText(header, title, (x, y), font, font_scale,
                (0, 0, 0), thickness, cv2.LINE_AA)
    return header


# High-contrast BGR palette for overlaying multiple object masks.
_DINO_SAM_OVERLAY_COLORS = [
    (0, 165, 255),   # orange
    (255, 0, 200),   # magenta
    (0, 220, 0),     # bright green
    (0, 215, 255),   # yellow
    (255, 128, 0),   # sky blue
    (180, 105, 255), # hot pink
    (50, 205, 50),   # lime
    (230, 216, 173), # light blue
]


def draw_dino_sam_debug(image_bgr: np.ndarray, detections: list,
                        masks: list) -> np.ndarray:
    """Build the GDINO-vs-SAM side-by-side debug figure.

    Left panel: original image + every Grounding DINO box (green = kept
    by SAM, red = rejected, e.g. too small or wrong color) with
    ``phrase + score`` labels - this is the "DINO creates the detection"
    stage. Right panel: same image + accepted SAM masks as translucent
    overlays with their boxes - the "SAM segments in the box" stage.
    """
    height, width = image_bgr.shape[:2]
    header_h = max(36, min(64, int(round(height * 0.06))))
    font_scale = max(0.45, min(1.0, width / 1100.0))
    box_thickness = max(2, int(round(width / 500.0)))

    left = image_bgr.copy()
    if not detections:
        cv2.putText(
            left, "No DINO detections", (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.2,
            (0, 0, 255), box_thickness, cv2.LINE_AA)
    for index, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in det.get("box_source", [0, 0, 0, 0])]
        kept = bool(det.get("kept", True))
        color = (0, 200, 0) if kept else (0, 0, 255)
        cv2.rectangle(left, (x1, y1), (x2, y2), color, box_thickness)
        label = _dino_debug_label_text(det, index)
        label_y = max(y1, 18)
        _draw_text_with_background(
            left, label, (x1, label_y), font_scale,
            text_color=(255, 255, 255), bg_color=color,
            thickness=max(1, box_thickness - 1),
        )

    right = image_bgr.copy()
    if not masks:
        cv2.putText(
            right, "No SAM masks", (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.2,
            (0, 0, 255), box_thickness, cv2.LINE_AA)
    else:
        overlay = right.copy()
        for obj_id, mask in enumerate(masks, start=1):
            color = _DINO_SAM_OVERLAY_COLORS[(obj_id - 1) % len(_DINO_SAM_OVERLAY_COLORS)]
            binary = (np.asarray(mask) > 0)
            overlay[binary] = color
        right = cv2.addWeighted(overlay, 0.45, right, 0.55, 0)

        for obj_id, mask in enumerate(masks, start=1):
            color = _DINO_SAM_OVERLAY_COLORS[(obj_id - 1) % len(_DINO_SAM_OVERLAY_COLORS)]
            points = cv2.findNonZero((np.asarray(mask) > 0).astype(np.uint8))
            if points is not None and len(points) > 0:
                bx, by, bw, bh = cv2.boundingRect(points)
                cv2.rectangle(right, (bx, by), (bx + bw, by + bh),
                              color, box_thickness)
                label = f"obj #{obj_id}"
                _draw_text_with_background(
                    right, label, (bx, max(by, 18)), font_scale,
                    text_color=(0, 0, 0) if sum(color) > 380 else (255, 255, 255),
                    bg_color=color, thickness=max(1, box_thickness - 1),
                )

    left_panel = np.vstack([_header_panel(width, header_h, "GDINO: Object Detection (Boxes)"), left])
    right_panel = np.vstack([_header_panel(width, header_h, "SAM: Segmentation Masks"), right])
    gap = np.full((left_panel.shape[0], 8, 3), 200, dtype=np.uint8)
    return np.hstack([left_panel, gap, right_panel])


def save_dino_sam_debug(image_bgr: np.ndarray, detections: list,
                        masks: list, output_path: str) -> str:
    """Draw and save the GDINO-vs-SAM debug figure; return its path."""
    figure = draw_dino_sam_debug(image_bgr, detections, masks)
    cv2.imwrite(str(output_path), figure)
    return output_path


def _provider_dino_debug(provider) -> dict:
    """Return ``{"detections", "prompt"}`` if the provider exposes it."""
    for attr in ("last_debug", "dino_debug", "debug_info"):
        value = getattr(provider, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if isinstance(value, dict) and "detections" in value:
            return value
    return None


def select_best_grasps_per_object(object_grasps: list, masks: list,
                                  top_k: int = BEST_GRASPS_TOP_K,
                                  min_width: float = BEST_GRASPS_MIN_WIDTH,
                                  diversity_dist: float = BEST_GRASPS_DIVERSITY_DIST,
                                  diversity_angle: float = BEST_GRASPS_DIVERSITY_ANGLE,
                                  centrality_weight: float = 0.05) -> list:
    """Rank and keep up to ``top_k`` diverse, high-quality grasps/object.

    Quality = gripper width (large contact distance = stable) minus a
    small centrality penalty. Tiny pinches (``w < min_width``) are
    dropped first. Diversity is enforced greedily.
    """
    selected = []
    top_k = max(1, int(top_k))
    for entry in object_grasps:
        grasps = list(entry.get("grasps") or [])
        if not grasps:
            continue
        mask = masks[entry["object_id"] - 1]
        mask_bin = (np.asarray(mask) > 0).astype(np.uint8)
        ys, xs = np.nonzero(mask_bin)
        if len(xs) == 0:
            centroid = (float(np.mean([g[0] for g in grasps])),
                        float(np.mean([g[1] for g in grasps])))
        else:
            centroid = (float(np.mean(xs)), float(np.mean(ys)))

        indexed = list(enumerate(grasps, start=1))
        max_w = max(g[3] for _, g in indexed) if indexed else 0.0
        rel_floor = 0.25 * max_w
        floor = min(float(min_width), rel_floor) if max_w > 0 else float(min_width)
        candidates = [(i, g) for i, g in indexed if g[3] >= floor]
        if not candidates:
            candidates = sorted(indexed, key=lambda ig: ig[1][3],
                                reverse=True)[: max(1, min(3, len(indexed)))]

        def _score(item):
            _, (cx, cy, _theta, w) = item
            dist = math.hypot(cx - centroid[0], cy - centroid[1])
            return float(w) - float(centrality_weight) * float(dist)

        ranked = sorted(
            [(_score(item), item[0], item[1]) for item in candidates],
            key=lambda t: t[0], reverse=True,
        )

        kept = []  # (score, orig_index, grasp)
        for score, orig_index, grasp in ranked:
            duplicate = False
            for _, _, other in kept:
                d = math.hypot(grasp[0] - other[0], grasp[1] - other[1])
                if d < diversity_dist and angle_diff(
                        grasp[2], other[2]) < diversity_angle:
                    duplicate = True
                    break
            if not duplicate:
                kept.append((score, orig_index, grasp))
                if len(kept) >= top_k:
                    break
        if len(kept) < top_k:
            kept_idx = {idx for _, idx, _ in kept}
            for score, orig_index, grasp in ranked:
                if orig_index in kept_idx:
                    continue
                kept.append((score, orig_index, grasp))
                if len(kept) >= top_k:
                    break
        for rank, (score, orig_index, grasp) in enumerate(kept, start=1):
            selected.append({
                "object_id": entry["object_id"],
                "grasp_index": orig_index,
                "rank": rank,
                "score": float(score),
                "grasp": grasp,
            })
    return selected


def _prompt_slug(provider) -> str:
    """Filesystem-safe slug from a provider prompt (dino_sam) or ''."""
    prompt = ""
    for attr in ("prompt", "text_prompt"):
        try:
            value = getattr(provider, attr, "")
        except Exception:
            value = ""
        if isinstance(value, str) and value.strip():
            prompt = value.strip()
            break
    if not prompt:
        info = _provider_dino_debug(provider) or {}
        raw = info.get("prompt", "")
        if isinstance(raw, str) and raw.strip():
            prompt = raw.strip()
    if not prompt:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")
    return slug[:40].strip("_")


def run_generic_pipeline(image_path: str, provider, output_dir: str,
                         top_k: int = BEST_GRASPS_TOP_K,
                         min_width: float = BEST_GRASPS_MIN_WIDTH,
                         best_diversity_dist: float = BEST_GRASPS_DIVERSITY_DIST,
                         best_diversity_angle: float = BEST_GRASPS_DIVERSITY_ANGLE,
                         **kwargs) -> dict:
    """End-to-end: load image -> masks -> grasps -> saved outputs."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise IOError(f"Could not read image: {image_path}")
    masks = provider.get_masks(image)
    object_grasps = generate_grasps_for_masks(image, masks, **kwargs)

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    image_name = os.path.basename(str(image_path))
    slug = _prompt_slug(provider)
    base = f"{stem}_{slug}" if slug else stem

    for obj_id, mask in enumerate(masks, start=1):
        cv2.imwrite(
            os.path.join(output_dir, f"{base}_obj{obj_id}_mask.png"), mask
        )
    annotated = draw_grasps(image, object_grasps)
    annotated_path = os.path.join(output_dir, f"{base}_all_grasps.png")
    cv2.imwrite(annotated_path, annotated)

    image_path_abs = os.path.abspath(str(image_path))
    image_width = int(image.shape[1])
    image_height = int(image.shape[0])
    provider_name = getattr(provider, "name", type(provider).__name__)

    # FINAL output: top-K diverse best grasps per object.
    best = select_best_grasps_per_object(
        object_grasps, masks, top_k=top_k, min_width=min_width,
        diversity_dist=best_diversity_dist,
        diversity_angle=best_diversity_angle,
    )
    best_vis_entries = {}
    for item in best:
        best_vis_entries.setdefault(
            item["object_id"], {"grasps": [], "indices": []}
        )
        best_vis_entries[item["object_id"]]["grasps"].append(item["grasp"])
        best_vis_entries[item["object_id"]]["indices"].append(item["grasp_index"])
    best_vis = [
        {"object_id": obj_id, "grasps": data["grasps"], "indices": data["indices"]}
        for obj_id, data in sorted(best_vis_entries.items())
    ]
    best_annotated_path = os.path.join(output_dir, f"{base}_best_grasps.png")
    cv2.imwrite(best_annotated_path, draw_grasps(image, best_vis))

    # All generated candidate grasps saved into CSV
    grasps_csv_path = os.path.join(output_dir, f"{base}_all_grasps.csv")
    with open(grasps_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image", "image_width", "image_height", "mask_provider",
            "object_id", "grasp_index",
            "cx", "cy", "theta", "width",
        ])
        for entry in object_grasps:
            obj_id = entry["object_id"]
            for grasp_index, grasp in enumerate(entry["grasps"], start=1):
                cx, cy, theta, width = grasp
                writer.writerow([
                    image_name, image_width, image_height, provider_name,
                    obj_id, grasp_index,
                    f"{cx:.2f}", f"{cy:.2f}", f"{theta:.2f}", f"{width:.2f}",
                ])

    # Top-K diverse best grasps per object saved into CSV
    best_csv_path = os.path.join(output_dir, f"{base}_best_grasps.csv")
    with open(best_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image", "image_width", "image_height", "mask_provider",
            "object_id", "rank", "grasp_index", "score",
            "cx", "cy", "theta", "width",
        ])
        for item in sorted(best, key=lambda b: (b["object_id"], b["rank"])):
            cx, cy, theta, width = item["grasp"]
            writer.writerow([
                image_name, image_width, image_height, provider_name,
                item["object_id"], item["rank"], item["grasp_index"],
                f"{item['score']:.2f}",
                f"{cx:.2f}", f"{cy:.2f}", f"{theta:.2f}", f"{width:.2f}",
            ])

    dino_sam_debug_image = None
    dino_info = _provider_dino_debug(provider)
    if dino_info is not None:
        try:
            debug_path = os.path.join(output_dir, f"{base}_dino_sam_debug.png")
            save_dino_sam_debug(
                image, dino_info.get("detections", []), masks, debug_path)
            dino_sam_debug_image = debug_path
            print(f"  DINO-SAM debug : {debug_path} "
                  f"({len(dino_info.get('detections', []))} box(es), "
                  f"{len(masks)} mask(s))")
        except Exception as exc:
            print(f"  [WARN] Could not write DINO-SAM debug figure: {exc}")

    return {
        "all_grasps_image": annotated_path,
        "best_grasps_image": best_annotated_path,
        "all_grasps_csv": grasps_csv_path,
        "best_grasps_csv": best_csv_path,
        "dino_sam_debug_image": dino_sam_debug_image,
        "masks": [
            os.path.join(output_dir, f"{base}_obj{obj_id}_mask.png")
            for obj_id in range(1, len(masks) + 1)
        ],
    }
