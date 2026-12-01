import os
import sys
import json
import math
from pathlib import Path

import numpy as np
from types import SimpleNamespace
import cv2
import matplotlib.pyplot as plt

import pipeline
from config import (
    DEFAULT_CONFIG,
    load_config,
    get_config,
    BEST_GRASPS_DIVERSITY_ANGLE,
    BEST_GRASPS_DIVERSITY_DIST,
    BEST_GRASPS_MIN_WIDTH,
    BEST_GRASPS_TOP_K,
    GRASP_GEOMETRY_ANGLE_TOLERANCE,
    GRASP_PRUNE_ANGLE_THRESHOLD,
    GRASP_PRUNE_DISTANCE_THRESHOLD,
    MASK_CLEANUP_MODE,
    SKELETON_MIDDLE_POINTS_DIST,
)
from mask_base import get_mask_provider, list_mask_providers
import mask_opencv
import mask_sam
import mask_sam2
from view_plot import ALL_VIEWS, build_view, load_point_cloud




def generate_grasps_for_view(
    cloud_path,
    view_name="top",
    config_path=None,
    mask_method=None,
    provider_kwargs=None,
    provider=None,
    cfg=None,
    points=None,
    colors=None,
    angle_rad=0.0,
    candidate_k=None,
    view_data=None,
    masks_override=None,
):
    """
    Loads a point cloud, renders it to a 2D image from the specified view,
    and generates 2D grasp proposals for the object silhouette using config settings.
    Now supports an optional angle_rad to pass rotation to the camera frame.

    ``view_data`` reuses an existing ``build_view`` result instead of reprojecting
    the cloud (the hidden-point-removal pass dominates the cost), and
    ``masks_override`` skips mask generation entirely and grasps the supplied
    masks - both exist so a dual-mask pass can share one projection.
    """
    # 1. Load the point cloud (if not pre-loaded)
    if points is None and view_data is None:
        points, colors = load_point_cloud(cloud_path)

    # 2. Load parameters from the config file (or use passed cfg)
    grasp_settings = cfg if cfg is not None else load_config(config_path)

    # 3. Get the 2D image and mask from the requested view
    if view_data is None:
        view_data = build_view(points, colors, view=view_name, cfg=grasp_settings, angle_rad=angle_rad)
    rgb_image = view_data["rgb"]
    silhouette_mask = view_data["mask"]

    # 4. Generate the masks based on chosen method / provider
    method = mask_method or getattr(grasp_settings, "mask_method", "silhouette")
    p_kwargs = dict(provider_kwargs or {})

    if masks_override is not None:
        masks = [np.asarray(one_mask) for one_mask in masks_override]
        print(f"[{view_name}] Grasping {len(masks)} caller-supplied mask(s).")

    elif method == "silhouette":
        print(f"[{view_name}] Using purely geometric silhouette mask.")
        masks = [silhouette_mask]

    elif method == "manually_detection":
        boxes = p_kwargs.get("boxes") or getattr(grasp_settings, "sam_boxes", None)
        win_title = f"Select Object Bounding Box [{view_name.upper()} View]"
        p = get_mask_provider(
            "manually_detection",
            boxes=boxes,
            prefer_sam2=p_kwargs.get("prefer_sam2", True),
            window_title=win_title,
        )
        masks = p.get_masks(rgb_image)

    elif provider is not None:
        print(f"[{view_name}] Generating masks using {method} ...")
        masks = provider.get_masks(rgb_image)

    elif method == "dino_sam":
        prompt = p_kwargs.get("prompt") or getattr(grasp_settings, "dino_prompt", None)
        box_th = p_kwargs.get("box_threshold", getattr(grasp_settings, "dino_box_threshold", 0.4))
        text_th = p_kwargs.get("text_threshold", getattr(grasp_settings, "dino_text_threshold", 0.15))
        max_obj = p_kwargs.get("max_objects", getattr(grasp_settings, "dino_max_objects", 3))
        print(f"[{view_name}] Running Grounding DINO with prompt: '{prompt}'")
        p = get_mask_provider(
            "dino_sam",
            prompt=prompt,
            box_threshold=box_th,
            text_threshold=text_th,
            max_objects=max_obj,
        )
        masks = p.get_masks(rgb_image)

    elif method == "from_file":
        files = (
            p_kwargs.get("mask_files")
            or p_kwargs.get("files")
            or p_kwargs.get("mask_paths")
            or getattr(grasp_settings, "mask_files", None)
        )
        print(f"[{view_name}] Loading custom masks from: {files}")
        p = get_mask_provider("from_file", mask_paths=files)
        masks = p.get_masks(rgb_image)

    elif method in ["color_keying", "watershed"]:
        single_obj = p_kwargs.get("single_object", getattr(grasp_settings, "single_object", False))
        print(f"[{view_name}] Running {method} (single_object={single_obj})")
        p = get_mask_provider(method, single_object=single_obj)
        masks = p.get_masks(rgb_image)

    elif method == "grabcut":
        print(f"[{view_name}] Running grabcut")
        p = get_mask_provider("grabcut")
        masks = p.get_masks(rgb_image)

    elif method == "sam_box":
        boxes = p_kwargs.get("boxes") or getattr(grasp_settings, "sam_boxes", None)
        print(f"[{view_name}] Running SAM with boxes: {boxes}")
        p = get_mask_provider("sam_box", boxes=boxes)
        masks = p.get_masks(rgb_image)

    elif method == "sam_points":
        pts = p_kwargs.get("points") or getattr(grasp_settings, "sam_points", None)
        print(f"[{view_name}] Running SAM with points: {pts}")
        p = get_mask_provider("sam_points", points=pts)
        masks = p.get_masks(rgb_image)

    else:
        # Handles sam_auto, sam2_auto, and other registered providers
        print(f"[{view_name}]\n Routing mask generation to: {method}")
        p = get_mask_provider(method)
        masks = p.get_masks(rgb_image)

    # 5. Generate all possible 2D grasps using Sabzejou-matched generator
    all_grasps = pipeline.generate_grasps_for_masks(
        rgb_image,
        masks,
        cleanup_mode=getattr(grasp_settings, "mask_cleanup", MASK_CLEANUP_MODE),
        prune_distance=getattr(grasp_settings, "prune_distance", GRASP_PRUNE_DISTANCE_THRESHOLD),
        prune_angle=getattr(grasp_settings, "prune_angle", GRASP_PRUNE_ANGLE_THRESHOLD),
        geometry_angle_tolerance=getattr(grasp_settings, "geometry_angle_tolerance", GRASP_GEOMETRY_ANGLE_TOLERANCE),
        middle_points_dist=getattr(grasp_settings, "middle_points_dist", float(SKELETON_MIDDLE_POINTS_DIST)),
    )

    # 6. Filter down to the best/ranked grasps using Sabzejou-matched selection
    best_grasps = pipeline.select_best_grasps_per_object(
        all_grasps,
        masks,
        top_k=candidate_k if candidate_k is not None else getattr(grasp_settings, "candidate_k", getattr(grasp_settings, "top_k", BEST_GRASPS_TOP_K)),
        min_width=getattr(grasp_settings, "min_width", BEST_GRASPS_MIN_WIDTH),
        diversity_dist=getattr(grasp_settings, "best_diversity_dist", BEST_GRASPS_DIVERSITY_DIST),
        diversity_angle=getattr(grasp_settings, "best_diversity_angle", BEST_GRASPS_DIVERSITY_ANGLE),
        centrality_weight=getattr(grasp_settings, "centrality_weight", 0.05),
    )

    print(f"Generated {len(best_grasps)} best grasps for the {view_name} view.")
    print(f"\n{'-'*10}")
    return rgb_image, best_grasps

def draw_2d_grasps(image, grasps, title=None):
    """
    Draws the grasp lines, contact points, center points, and rank labels on the image.
    Uses basic trigonometry matching the codebase's draw_best_grasps function.
    """
    vis = image.copy()
    h, w_img = vis.shape[:2]

    for item in grasps:
        cx, cy, theta, width = item["grasp"]

        ang = math.radians(theta)
        dx, dy = math.cos(ang) * width / 2.0, math.sin(ang) * width / 2.0

        p1 = (int(round(cx - dx)), int(round(cy - dy)))
        p2 = (int(round(cx + dx)), int(round(cy + dy)))

        # Draw grasp line (bright green)
        cv2.line(vis, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)

        # Draw jaw contact endpoints (cyan dots)
        cv2.circle(vis, p1, 3, (255, 255, 0), -1)
        cv2.circle(vis, p2, 3, (255, 255, 0), -1)

        # Draw center point (red dot)
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 3, (0, 0, 255), -1)

        # Rank label pill near the grasp
        label = f"#{item['rank']}"
        label_x = min(w_img - 28, max(2, p1[0]))
        label_y = min(h - 4, max(14, p1[1] - 4))
        (tw, th), tb = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.rectangle(
            vis,
            (label_x - 1, label_y - th - 2),
            (label_x + tw + 2, label_y + tb),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            vis,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw title banner if specified
    if title:
        banner = np.zeros((24, w_img, 3), dtype=np.uint8)
        cv2.putText(
            banner,
            title,
            (6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        vis = np.vstack([banner, vis])

    return vis


def create_multiview_montage(view_annotated_dict, view_order=None, title=None):
    if view_order is None:
        view_order = list(ALL_VIEWS)
    panels = []
    for vname in view_order:
        if vname in view_annotated_dict:
            panels.append(view_annotated_dict[vname])

    if not panels:
        return None

    # Stack panels horizontally
    strip = np.hstack(panels)

    # Optional top header bar
    if title:
        header_h = 30
        sw = strip.shape[1]
        header = np.full((header_h, sw, 3), 35, dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        montage = np.vstack([header, strip])
    else:
        montage = strip

    return montage


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    AGENT_DIR = PROJECT_ROOT / "data"
    cloud_file = str(AGENT_DIR / "cup.ply")
    config_file = None
    output_dir = PROJECT_ROOT / "output"
    os.makedirs(output_dir, exist_ok=True)
    views_to_plot = list(ALL_VIEWS)

    cfg = load_config(config_file)
    points, colors = load_point_cloud(cloud_file)

    view_annotated = {}
    for view_name in views_to_plot:
        print(f"\nProcessing {view_name} view...")
        try:
            rgb_image, best_grasps = generate_grasps_for_view(
                cloud_file,
                view_name=view_name,
                config_path=config_file,
                cfg=cfg,
                points=points,
                colors=colors,
            )

            for grasp_item in best_grasps:
                cx, cy, theta, w = grasp_item["grasp"]
                print(
                    f"  Rank {grasp_item['rank']}: Center=({cx:.1f}, {cy:.1f}), "
                    f"Angle={theta:.1f}Â°, Width={w:.1f}px"
                )

            title = f"{view_name.capitalize()} ({len(best_grasps)} grasps)"
            annotated_image = draw_2d_grasps(rgb_image, best_grasps, title=title)
            view_annotated[view_name] = annotated_image

            # Save individual view image
            out_img = output_dir / f"cup_{view_name}_2d_grasps.png"
            cv2.imwrite(str(out_img), annotated_image)
            print(f"  Saved: {out_img}")

        except Exception as e:
            print(f"Failed to process {view_name} view: {e}")

    if view_annotated:
        montage = create_multiview_montage(view_annotated, view_order=views_to_plot, title="Cup - Multi-View 2D Grasps")
        montage_path = output_dir / "cup_all_views_2d_grasps.png"
        cv2.imwrite(str(montage_path), montage)
        print(f"\nSaved combined 2D montage to: {montage_path}")

