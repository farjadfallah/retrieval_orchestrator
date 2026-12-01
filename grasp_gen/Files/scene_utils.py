"""
scene_utils.py
--------------
Utilities for 3D tabletop scenes:
- Automatic detection of scene vs single CAD model.
- Support plane (table) detection via RANSAC.
- Extraction and clustering of individual tabletop objects.
- Seamless mapping between 2D tabletop view and 3D object clusters.
- High-fidelity RGB overhead and angled projection rendering.
"""

from __future__ import annotations

import os
import cv2
import numpy as np
import open3d as o3d


def load_ply_with_labels(ply_path: str):
    """
    Read a PLY file and check if it contains semantic_label and instance_label.
    Returns (points, colors, semantic_labels, instance_labels) as numpy arrays.
    """
    if not os.path.exists(ply_path):
        return None, None, None, None

    points = []
    colors = []
    semantics = []
    instances = []

    has_sem = False
    has_inst = False

    with open(ply_path, "r", encoding="latin1") as f:
        header_done = False
        properties = []
        for line in f:
            line_str = line.strip()
            if not header_done:
                if line_str.startswith("property"):
                    parts = line_str.split()
                    if len(parts) >= 3:
                        properties.append(parts[2])
                        if parts[2] == "semantic_label":
                            has_sem = True
                        elif parts[2] == "instance_label":
                            has_inst = True
                elif line_str == "end_header":
                    header_done = True
                continue

            parts = line_str.split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    if len(parts) >= 6 and len(properties) >= 6:
                        colors.append([int(parts[3]) / 255.0, int(parts[4]) / 255.0, int(parts[5]) / 255.0])
                    if has_sem and len(parts) >= 7:
                        semantics.append(int(parts[6]))
                    if has_inst and len(parts) >= 8:
                        instances.append(int(parts[7]))
                except (ValueError, IndexError):
                    continue

    pts = np.asarray(points, dtype=np.float64) if points else None
    cols = np.asarray(colors, dtype=np.float64) if colors else None
    sem = np.asarray(semantics, dtype=np.int32) if semantics else None
    inst = np.asarray(instances, dtype=np.int32) if instances else None
    return pts, cols, sem, inst


def is_scene_point_cloud(points: np.ndarray, ply_path: str = None) -> bool:
    """
    Heuristic to determine if the input point cloud represents an entire room/tabletop scene
    rather than a single isolated CAD model.
    """
    if points is None or len(points) < 50:
        return False

    extent = np.ptp(points, axis=0) if hasattr(np, "ptp") else points.ptp(axis=0)
    # If coordinates are in millimeters (extent > 2.0 in any dimension), normalize to meters
    if np.max(extent) > 2.0:
        extent = extent * 0.001
    # If the bounding box spans > 0.55m in at least two dimensions, it is a room/tabletop scene
    large_dims = np.sum(extent > 0.55)
    if large_dims >= 2:
        return True

    if ply_path and os.path.exists(ply_path):
        pts, cols, sem, inst = load_ply_with_labels(ply_path)
        if inst is not None and len(np.unique(inst)) > 3:
            return True

    return False


def detect_table_plane(points: np.ndarray, distance_threshold=0.015):
    """
    Detect dominant horizontal support plane (tabletop) using RANSAC.
    Returns (plane_model [a, b, c, d], inliers_mask, z_table).
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=3,
        num_iterations=1000
    )
    a, b, c, d = plane_model

    # Ensure normal points upwards (+Z)
    if c < 0:
        a, b, c, d = -a, -b, -c, -d

    inliers_mask = np.zeros(len(points), dtype=bool)
    inliers_mask[inliers] = True

    # Approximate table height
    z_table = -d / c if abs(c) > 1e-4 else np.median(points[inliers_mask, 2])
    return (a, b, c, d), inliers_mask, z_table


def extract_scene_objects(points: np.ndarray, colors: np.ndarray = None, ply_path: str = None):
    """
    Extracts isolated object clusters resting on the tabletop workspace.
    Returns:
        objects: list of dicts with 'id', 'name', 'points', 'colors', 'center', 'extent', 'bbox_min', 'bbox_max'
        scene_info: dict with table plane, table bounds, workspace mask
    """
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64) if colors is not None else None

    # Try loading instance labels if available
    inst = None
    if ply_path and os.path.exists(ply_path):
        _, _, _, inst = load_ply_with_labels(ply_path)

    plane_model, table_inliers, z_table = detect_table_plane(pts)
    a, b, c, d = plane_model

    # Signed distance to table plane
    dist = a * pts[:, 0] + b * pts[:, 1] + c * pts[:, 2] + d

    # Table bounds from inliers
    table_pts = pts[table_inliers]
    table_min = table_pts.min(axis=0)
    table_max = table_pts.max(axis=0)

    # Workspace mask: points strictly above the table surface (e.g. 5mm above table)
    # and within the table's X/Y footprint (with 0.05m margin, excluding surrounding room walls)
    margin = 0.05
    in_workspace = (
        (dist > 0.005) & (dist < 0.55) &
        (pts[:, 0] >= table_min[0] - margin) & (pts[:, 0] <= table_max[0] + margin) &
        (pts[:, 1] >= table_min[1] - margin) & (pts[:, 1] <= table_max[1] + margin)
    )

    objects = []

    # Priority 1: If ground truth instance labels exist and separate tabletop objects
    if inst is not None and len(inst) == len(pts):
        workspace_instances = np.unique(inst[in_workspace])
        for inst_id in sorted(workspace_instances):
            # Exclude background classes
            mask = in_workspace & (inst == inst_id)
            obj_pts = pts[mask]
            if len(obj_pts) < 30:
                continue

            # Must rest directly on/near the table surface (reject floating/wall items)
            if np.min(dist[mask]) > 0.05:
                continue

            extent = np.ptp(obj_pts, axis=0) if hasattr(np, "ptp") else obj_pts.ptp(axis=0)
            # Exclude giant structures (e.g. wall/floor remnants)
            if np.max(extent) > 0.70:
                continue

            obj_cols = cols[mask] if cols is not None else None
            b_min, b_max = obj_pts.min(axis=0), obj_pts.max(axis=0)
            center = 0.5 * (b_min + b_max)

            objects.append({
                "id": int(inst_id),
                "name": f"object_{inst_id}",
                "points": obj_pts,
                "colors": obj_cols,
                "center": center,
                "extent": extent,
                "bbox_min": b_min,
                "bbox_max": b_max,
                "mask": mask,
            })

    # Priority 2: Unsupervised 3D Euclidean clustering via DBSCAN (for any general point cloud)
    if len(objects) == 0:
        ws_indices = np.where(in_workspace)[0]
        if len(ws_indices) >= 20:
            ws_pts = pts[ws_indices]
            pcd_ws = o3d.geometry.PointCloud()
            pcd_ws.points = o3d.utility.Vector3dVector(ws_pts)

            # Accelerate DBSCAN with voxel downsampling if workspace has many points
            if len(ws_pts) > 5000:
                pcd_down = pcd_ws.voxel_down_sample(voxel_size=0.006)
                down_pts = np.asarray(pcd_down.points)
                labels_down = np.array(pcd_down.cluster_dbscan(eps=0.035, min_points=10))
                try:
                    from scipy.spatial import cKDTree
                    tree = cKDTree(down_pts)
                    _, nearest_idx = tree.query(ws_pts, k=1)
                    cluster_labels = labels_down[nearest_idx]
                except Exception:
                    cluster_labels = np.array(pcd_ws.cluster_dbscan(eps=0.038, min_points=25))
            else:
                cluster_labels = np.array(pcd_ws.cluster_dbscan(eps=0.038, min_points=25))

            for cl_id in np.unique(cluster_labels):
                if cl_id < 0:
                    continue
                cl_mask_ws = cluster_labels == cl_id
                obj_pts = pts[ws_indices[cl_mask_ws]]
                if len(obj_pts) < 25:
                    continue

                # Must rest directly on/near table
                if np.min(dist[ws_indices[cl_mask_ws]]) > 0.05:
                    continue

                extent = np.ptp(obj_pts, axis=0) if hasattr(np, "ptp") else obj_pts.ptp(axis=0)
                if np.max(extent) > 0.65:
                    continue

                obj_cols = cols[ws_indices[cl_mask_ws]] if cols is not None else None
                b_min, b_max = obj_pts.min(axis=0), obj_pts.max(axis=0)
                center = 0.5 * (b_min + b_max)

                full_mask = np.zeros(len(pts), dtype=bool)
                full_mask[ws_indices[cl_mask_ws]] = True

                objects.append({
                    "id": int(cl_id + 1),
                    "name": f"object_{cl_id + 1}",
                    "points": obj_pts,
                    "colors": obj_cols,
                    "center": center,
                    "extent": extent,
                    "bbox_min": b_min,
                    "bbox_max": b_max,
                    "mask": full_mask,
                })

    scene_info = {
        "plane_model": plane_model,
        "z_table": z_table,
        "table_min": table_min,
        "table_max": table_max,
        "in_workspace": in_workspace,
        "num_objects": len(objects),
    }

    return objects, scene_info


def render_tabletop_overview(points: np.ndarray, colors: np.ndarray = None,
                             scene_info: dict = None, size: int = 512):
    """
    Renders a high-resolution, solid overhead RGB-D image of the tabletop workspace.
    This image is what is presented to Grounding DINO, SAM2, and manual user selection.
    Returns:
        rgb_image: (size, size, 3) uint8 BGR
        depth_map: (size, size) float64
        proj_meta: projection metadata to map 2D pixel coordinates back to 3D rays and clusters.
    """
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64) if colors is not None else None

    if scene_info is not None:
        t_min = scene_info["table_min"]
        t_max = scene_info["table_max"]
        z_table = scene_info["z_table"]
    else:
        t_min = pts.min(axis=0)
        t_max = pts.max(axis=0)
        z_table = np.median(pts[:, 2])

    # Focus strictly on the tabletop area
    margin_xy = 0.05
    near_table = (
        (pts[:, 0] >= t_min[0] - margin_xy) & (pts[:, 0] <= t_max[0] + margin_xy) &
        (pts[:, 1] >= t_min[1] - margin_xy) & (pts[:, 1] <= t_max[1] + margin_xy) &
        (pts[:, 2] >= z_table - 0.05) & (pts[:, 2] <= z_table + 0.50)
    )

    t_pts = pts[near_table]
    t_cols = cols[near_table] if cols is not None else None

    if len(t_pts) == 0:
        t_pts = pts
        t_cols = cols

    center_xy = 0.5 * (t_min[:2] + t_max[:2])
    span_x = float(t_max[0] - t_min[0]) + 2 * margin_xy
    span_y = float(t_max[1] - t_min[1]) + 2 * margin_xy
    max_span = max(span_x, span_y, 1e-3)

    scale = (size * 0.88) / max_span
    cx, cy = size / 2.0, size / 2.0

    # Top-down projection: X -> image X (u), Y -> image Y (inverted, v)
    u = np.rint(cx + (t_pts[:, 0] - center_xy[0]) * scale).astype(int)
    v = np.rint(cy - (t_pts[:, 1] - center_xy[1]) * scale).astype(int)

    valid = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    rgb_img = np.full((size, size, 3), 255, dtype=np.uint8)
    depth_img = np.zeros((size, size), dtype=np.float64)

    # Sort so higher objects (higher Z) are drawn in front
    order = np.argsort(t_pts[valid, 2])
    u_val = u[valid][order]
    v_val = v[valid][order]
    z_val = t_pts[valid, 2][order]

    if t_cols is not None:
        bgr = np.clip(t_cols[valid, ::-1] * 255.0, 0, 255).astype(np.uint8)[order]
    else:
        # Depth shading fallback
        z_norm = (z_val - z_val.min()) / max(float(z_val.max() - z_val.min()), 1e-4)
        gray = (z_norm * 255).astype(np.uint8)
        bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)[:, 0, :]

    # Splat points with radius 2 to ensure solid surface without pinholes
    radius = max(2, int(round(scale * 0.008)))
    for ui, vi, col, zi in zip(u_val, v_val, bgr, z_val):
        cv2.circle(rgb_img, (ui, vi), radius, col.tolist(), -1)
        cv2.circle(depth_img, (ui, vi), radius, float(zi), -1)

    proj_meta = {
        "center_xy": center_xy,
        "scale": scale,
        "cx": cx,
        "cy": cy,
        "size": size,
        "z_table": z_table,
    }

    return rgb_img, depth_img, proj_meta


def match_box_to_object(box, objects, proj_meta):
    """
    Given a 2D bounding box [x1, y1, x2, y2] on the tabletop overview image,
    find the best matching 3D object cluster.
    """
    while isinstance(box, (list, tuple)) and len(box) == 1 and isinstance(box[0], (list, tuple)):
        box = box[0]
    x1, y1, x2, y2 = box
    box_cx = 0.5 * (x1 + x2)
    box_cy = 0.5 * (y1 + y2)

    cx = proj_meta["cx"]
    cy = proj_meta["cy"]
    scale = proj_meta["scale"]
    center_xy = proj_meta["center_xy"]

    best_obj = None
    best_dist = float("inf")

    for obj in objects:
        obj_center = obj["center"]
        u_obj = cx + (obj_center[0] - center_xy[0]) * scale
        v_obj = cy - (obj_center[1] - center_xy[1]) * scale

        # Check if object center is inside or close to the box
        inside = (x1 - 10 <= u_obj <= x2 + 10) and (y1 - 10 <= v_obj <= y2 + 10)
        dist = np.hypot(box_cx - u_obj, box_cy - v_obj)

        if inside:
            if dist < best_dist:
                best_dist = dist
                best_obj = obj
        elif best_obj is None and dist < best_dist:
            best_dist = dist
            best_obj = obj

    return best_obj



def extract_object_from_mask(mask: np.ndarray, points: np.ndarray, colors: np.ndarray,
                             scene_info: dict, proj_meta: dict, name: str = "selected_object", obj_id: int = 1):
    """
    Backproject a 2D segmentation mask from the tabletop overview image into 3D points.
    Filters points strictly resting above the tabletop plane.
    """
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64) if colors is not None else None

    plane = scene_info["plane_model"]
    a, b, c, d = plane
    dist = a * pts[:, 0] + b * pts[:, 1] + c * pts[:, 2] + d

    cx, cy = proj_meta["cx"], proj_meta["cy"]
    scale = proj_meta["scale"]
    center_xy = proj_meta["center_xy"]
    size = proj_meta.get("size", mask.shape[0])

    u = np.rint(cx + (pts[:, 0] - center_xy[0]) * scale).astype(int)
    v = np.rint(cy - (pts[:, 1] - center_xy[1]) * scale).astype(int)

    valid = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    in_mask = np.zeros(len(pts), dtype=bool)
    in_mask[valid] = mask[v[valid], u[valid]] > 0

    obj_mask = in_mask & (dist > 0.002) & (dist < 0.55)
    obj_pts = pts[obj_mask]
    if len(obj_pts) < 15:
        obj_mask = in_mask & (dist > -0.015) & (dist < 0.55)
        obj_pts = pts[obj_mask]
    if len(obj_pts) < 15:
        return None

    obj_cols = cols[obj_mask] if cols is not None else None
    b_min, b_max = obj_pts.min(axis=0), obj_pts.max(axis=0)
    center = 0.5 * (b_min + b_max)
    extent = b_max - b_min

    return {
        "id": int(obj_id),
        "name": name,
        "points": obj_pts,
        "colors": obj_cols,
        "center": center,
        "extent": extent,
        "bbox_min": b_min,
        "bbox_max": b_max,
        "mask": obj_mask,
    }



def save_sam_debug_visualizations(image_bgr: np.ndarray, mask: np.ndarray, box: list = None,
                                  output_dir: str = "output", prefix: str = "sam2",
                                  label: str = "Object", score: float = None):
    """
    Saves visual artifacts for inspecting SAM / SAM2 segmentation:
    1. Binary mask ({prefix}_mask.png)
    2. Visual overlay with translucent mask + boundary contour + bounding box ({prefix}_overlay.png)
    3. Segmented object cutout on dark background ({prefix}_cutout.png)
    """
    os.makedirs(output_dir, exist_ok=True)
    mask_bool = (mask > 0)
    mask_u8 = mask_bool.astype(np.uint8) * 255

    # 1. Pure binary mask
    mask_path = os.path.join(output_dir, f"{prefix}_mask.png")
    cv2.imwrite(mask_path, mask_u8)

    # 2. Visual overlay on original image
    overlay = image_bgr.copy()
    color = (0, 220, 100)  # Bright green tint
    tint = np.zeros_like(overlay)
    tint[mask_bool] = color
    overlay[mask_bool] = cv2.addWeighted(overlay, 0.60, tint, 0.40, 0)[mask_bool]

    # Draw mask contours in cyan/yellow
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

    # Draw bounding box
    if box is not None:
        x1, y1, x2, y2 = [int(round(c)) for c in box]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 140, 255), 2)
        text = f"{label}" + (f" ({score:.2f})" if score is not None else "")
        cv2.putText(overlay, text, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)

    overlay_path = os.path.join(output_dir, f"{prefix}_overlay.png")
    cv2.imwrite(overlay_path, overlay)

    # 3. Cutout on dark background
    cutout = np.zeros_like(image_bgr)
    cutout[mask_bool] = image_bgr[mask_bool]
    cutout_path = os.path.join(output_dir, f"{prefix}_cutout.png")
    cv2.imwrite(cutout_path, cutout)

    print(f"  [SAM2 Debug] Saved binary mask: {mask_path}")
    print(f"  [SAM2 Debug] Saved visual overlay: {overlay_path}")
    print(f"  [SAM2 Debug] Saved object cutout: {cutout_path}")
    return mask_path, overlay_path, cutout_path
