import numpy as np
import cv2
import open3d as o3d
import matplotlib.pyplot as plt
import math
from pathlib import Path
from scipy.ndimage import percentile_filter

try:  # config.py lives next to this file; tolerate direct-script execution
    from config import STRUCTURAL_HOLE_MIN_AREA
except Exception:  # pragma: no cover - fallback keeps ``python view_plot.py`` working
    STRUCTURAL_HOLE_MIN_AREA = 40

FX_MATH = 256 / (2 * math.tan(math.pi / 6))
ALL_VIEWS = (
    "top", "front", "front_left", "left", "behind_left",
    "behind", "behind_right", "right", "front_right",
)

def get_view_axes(view="top", angle_rad=0.0):
    """
    Return the exact (right, down, look) 3D vectors for the camera.
    Supports 'top' plus 8 horizontal side views spaced every 45 degrees.
    """
    s = math.sqrt(0.5)  # sin(45°) = cos(45°) = 0.70710678
    if view == "top":
        right, down, look = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    elif view == "front":
        right, down, look = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])
    elif view == "front_left":
        right, down, look = np.array([s, s, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([s, -s, 0.0])
    elif view == "left":
        right, down, look = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    elif view == "behind_left":
        right, down, look = np.array([-s, s, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([s, s, 0.0])
    elif view == "behind":
        right, down, look = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])
    elif view == "behind_right":
        right, down, look = np.array([-s, -s, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([-s, s, 0.0])
    elif view == "right":
        right, down, look = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0])
    elif view == "front_right":
        right, down, look = np.array([s, -s, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([-s, -s, 0.0])
    else:
        raise ValueError(f"Unknown view '{view}'. Expected one of {ALL_VIEWS}")

    if angle_rad != 0.0:
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        Rz = np.array([
            [cos_a, -sin_a, 0.0],
            [sin_a,  cos_a, 0.0],
            [ 0.0,    0.0,  1.0]
        ])
        right = Rz @ right
        down = Rz @ down
        look = Rz @ look

    return right, down, look
def filter_point_cloud_outliers(points, colors=None, nb_neighbors=20, std_ratio=3.0, radial_mult=2.2):
    """Remove isolated 3D outlier points (e.g. 3-5 stray points far from the object)
    so they cannot blow up bounding boxes or camera standoff distances.
    """
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors) if (colors is not None and len(colors) == len(pts)) else None
    if pts.ndim != 2 or len(pts) < 10:
        return pts, cols

    # 1. Remove non-finite rows (NaN / Inf)
    finite_mask = np.all(np.isfinite(pts), axis=1)
    if not np.all(finite_mask):
        pts = pts[finite_mask]
        if cols is not None:
            cols = cols[finite_mask]
    if len(pts) < 10:
        return pts, cols

    # 2. Global robust radial clamp around the 3D median:
    #    3-5 outliers out of thousands of points are <0.5% of the cloud, so the
    #    99th-percentile radius (r99) sits strictly on the real object.
    med = np.median(pts, axis=0)
    radii = np.linalg.norm(pts - med, axis=1)
    r99 = float(np.percentile(radii, 99.0))
    if r99 > 1e-6:
        rad_mask = radii <= (radial_mult * r99)
        if np.count_nonzero(rad_mask) >= max(10, int(0.5 * len(pts))):
            pts = pts[rad_mask]
            if cols is not None:
                cols = cols[rad_mask]

    # 3. Local k-NN statistical outlier removal (catches small clusters of 3-5 points)
    if len(pts) > nb_neighbors:
        try:
            pcd_clean = o3d.geometry.PointCloud()
            pcd_clean.points = o3d.utility.Vector3dVector(pts)
            _, ind = pcd_clean.remove_statistical_outlier(
                nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio)
            )
            ind = np.asarray(ind, dtype=np.int64)
            if len(ind) >= max(10, int(0.5 * len(pts))):
                pts = pts[ind]
                if cols is not None:
                    cols = cols[ind]
        except Exception:
            pass

    return pts, cols


def build_view(points, colors=None, view="top", fx=FX_MATH, fy=FX_MATH, cfg=None,
               angle_rad=0.0, fill_holes=True, min_hole_area=None, clean_outliers=False):
    """Project a point cloud into the requested camera view using 3D Hidden Point Removal.

    Besides the depth map and the RGB projection, the returned dict reports the
    two silhouettes that the grasp stage needs:

    ``mask_filled``
        Every enclosed background region closed - the historical silhouette.
        Use it for grasps that span the outer contour.
    ``mask_unfilled``
        Point-cloud pinholes closed but *structural* holes (mug handle, ring,
        cavity) left open. Identical to ``mask_filled`` when the view has no
        structural hole.
    ``has_holes``
        True only when at least one enclosed region is at least
        ``min_hole_area`` px. Callers use it as a zero-cost guard: when it is
        False the two masks are identical, so a second grasp pass would only
        recompute the same candidates.
    """
    
    # Fallback if no config is passed
    if cfg is None:
        from grasp2d import load_config
        cfg = load_config(None)
        
    size = cfg.image_size
    target_span = cfg.target_span
    cx, cy = size / 2.0, size / 2.0
    
    right, down, look = get_view_axes(view, angle_rad=angle_rad)

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        raise ValueError("point cloud needs at least 3 points")

    # Strip far-flung 3D outlier points before computing bounding box & camera standoff
    if clean_outliers:
        pts, colors = filter_point_cloud_outliers(pts, colors)
    # Keep track of original colors before HPR filtering
    cols = None
    has_real_colors = False
    if colors is not None:
        c_arr = np.asarray(colors, dtype=np.float64)
        if c_arr.shape[0] == pts.shape[0] and c_arr.shape[1] >= 3:
            cols = c_arr
            std_c = float(np.std(cols[:, :3]))
            mean_c = float(np.mean(cols[:, :3]))
            if std_c > 0.02 and mean_c < 0.98:
                has_real_colors = True

    # 1. Compute bounding box & camera eye on the full object so framing stays identical
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    bbox_ctr = 0.5 * (mins + maxs)
    rel_all = pts - bbox_ctr
    along_all = rel_all @ look
    span = max(float(np.ptp(rel_all @ right)), float(np.ptp(rel_all @ down)))
    if span <= 0:
        span = 1e-6

    standoff = fx * span / float(target_span)
    min_along = float(along_all.min())
    eye = bbox_ctr + look * (min_along - standoff)
    ctr_x, ctr_y, zc = float(eye[0]), float(eye[1]), float(eye[2])

    # ==========================================================
    # 3D HIDDEN POINT REMOVAL (Katz Spherical Flipping)
    # ==========================================================
    enable_cull = getattr(cfg, "enable_culling", True)
    if enable_cull and len(pts) >= 4:
        try:
            pcd_tmp = o3d.geometry.PointCloud()
            pcd_tmp.points = o3d.utility.Vector3dVector(pts)
            
            # Per Open3D / Katz paper: radius should be ~100x the bounding box diameter
            diameter = float(np.linalg.norm(maxs - mins))
            hpr_radius = max(diameter * 100.0, 1.0)
            
            _, pt_map = pcd_tmp.hidden_point_removal(eye, hpr_radius)
            if len(pt_map) >= 3:
                vis_idx = np.asarray(pt_map, dtype=np.int64)
                pts = pts[vis_idx]
                if cols is not None:
                    cols = cols[vis_idx]
        except Exception as e:
            # Fallback to all points if Qhull encounters a degenerate coplanar cloud
            pass
    # ==========================================================

    # 2. Project only the visible 3D points into the 2D camera plane
    rel = pts - bbox_ctr
    along = rel @ look
    depth = np.clip(along - min_along + standoff, 1e-6, None)
    u = cx + fx * (rel @ right) / depth
    v = cy + fy * (rel @ down) / depth
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)

    inside = (ui >= 0) & (ui < size) & (vi >= 0) & (vi < size)
    if not np.any(inside):
        raise RuntimeError(f"Projected point cloud falls outside the {view} image.")

    flat = (vi[inside] * size + ui[inside])
    d_in = depth[inside]
    order = np.argsort(-d_in)

    depth_flat = np.zeros(size * size, dtype=np.float64)
    depth_flat[flat[order]] = d_in[order]
    valid_flat = np.zeros(size * size, dtype=bool)
    valid_flat[flat] = True

    color_flat = np.full((size * size, 3), 255, dtype=np.uint8)
    if has_real_colors and cols is not None:
        cols_bgr = np.clip(cols[:, :3][:, ::-1] * 255.0, 0, 255).astype(np.uint8)
        color_flat[flat[order]] = cols_bgr[inside][order]

    depth = depth_flat.reshape(size, size)
    valid = valid_flat.reshape(size, size)
    rgb = color_flat.reshape(size, size, 3)

    # 3. Silhouette = valid pixels, bridge sparse point cloud dots, then measure the
    #    enclosed regions that survive bridging. They come in two flavours:
    #      * pinholes    - sparse sampling gaps. Left open they shred the medial-axis
    #                      skeleton, so they are ALWAYS filled in both masks.
    #      * structural  - real topological openings (mug handle, ring, cavity). They
    #                      stay open in ``mask_unfilled`` so a second 2D pass can pinch
    #                      the hole wall, and are closed in ``mask_filled`` for grasps
    #                      that span the outer silhouette.
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bridged = cv2.dilate(valid.astype(np.uint8), bridge_kernel, iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(bridged, cv2.MORPH_CLOSE, kernel, iterations=2)
    flood = closed.copy()
    flood_mask = np.zeros((size + 2, size + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 1)
    all_holes = (flood == 0).astype(np.uint8)

    if min_hole_area is None:
        min_hole_area = getattr(cfg, "min_hole_area", STRUCTURAL_HOLE_MIN_AREA)
    min_hole_area = max(1, int(min_hole_area))

    n_holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(all_holes, 8)
    pinholes = np.zeros_like(all_holes)
    structural_holes = np.zeros_like(all_holes)
    structural_areas = []
    for h_lbl in range(1, n_holes):
        area = int(hole_stats[h_lbl, cv2.CC_STAT_AREA])
        if area < min_hole_area:
            pinholes[hole_labels == h_lbl] = 1
        else:
            structural_holes[hole_labels == h_lbl] = 1
            structural_areas.append(area)

    has_holes = bool(np.any(structural_holes))
    raw_unfilled = ((closed | pinholes) > 0).astype(np.uint8)
    raw_filled = ((raw_unfilled | structural_holes) > 0).astype(np.uint8)

    def _clean_components(binary_mask):
        """Drop specks smaller than 0.2% of the canvas; never return an empty mask."""
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
        keep = np.zeros_like(binary_mask)
        min_area = max(20, int(0.002 * binary_mask.size))
        for lbl in range(1, n_lab):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == lbl] = 1
        if not np.any(keep) and n_lab > 1:
            largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            keep[labels == largest_lbl] = 1
        return keep * 255

    mask_filled = _clean_components(raw_filled)
    # No structural hole -> the unfilled silhouette is the filled one, so callers
    # can compare them byte-for-byte and skip the second grasp pass.
    mask_unfilled = _clean_components(raw_unfilled) if has_holes else mask_filled.copy()
    silhouette = mask_filled if fill_holes else mask_unfilled

    depth_filled = depth.copy()
    need = (silhouette > 0) & (~valid)
    inds = None
    if need.any() and valid.any():
        try:
            from scipy import ndimage
            _, inds = ndimage.distance_transform_edt(~valid, return_indices=True)
            depth_filled[need] = depth[inds[0][need], inds[1][need]]
        except Exception:
            depth_filled[need] = float(np.median(depth[valid]))
    depth_filled[silhouette == 0] = 0.0

    pic = np.full((size, size, 3), 255, np.uint8)
    obj = depth_filled > 0
    if np.any(obj):
        zmin, zmax = depth_filled[obj].min(), depth_filled[obj].max()
        norm = np.zeros_like(depth_filled)
        if zmax > zmin:
            norm[obj] = (depth_filled[obj] - zmin) / (zmax - zmin)
        gray = (norm * 255).astype(np.uint8)
        pic = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        pic[~obj] = (255, 255, 255)

    if has_real_colors and np.any(valid):
        rgb_filled = rgb.copy()
        if inds is not None and need.any():
            rgb_filled[need] = rgb[inds[0][need], inds[1][need]]
        rgb_filled[silhouette == 0] = [255, 255, 255]
        out_rgb = rgb_filled
    else:
        out_rgb = pic

    return {
        "depth": depth_filled.astype(np.float64),
        "mask": silhouette,
        "mask_filled": mask_filled,
        "mask_unfilled": mask_unfilled,
        "has_holes": has_holes,
        "n_structural_holes": len(structural_areas),
        "structural_hole_area": int(structural_holes.sum()),
        "rgb": out_rgb,
        "ctr_x": ctr_x, "ctr_y": ctr_y, "zc": zc, "standoff": standoff,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy, "size": size,
        "view": view, "right": right, "down": down, "look": look, "eye": eye,
    }

def load_point_cloud(path):
    """Load a point cloud (.ply/.pcd) or mesh (.ply/.obj/etc.) with Open3D."""
    path_str = str(path)
    suffix = Path(path_str).suffix.lower()

    if suffix in {".obj", ".stl", ".off", ".gltf", ".glb", ".fbx", ".ply"}:
        try:
            mesh = o3d.io.read_triangle_mesh(path_str, enable_post_processing=True)
            if mesh.has_triangles():
                extent = mesh.get_max_bound() - mesh.get_min_bound()
                if np.max(extent) > 2.0:
                    mesh.scale(0.001, center=(0, 0, 0))
                if mesh.has_textures() or len(mesh.vertices) < 50000:
                    sampled = mesh.sample_points_uniformly(max(100000, len(mesh.vertices)))
                    return np.asarray(sampled.points), (np.asarray(sampled.colors) if sampled.has_colors() else None)
                return np.asarray(mesh.vertices), (np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None)
        except Exception:
            pass

    pcd = o3d.io.read_point_cloud(path_str)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    if len(points) > 0:
        points, colors = filter_point_cloud_outliers(points, colors)
        extent = np.ptp(points, axis=0) if hasattr(np, "ptp") else points.ptp(axis=0)
        if np.max(extent) > 2.0:
            points = points * 0.001
    return points, colors




if __name__ == "__main__":
    # 1. Load the banana point cloud
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent
    PARENT_DIR = PROJECT_ROOT.parent          # one folder back
    AGENT_DIR = PARENT_DIR / "data"
    cloud_path = AGENT_DIR / "banana_pcd.ply"
    # cloud_path = AGENT_DIR / "apple.ply"
    # cloud_path = AGENT_DIR / "cup.ply"
    # cloud_path = AGENT_DIR / "toy_airplane.ply"

    try:
        points, colors = load_point_cloud(cloud_path)
    except Exception as e:
        print(f"Failed to load point cloud. Make sure {cloud_path} exists. Error: {e}")
        exit()
        
    # 2. Define the five hardcoded views
    views_to_plot = ["top", "front", "behind", "left", "right"]
