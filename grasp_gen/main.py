"""
auto_grasp.py
-------------
Generic 3D grasp generation entry point:
Supports BOTH:
1) 3D tabletop scenes (e.g. data/id1.ply):
   - Automatically detects tabletop support plane via RANSAC.
   - Segments and isolates individual objects resting on the table.
   - Generates precision 3D grasps directly on target objects (NOT on walls or floors!).
   - Full support for dino_sam (prompting by object name), manually_detection (GUI box selection),
     silhouette, sam_auto, and OpenCV methods.
   - Overlays hardware-ready 3D grippers onto the full scene in Open3D.
2) Isolated 3D CAD objects (e.g. data/banana2/textured.obj, apple.ply, cup.ply):
   - Multi-view 2D projections (top, front, behind, left, right).
   - Generates segmentation masks using the chosen method.
   - Unprojects into 3D world coordinates.

Interactive run (with masking method menu):
    python auto_grasp.py --input data/id1.ply

Non-interactive / scripted run:
    python auto_grasp.py --input data/id1.ply --mask-method silhouette --no-vis
    python auto_grasp.py --input data/id1.ply --mask-method dino_sam --prompt "box"
    python auto_grasp.py --input data/id1.ply --mask-method manually_detection
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import warnings
from pathlib import Path

# Suppress noisy transformer / library warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*labels.*text_labels.*")
try:
    import transformers.utils.logging as _hf_logging  # type: ignore
    _hf_logging.set_verbosity_error()
except Exception:
    pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
AGENT_DIR = os.path.join(PROJECT_ROOT, "Files")
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

import cv2
import numpy as np
import open3d as o3d

# Mask providers
import mask_base  # noqa: F401
import mask_opencv  # noqa: F401
import mask_sam  # noqa: F401
import mask_sam2  # noqa: F401
from mask_base import get_mask_provider, list_mask_providers
from mask_sam import detect_boxes_for_phrase, load_gdino
from mask_sam2 import _select_box_tkinter

from view_plot import ALL_VIEWS, load_point_cloud, build_view, get_view_axes, filter_point_cloud_outliers
from grasp2d import generate_grasps_for_view, load_config, draw_2d_grasps, create_multiview_montage
from grasp_utils import grasps_too_close
from grasp3d import (
    calculate_surface_normal_and_angles,
    calculate_grasp_3d_pose,
    build_gripper_from_normal,
    cam_to_world,
    build_grasp_geometry,
    is_valid_grasp_3d,
    render_multi_angle_3d,
    DEPTH_EPS,
    FX,
    VIEW_COLORS,
    preprocess_depth,
)
from scene_utils import (
    is_scene_point_cloud,
    extract_scene_objects,
    render_tabletop_overview,
    match_box_to_object,
    extract_object_from_mask,
    save_sam_debug_visualizations,
)


# Supported 3D geometry file extensions
MESH_EXTS = {".obj", ".stl", ".off", ".gltf", ".glb", ".fbx"}
CLOUD_EXTS = {".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts", ".npz", ".npy"}
PLY_EXT = ".ply"
ALL_EXTS = MESH_EXTS | CLOUD_EXTS | {PLY_EXT}

# OpenCV sub-menu options
OPENCV_SUBMENU = [
    ("color_keying", "OpenCV color keying - uniform background (fast, no AI)"),
    ("grabcut", "OpenCV GrabCut - single object, any background (no AI)"),
    ("watershed", "OpenCV watershed - several objects, any background (no AI)"),
]

# Interactive top-level menu matching 2D grasp generation
MASK_MENU = [
    ("silhouette", "3D geometric silhouette - direct point cloud projection (fastest, exact, no AI)"),
    ("OpenCV_methods", "OpenCV classical methods (color_keying, grabcut, watershed)"),
    ("dino_sam", "Grounding DINO + SAM2 - segment named objects (AI)"),
    ("sam_auto", "SAM automatic - segment everything (AI, local checkpoint)"),
    ("sam2_auto", "SAM2 automatic - segment everything, sharper masks (AI)"),
    ("manually_detection", "Manual bounding box selection -> SAM2 segmentation (AI)"),
    ("from_file", "your own mask image files (one file per object)"),
]


# ---------------------------------------------------------------------------
# Step 1: Interactive masking-method menu
# ---------------------------------------------------------------------------
def _pick_opencv_submethod_interactive() -> str:
    print("\nStep 1a: Choose OpenCV method:")
    for idx, (name, desc) in enumerate(OPENCV_SUBMENU, start=1):
        print(f"  {idx}) {name:<14} {desc}")
    while True:
        try:
            raw = input("Your choice (number or name): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(1)
        if not raw:
            continue
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(OPENCV_SUBMENU):
                return OPENCV_SUBMENU[idx - 1][0]
            print(f"Please enter 1-{len(OPENCV_SUBMENU)}.")
            continue
        raw_norm = raw.lower().replace("-", "_")
        for name, _ in OPENCV_SUBMENU:
            if raw_norm == name.lower():
                return name
        print("Invalid choice, please retry.")


def _pick_method_interactive() -> str:
    print("\nStep 1: Choose segmentation method:")
    for idx, (name, desc) in enumerate(MASK_MENU, start=1):
        print(f"  {idx}) {name:<20} {desc}")
    while True:
        try:
            raw = input("Your choice (number or name): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(1)
        if not raw:
            continue
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(MASK_MENU):
                choice = MASK_MENU[idx - 1][0]
                if choice == "OpenCV_methods":
                    return _pick_opencv_submethod_interactive()
                return choice
            print(f"Please enter 1-{len(MASK_MENU)}.")
            continue
        raw_norm = raw.lower().replace("-", "_")
        if raw_norm in ("opencv_methods", "opencv"):
            return _pick_opencv_submethod_interactive()
        for name, _ in MASK_MENU:
            if raw_norm == name.lower():
                return name
        print("Invalid choice, please retry.")


def _prompt_for_method_interactive(method: str) -> dict:
    kwargs = {}
    if method == "dino_sam":
        while True:
            try:
                prompt = input("Enter text prompt (e.g. 'cup', 'box', 'can', 'bottle', or 'all'): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nAborted.")
                sys.exit(1)
            if prompt:
                kwargs["prompt"] = prompt
                break
            print("Prompt cannot be empty.")
    elif method in ("color_keying", "watershed"):
        try:
            ans = input("Keep only largest object? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            sys.exit(1)
        kwargs["single_object"] = ans in ("y", "yes")
    elif method == "from_file":
        while True:
            try:
                paths = input("Enter space-separated mask file paths: ").strip().split()
            except (EOFError, KeyboardInterrupt):
                print("\nAborted.")
                sys.exit(1)
            if paths:
                kwargs["mask_files"] = paths
                break
            print("Mask paths cannot be empty.")
    return kwargs


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate 3D grasps for objects in a point cloud scene or isolated CAD model."
    )
    parser.add_argument(
        "--input", "-i", default=None,
        help="Input 3D model (.ply, .obj, .stl, etc.). Default: 'data/id1.ply'"
    )
    parser.add_argument(
        "--config", "-c", default=None,
        help="Path to optional JSON configuration file. Default: None (uses Files/config.py)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory to save 2D grasp images, multi-view montage, and output files. Default: 'output/'"
    )
    parser.add_argument(
        "--csv-output", "-o", default="all_views_grasps.csv",
        help="Output CSV path. Default: 'all_views_grasps.csv'"
    )
    parser.add_argument(
        "--mask-method", "-m", default=None,
        help="Segmentation backend; when omitted, an interactive menu is shown. "
             "Available: " + ", ".join(list_mask_providers()) + ", OpenCV_methods, silhouette"
    )
    parser.add_argument(
        "--mode", choices=("auto", "scene", "object"), default=None,
        help="Processing mode: 'auto' (detects scene vs single object), 'scene' (tabletop scene mode), or 'object' (isolated CAD model mode)."
    )
    parser.add_argument(
        "--target-object", default=None,
        help="Target specific object ID or 'all' in scene mode (e.g. --target-object 10)."
    )
    parser.add_argument(
        "--max-scene-objects", type=int, default=None,
        help="Maximum number of tabletop objects to process in scene mode (default: 8)."
    )
    parser.add_argument(
        "--prompt", default=None,
        help="Text prompt for dino_sam, e.g. 'cup', 'box', 'can', 'bottle', or 'all'."
    )
    parser.add_argument(
        "--box", nargs="+", default=None, metavar="X1,Y1,X2,Y2",
        help="Optional bounding box(es) for manually_detection, in image pixels, "
             "e.g. --box 50,50,200,200. If omitted, an interactive window opens."
    )
    parser.add_argument(
        "--mask-files", nargs="*", default=None,
        help="Mask image files for from_file (one per object)."
    )
    parser.add_argument(
        "--single-object", action="store_true",
        help="Keep one mask (OpenCV methods)."
    )
    parser.add_argument(
        "--box-threshold", type=float, default=None,
        help="DINO box threshold (default 0.25)."
    )
    parser.add_argument(
        "--text-threshold", type=float, default=None,
        help="DINO text threshold (default 0.10)."
    )
    parser.add_argument(
        "--max-objects", type=int, default=None,
        help="Max DINO instances kept per phrase."
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Override top_k best grasps per view (default from config: 15)."
    )
    parser.add_argument(
        "--min-width", type=float, default=None,
        help="Minimum grasp width in pixels (default from config: 10.0)."
    )
    parser.add_argument(
        "--prune-distance", type=float, default=None,
        help="Duplicate grasp distance threshold in pixels (default from config: 15.0)."
    )
    parser.add_argument(
        "--prune-angle", type=float, default=None,
        help="Duplicate grasp angle threshold in degrees (default from config: 25.0)."
    )
    parser.add_argument(
        "--geometry-angle-tolerance", type=float, default=None,
        help="Angular tolerance of geometric checks in degrees (default from config: 10.0)."
    )
    parser.add_argument(
        "--middle-points-dist", type=float, default=None,
        help="Skeleton search spacing in 256 space (default from config: 30.0)."
    )
    parser.add_argument(
        "--best-diversity-dist", type=float, default=None,
        help="Min pixel distance between best grasps (default from config: 30.0)."
    )
    parser.add_argument(
        "--best-diversity-angle", type=float, default=None,
        help="Min angle difference (deg) between best grasps (default from config: 50.0)."
    )
    parser.add_argument(
        "--mask-cleanup", default=None, choices=("none", "light", "heavy"),
        help="Mask preprocessing cleanup mode (default from config: 'light')."
    )
    parser.add_argument(
        "--no-vis", action="store_true",
        help="Disable interactive 3D visualization window."
    )
    parser.add_argument(
        "--renderer", choices=("legacy", "gui"), default=None,
        help="Renderer backend: legacy (default, OpenGL) or gui (newer Filament renderer)."
    )
    parser.add_argument(
        "--point-size", type=float, default=None,
        help="Dot size for point clouds (default: 2.0)."
    )
    parser.add_argument(
        "--grasp-radius", type=float, default=None,
        help="Radius in meters of each grasp tube in the 3D window (default from config: 0.004). "
             "Increase to make grasp annotations thicker."
    )
    parser.add_argument(
        "--grasp-style", choices=("tube", "line"), default=None,
        help="Grasp annotation style: 'tube' (default, real 3D thickness) or 'line' (legacy LineSet)."
    )
    parser.add_argument(
        "--background", type=float, nargs=3, default=None,
        metavar=("R", "G", "B"), help="Window background color (0..1, default: 0.08 0.08 0.10)."
    )
    parser.add_argument(
        "--show-frame", action="store_true",
        help="Show RGB coordinate frame axes relative to the object."
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Hide model-loading info prints."
    )
    parser.add_argument(
        "--no-align", action="store_true",
        help="Do not auto-rotate camera views; keep canonical XYZ orientation of the 3D model."
    )
    return parser.parse_args(), parser


# ---------------------------------------------------------------------------
# 3D Geometry Loading and Processing
# ---------------------------------------------------------------------------
def _clean_mesh_outliers(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Remove unreferenced vertices and tiny disconnected floating triangles far from the mesh."""
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if len(mesh.triangles) > 20:
        try:
            tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
            tri_clusters = np.asarray(tri_clusters)
            cluster_n_tris = np.asarray(cluster_n_tris)
            largest_n = int(np.max(cluster_n_tris))
            remove_mask = cluster_n_tris[tri_clusters] < min(15, max(2, int(0.01 * largest_n)))
            if np.any(remove_mask) and not np.all(remove_mask):
                mesh.remove_triangles_by_mask(remove_mask)
                mesh.remove_unreferenced_vertices()
        except Exception:
            pass
    mesh.compute_vertex_normals()
    return mesh

def _extract_points_and_colors_from_npz(p: Path):
    """Extract (points, colors) from a .npz or .npy file.
    Supports (N, 3), (N, 6), and organized (H, W, 3) point cloud arrays.
    """
    data = np.load(str(p), allow_pickle=True)

    # If a 0-d object dict was saved inside the .npz/.npy, unwrap it
    if isinstance(data, np.ndarray) and data.ndim == 0 and isinstance(data.item(), dict):
        data = data.item()

    pts = None
    cols = None

    if isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr.reshape(-1, arr.shape[2])
        if arr.ndim == 2 and arr.shape[1] >= 3:
            pts = arr[:, :3]
            if arr.shape[1] >= 6:
                cols = arr[:, 3:6]
    else:
        keys = list(data.keys())
        # If a nested dict is stored under 'arr_0' or 'data', unwrap it
        if len(keys) == 1 and isinstance(data[keys[0]], np.ndarray) and data[keys[0]].ndim == 0:
            inner = data[keys[0]].item()
            if isinstance(inner, dict):
                data = inner
                keys = list(data.keys())

        pt_keys = ("xyz", "points", "pts", "pc", "point_cloud", "coords", "vertices", "arr_0")
        col_keys = ("rgb", "colors", "color", "pts_color", "vertex_colors")

        for k in pt_keys:
            if k in data:
                cand = np.asarray(data[k])
                if cand.ndim == 3 and cand.shape[2] >= 3:
                    cand = cand.reshape(-1, cand.shape[2])
                if cand.ndim == 2 and cand.shape[1] >= 3 and np.issubdtype(cand.dtype, np.number):
                    pts = cand[:, :3].astype(np.float64)
                    if cand.shape[1] >= 6:
                        cols = cand[:, 3:6].astype(np.float64)
                    break

        # Fallback: pick the first numeric array shaped (N, >=3) or (H, W, >=3)
        if pts is None:
            for k in keys:
                cand = np.asarray(data[k])
                if cand.ndim == 3 and cand.shape[2] >= 3:
                    cand = cand.reshape(-1, cand.shape[2])
                if cand.ndim == 2 and cand.shape[1] >= 3 and np.issubdtype(cand.dtype, np.number):
                    pts = cand[:, :3].astype(np.float64)
                    if cand.shape[1] >= 6:
                        cols = cand[:, 3:6].astype(np.float64)
                    break

        if cols is None:
            for k in col_keys:
                if k in data:
                    c_cand = np.asarray(data[k])
                    if c_cand.ndim == 3 and c_cand.shape[2] >= 3:
                        c_cand = c_cand.reshape(-1, c_cand.shape[2])
                    if c_cand.ndim == 2 and c_cand.shape[1] >= 3 and len(c_cand) == len(pts):
                        cols = c_cand[:, :3].astype(np.float64)
                        break

    if pts is None or len(pts) == 0:
        raise ValueError(f"Could not find a valid 3D point array in {p}")

    # Drop invalid NaN/Inf points and exact (0, 0, 0) background padding from depth maps
    valid_mask = np.all(np.isfinite(pts), axis=1) & (np.linalg.norm(pts, axis=1) > 1e-9)
    pts = pts[valid_mask]
    if cols is not None and len(cols) == len(valid_mask):
        cols = cols[valid_mask]
        if len(cols) > 0 and np.nanmax(cols) > 1.0:
            cols = np.clip(cols / 255.0, 0.0, 1.0)
        else:
            cols = np.clip(cols, 0.0, 1.0)
    else:
        cols = None

    if cols is None or len(cols) != len(pts):
        z_vals = pts[:, 2]
        z_min, z_max = float(np.percentile(z_vals, 2.0)), float(np.percentile(z_vals, 98.0))
        norm_z = np.clip((z_vals - z_min) / max(z_max - z_min, 1e-6), 0.0, 1.0)
        gray = (norm_z * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO).reshape(-1, 3)
        cols = bgr[:, ::-1].astype(np.float64) / 255.0

    return pts, cols

def load_geometry(path: str | Path):
    """
    Load `path` as an Open3D geometry and strip far-flung 3D outliers.
    Returns (kind, geometry) where kind is 'mesh' or 'pointcloud'.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such file: {p}")

    suffix = p.suffix.lower()

    # 1. Handle NumPy .npz / .npy point clouds
    if suffix in {".npz", ".npy"}:
        pts, cols = _extract_points_and_colors_from_npz(p)
        pts_clean, cols_clean = filter_point_cloud_outliers(pts, cols)
        if len(pts_clean) < len(pts):
            print(f"  -> Removed {len(pts) - len(pts_clean)} outlier point(s) from {suffix} cloud.")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_clean)
        if cols_clean is not None and len(cols_clean) == len(pts_clean):
            pcd.colors = o3d.utility.Vector3dVector(cols_clean)
        pcd.estimate_normals()
        return "pointcloud", pcd

    # 2. Handle standard triangle meshes
    if suffix in MESH_EXTS or suffix == PLY_EXT:
        mesh = o3d.io.read_triangle_mesh(str(p), enable_post_processing=True)
        if mesh.has_triangles():
            return "mesh", _clean_mesh_outliers(mesh)

    # 3. Handle standard Open3D point clouds (.pcd, .ply, .xyz, etc.)
    pcd = o3d.io.read_point_cloud(str(p))
    if len(pcd.points) > 0:
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors) if pcd.has_colors() else None
        pts_clean, cols_clean = filter_point_cloud_outliers(pts, cols)
        if len(pts_clean) < len(pts):
            print(f"  -> Removed {len(pts) - len(pts_clean)} outlier point(s) from point cloud.")
            pcd_clean = o3d.geometry.PointCloud()
            pcd_clean.points = o3d.utility.Vector3dVector(pts_clean)
            if cols_clean is not None:
                pcd_clean.colors = o3d.utility.Vector3dVector(cols_clean)
            pcd = pcd_clean
        if not pcd.has_normals():
            pcd.estimate_normals()
        return "pointcloud", pcd

    mesh = o3d.io.read_triangle_mesh(str(p), enable_post_processing=True)
    if mesh.has_triangles():
        return "mesh", _clean_mesh_outliers(mesh)

    raise ValueError(f"Could not read any geometry from {p}")

def describe_geometry(kind, geometry):
    """Human-readable summary of loaded 3D geometry."""
    bbox = geometry.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    print(f"  type        : {kind}")
    if kind == "mesh":
        print(f"  vertices    : {len(geometry.vertices)}")
        print(f"  triangles   : {len(geometry.triangles)}")
        print(f"  textures    : {len(geometry.textures)}"
              f"{' (texture will be shown)' if geometry.has_textures() else ''}")
        print(f"  vertex color: {geometry.has_vertex_colors()}")
    else:
        print(f"  points      : {len(geometry.points)}")
        print(f"  colors      : {geometry.has_colors()}")
    print(f"  size (xyz)  : {extent[0]:.4f} x {extent[1]:.4f} x {extent[2]:.4f}")
    print(f"  center      : {geometry.get_center().round(4).tolist()}")

def set_random_seeds(seed=42):
    """Ensure strict deterministic repeatability across all runs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import open3d as o3d
        o3d.utility.random.seed(seed)
    except Exception:
        pass


def prepare_pipeline_points(kind, geometry, sample_count=100000, seed=42):
    set_random_seeds(seed)
    """
    Extract (points, colors) numpy arrays for 2D multi-view projection.
    """
    if kind == "mesh":
        num_verts = len(geometry.vertices)
        if geometry.has_textures() or num_verts < 50000:
            target = max(sample_count, num_verts)
            o3d.utility.random.seed(seed)
            pcd = geometry.sample_points_uniformly(number_of_points=target)
            pts = np.asarray(pcd.points)
            cols = np.asarray(pcd.colors) if pcd.has_colors() else None
        else:
            pts = np.asarray(geometry.vertices)
            cols = np.asarray(geometry.vertex_colors) if geometry.has_vertex_colors() else None
        return pts, cols
    else:
        pts = np.asarray(geometry.points)
        cols = np.asarray(geometry.colors) if geometry.has_colors() else None
        return pts, cols


def _axes(geometry, factor=0.25):
    """Origin axes sized relative to the object, positioned at its center."""
    span = float(np.max(geometry.get_axis_aligned_bounding_box().get_extent()))
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=max(span * factor, 1e-3)
    )
    axes.translate(geometry.get_center())
    return axes


def show_legacy(
    kind,
    geometry,
    gripper_lines_list,
    title,
    point_size=2.0,
    line_width=15.0,
    show_frame=False,
    background=(0.08, 0.08, 0.10),
):
    """
    Open3D legacy OpenGL window.
    """
    vis = o3d.visualization.Visualizer()
    if not vis.create_window(
        window_name=f"3D Grasp Generation: {title}",
        width=1280,
        height=900,
    ):
        raise RuntimeError("legacy renderer could not create a window")

    vis.add_geometry(geometry)
    for glines in gripper_lines_list:
        vis.add_geometry(glines)

    if show_frame:
        vis.add_geometry(_axes(geometry))

    opt = vis.get_render_option()
    opt.background_color = np.asarray(background, dtype=float)
    opt.light_on = True
    if kind == "pointcloud":
        opt.point_size = float(point_size)
    if hasattr(opt, "line_width"):
        opt.line_width = float(line_width)

    vis.run()
    vis.destroy_window()


def show_gui(
    kind,
    geometry,
    gripper_lines_list,
    title,
    point_size=2.0,
    line_width=7.0,
    show_frame=False,
    background=(0.08, 0.08, 0.10),
):
    """
    Open3D modern (Filament) window.
    """
    import open3d.visualization.gui as gui
    import open3d.visualization.rendering as rendering

    bbox = geometry.get_axis_aligned_bounding_box()

    app = gui.Application.instance
    app.initialize()

    window = app.create_window(f"3D Grasp Generation: {title}", 1280, 900)
    scene_widget = gui.SceneWidget()
    scene_widget.scene = rendering.Open3DScene(window.renderer)
    scene_widget.scene.set_background(list(background) + [1.0])
    window.add_child(scene_widget)

    material = rendering.MaterialRecord()
    if kind == "mesh":
        material.shader = "defaultLit"
        material.base_color = [1.0, 1.0, 1.0, 1.0]
        if geometry.has_textures():
            material.albedo_img = geometry.textures[0]
    else:
        material.shader = "defaultUnlit"
        material.point_size = float(point_size)
    scene_widget.scene.add_geometry("object", geometry, material)

    line_mat = rendering.MaterialRecord()
    line_mat.shader = "unlitLine"
    line_mat.line_width = float(line_width)
    for idx, glines in enumerate(gripper_lines_list):
        mat = line_mat
        if isinstance(glines, o3d.geometry.TriangleMesh):
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            base = [1.0, 0.0, 1.0, 1.0]
            try:
                vcols = np.asarray(glines.vertex_colors)
                if vcols.shape[0] > 0:
                    base = [float(vcols[0, 0]), float(vcols[0, 1]), float(vcols[0, 2]), 1.0]
            except Exception:
                pass
            mat.base_color = base
        scene_widget.scene.add_geometry(f"gripper_{idx}", glines, mat)

    if show_frame:
        frame_material = rendering.MaterialRecord()
        frame_material.shader = "defaultUnlit"
        scene_widget.scene.add_geometry("axes", _axes(geometry), frame_material)

    scene_widget.setup_camera(60.0, bbox, bbox.get_center())

    def _on_layout(_layout):
        scene_widget.frame = window.content_rect

    window.set_on_layout(_on_layout)
    app.run()


# ---------------------------------------------------------------------------
# Isolated-object building blocks
# ---------------------------------------------------------------------------
# These three helpers are the single source of truth for the object mode: both
# ``run_pipeline`` below and ``tools/grasp_rule_funnel.py`` call them, so the
# tracer can never report a different grasp set than the real pipeline.
# کل تابع build_object_collision_context با این جایگزین شود:
def build_object_collision_context(geometry, points, cfg):
    """KD-tree collision structures for the object mode."""
    collision_kdtree = None
    try:
        pcd_geom = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        collision_kdtree = o3d.geometry.KDTreeFlann(pcd_geom)
    except Exception as e:
        print(f"  [Warning] Could not initialize KD-tree: {e}")

    return {
        "kdtree": collision_kdtree,
        "cloud_pts": np.asarray(points, dtype=np.float64),
    }


def build_mask_provider(method, provider_kwargs=None, cfg=None):
    """Instantiate the reusable mask provider for ``method``.

    ``None`` means "derive the mask from the projection inside every call"
    (silhouette). ``run_pipeline`` and ``tools/grasp_rule_funnel.py`` share this,
    so a mask backend behaves identically in both tools.
    """
    p_kwargs = dict(provider_kwargs or {})
    provider = None
    if method == "dino_sam":
        prompt = p_kwargs.get("prompt") or getattr(cfg, "dino_prompt", None)
        box_th = p_kwargs.get("box_threshold", getattr(cfg, "dino_box_threshold", 0.4))
        text_th = p_kwargs.get("text_threshold", getattr(cfg, "dino_text_threshold", 0.15))
        max_obj = p_kwargs.get("max_objects", getattr(cfg, "dino_max_objects", 3))
        provider = get_mask_provider(
            "dino_sam",
            prompt=prompt,
            box_threshold=box_th,
            text_threshold=text_th,
            max_objects=max_obj,
        )
    elif method in ("color_keying", "watershed"):
        single_obj = p_kwargs.get("single_object", getattr(cfg, "single_object", False))
        provider = get_mask_provider(method, single_object=single_obj)
    elif method == "grabcut":
        provider = get_mask_provider("grabcut")
    elif method in ("sam_auto", "sam2_auto"):
        provider = get_mask_provider(method)
    elif method == "from_file":
        files = (
            p_kwargs.get("mask_files")
            or p_kwargs.get("files")
            or getattr(cfg, "mask_files", None)
        )
        provider = get_mask_provider("from_file", mask_paths=files)
    return provider


def _merge_unique_2d_grasps(primary_grasps, secondary_grasps, dist_thresh=20.0,
                           angle_thresh=30.0):
    """Append ``secondary_grasps`` that are not duplicates of ``primary_grasps``.

    Duplicates are decided by ``grasp_utils.grasps_too_close`` - the same
    predicate ``pipeline.prune_grasps`` uses inside a single pass - so a merged
    pool is pruned exactly like a normal one. Survivors keep the filled-mask
    grasps first and are appended with fresh ranks.
    """
    merged = [dict(g) for g in (primary_grasps or [])]
    for cand in (secondary_grasps or []):
        try:
            new_grasp = tuple(float(v) for v in cand["grasp"])
        except (KeyError, TypeError, ValueError):
            continue
        if any(grasps_too_close(new_grasp, tuple(float(v) for v in existing["grasp"]),
                                dist_thresh, angle_thresh)
               for existing in merged):
            continue

        new_item = dict(cand)
        new_item["rank"] = len(merged) + 1
        new_item["hole_Aware"] = True
        merged.append(new_item)
    return merged


def generate_dual_mask_grasps_for_view(
    input_file,
    *,
    view_name,
    view_data,
    config_path=None,
    mask_method="silhouette",
    provider_kwargs=None,
    provider=None,
    cfg=None,
    points=None,
    colors=None,
    angle_rad=0.0,
    candidate_k=12,
):
    """2D grasp candidates for one view, with a hole-aware second pass on demand.

    Pass 1 always runs on ``view_data["mask_filled"]`` (structural holes closed),
    which is the historical behaviour and the only pass a solid object needs.
    Only when ``view_data["has_holes"]`` is True - the projection really contains
    a topological opening such as a mug handle, a ring or a cavity - does a second
    pass run on ``view_data["mask_unfilled"]`` (pinholes closed, structural hole
    left open), so grasps can pinch the hole wall instead of spanning across it.
    The two pools are merged with ``_merge_unique_2d_grasps``.

    ``view_data`` is reused rather than rebuilt, so the hidden-point-removal
    projection happens once per view. For a hole-free view the two masks are
    byte-identical and the function returns after pass 1 at zero extra cost.

    Note that the hole itself is a property of the *projection*, so pass 2 always
    grasps the silhouette-derived ``mask_unfilled`` - even when pass 1 used a
    learned mask provider (``color_keying``, SAM, ...). The provider therefore
    runs once per view, not twice.

    Returns ``(rgb_image, grasps)`` exactly like ``generate_grasps_for_view``.
    """
    # Pass 1: hole-filled silhouette -> grasps spanning the outer contour.
    rgb_image, grasps_filled = generate_grasps_for_view(
        input_file,
        view_name=view_name,
        config_path=config_path,
        mask_method=mask_method,
        provider_kwargs=provider_kwargs,
        provider=provider,
        cfg=cfg,
        points=points,
        colors=colors,
        angle_rad=angle_rad,
        candidate_k=candidate_k,
        view_data=view_data,
    )

    # Fast path (~most views): no structural hole, both masks identical, so a
    # second pass would only recompute the same candidates.
    mask_unfilled = view_data.get("mask_unfilled")
    if not view_data.get("has_holes", False) or mask_unfilled is None:
        return rgb_image, grasps_filled
    if np.array_equal(np.asarray(view_data.get("mask_filled"), dtype=np.uint8),
                      np.asarray(mask_unfilled, dtype=np.uint8)):
        return rgb_image, grasps_filled

    # Pass 2: keep the hole open so candidates can close on the hole wall.
    orig_cleanup = getattr(cfg, "mask_cleanup", None)
    had_cleanup = hasattr(cfg, "mask_cleanup")
    try:
        if cfg is not None:
            # "light"/"heavy" cleanup closes narrow openings again, which would
            # turn the unfilled mask back into the filled one.
            cfg.mask_cleanup = "none"
        _, grasps_unfilled = generate_grasps_for_view(
            input_file,
            view_name=view_name,
            config_path=config_path,
            mask_method=mask_method,
            provider_kwargs=provider_kwargs,
            provider=provider,
            cfg=cfg,
            points=points,
            colors=colors,
            angle_rad=angle_rad,
            candidate_k=candidate_k,
            view_data=view_data,
            masks_override=[mask_unfilled],
        )
    except Exception as exc:
        print(f"  [Warning] hole-aware 2D pass skipped for {view_name}: {exc}")
        return rgb_image, grasps_filled
    finally:
        if cfg is not None:
            if had_cleanup:
                cfg.mask_cleanup = orig_cleanup
            elif hasattr(cfg, "mask_cleanup"):
                del cfg.mask_cleanup

    merged = _merge_unique_2d_grasps(
        grasps_filled,
        grasps_unfilled,
        dist_thresh=float(getattr(cfg, "prune_distance", 20.0)),
        angle_thresh=float(getattr(cfg, "prune_angle", 30.0)),
    )
    added = len(merged) - len(grasps_filled)
    if added > 0:
        print(f"  [hole-aware] {view_name}: {int(view_data.get('n_structural_holes', 0))} "
              f"structural hole(s), {int(view_data.get('structural_hole_area', 0))} px "
              f"-> added {added} hole-aware 2D candidate(s)")
    return rgb_image, merged


def evaluate_candidate_3d(
    grasp_item, *, view_name, view_data, clean_depth, cfg,
    kdtree=None, cloud_pts=None, all_view_looks=None,
    evaluate_all=False, build_geom=True,
):
    cx, cy, theta, w = grasp_item["grasp"]
    verdict = {
        "stage": None,
        "detail": "",
        "origin": None,
        "error": None,
        "pose": None,
        "center_world": None,
        "n_world": None,
        "segments_world": None,
        "wrist_cam": None,
        "grasp_geometry": None,
        "failed_rules": {},
    }

    pose = calculate_grasp_3d_pose(
        view_data["depth"], cx, cy, theta,
        w_2d=w,
        roi_size=cfg.roi_size,
        sigma_factor=cfg.svd_sigma_factor,
        preprocessed_depth=clean_depth,
    )
    if pose is None:
        verdict["stage"] = "P01"
        verdict["detail"] = "3D pose reconstruction returned nothing"
        return verdict
    verdict["pose"] = pose

    centroid = pose["centroid"]
    z_center = pose["z_center"]
    w_3d = pose["w_3d"]
    normal = pose["normal"]
    d_close = pose.get("d_close", None)

    center_world = cam_to_world(np.asarray(centroid, dtype=float), view_data)
    if not np.all(np.isfinite(np.asarray(center_world, dtype=float))):
        verdict["stage"] = "P01"
        verdict["detail"] = "world-space grasp centre is not finite"
        return verdict
    verdict["center_world"] = center_world

    try:
        segments_cam = build_gripper_from_normal(
            centroid, normal, theta - 90.0, w_3d,
            finger_len=cfg.finger_len,
            wrist_len=cfg.wrist_len,
            d_close_vec=d_close,
        )
    except Exception as exc:
        verdict["stage"] = "P02"
        verdict["origin"] = "gripper"
        verdict["detail"] = f"could not build gripper ({exc})"
        verdict["error"] = exc
        return verdict

    wrist_cam = segments_cam[3][1] if segments_cam else None
    segments_world = [
        (cam_to_world(a, view_data), cam_to_world(b, view_data))
        for a, b in segments_cam
    ]
    segments_world = [
        (np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        for a, b in segments_world
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        and float(np.linalg.norm(np.asarray(b) - np.asarray(a))) > DEPTH_EPS
    ]
    verdict["wrist_cam"] = wrist_cam
    verdict["segments_world"] = segments_world
    if len(segments_world) < 4:
        verdict["stage"] = "P02"
        verdict["detail"] = "gripper geometry degenerate (<4 usable segments)"
        return verdict

    nx, ny, nz = np.asarray(normal, dtype=float)
    n_world = (
        (nx * view_data["right"])
        + (ny * view_data["down"])
        + (nz * view_data["look"])
    )
    verdict["n_world"] = n_world

    trace = {}
    accepted = is_valid_grasp_3d(
        centroid, z_center, w_3d, normal, center_world,
        wrist_cam=wrist_cam,
        segments_world=segments_world,
        kdtree=kdtree,
        cloud_pts=cloud_pts,
        view_name=view_name, n_world=n_world,
        view_looks=all_view_looks,
        max_width=getattr(cfg, "max_gripper_width", 0.25),
        d_close=d_close,
        trace=trace,
        evaluate_all=evaluate_all,
    )
    verdict["failed_rules"] = trace.get("failed_rules", {})

    if not accepted:
        verdict["stage"] = trace.get("rule", "R00")
        verdict["detail"] = trace.get("detail", "rejected")
        return verdict

    if build_geom:
        try:
            grasp_geom = build_grasp_geometry(
                segments_world,
                color=VIEW_COLORS.get(view_name, (1.0, 0.0, 1.0)),
                style=getattr(cfg, "grasp_annotation_style", "tube"),
                radius=float(getattr(cfg, "grasp_tube_radius", 0.0012)),
            )
            if grasp_geom is None:
                raise RuntimeError("build_grasp_geometry returned no geometry")
        except Exception as exc:
            verdict["stage"] = "P02"
            verdict["origin"] = "annotation"
            verdict["detail"] = f"line set creation failed ({exc})"
            verdict["error"] = exc
            return verdict
        verdict["grasp_geometry"] = grasp_geom

    verdict["stage"] = "FINAL"
    return verdict


# ---------------------------------------------------------------------------
# Scene Grasp Pipeline: Tabletop Object Extraction & Manipulation
# ---------------------------------------------------------------------------
def run_scene_pipeline(
    input_file,
    points,
    colors,
    cfg,
    method,
    p_kwargs,
    output_dir,
    csv_output,
    model_name,
    max_scene_objects=8,
    target_object_arg=None,
):
    """
    Handles complete 3D tabletop scenes (e.g. data/id1.ply):
    1. Extracts tabletop support plane and candidate objects resting on it.
    2. Uses real RGB colors and high-resolution tabletop rendering for DINO/SAM/Manual selection.
    3. Generates high-quality 3D grasps for target objects on the table (never on walls/floors).
    """
    print("\n" + "=" * 70)
    print(f"  [SCENE MODE] Analyzing 3D Tabletop Scene: {input_file}")
    print("=" * 70)

    objects, scene_info = extract_scene_objects(points, colors, ply_path=input_file)
    z_table = scene_info["z_table"]
    print(f"  -> Detected table support plane at z = {z_table:.4f} m")

    if not objects:
        print("  [Warning] No objects found above the table plane. Falling back to full scene points.")
        return [], []

    # Render high-resolution overview image for AI detection and user GUI selection
    overview_rgb, overview_depth, proj_meta = render_tabletop_overview(
        points, colors, scene_info=scene_info, size=640
    )
    overview_img_path = os.path.join(output_dir, f"{model_name}_tabletop_rgb_overview.png")
    cv2.imwrite(overview_img_path, overview_rgb)
    print(f"  -> Saved realistic tabletop RGB image to: {overview_img_path}")

    # Determine which objects to grasp
    target_objects = []

    if target_object_arg is not None and str(target_object_arg).lower() != "all":
        try:
            tid = int(target_object_arg)
            target_objects = [o for o in objects if o["id"] == tid]
        except ValueError:
            target_objects = [o for o in objects if str(target_object_arg).lower() in o["name"].lower()]

    if not target_objects:
        if method == "manually_detection":
            print("\nOpening Interactive Bounding Box Selector on the tabletop view...")
            boxes = p_kwargs.get("boxes")
            if not boxes:
                try:
                    selected = _select_box_tkinter(overview_rgb, window_title=f"Select Tabletop Object [{model_name}]")
                    if selected:
                        boxes = selected
                except Exception as e:
                    print(f"GUI selection failed ({e}). Please pass --box x1,y1,x2,y2.")
            if boxes:
                parsed_boxes = []
                if len(boxes) == 4 and all(isinstance(c, (int, float)) for c in boxes):
                    parsed_boxes.append([float(c) for c in boxes])
                elif len(boxes) == 4 and all(isinstance(c, str) and not ("," in c or " " in c) for c in boxes):
                    try:
                        parsed_boxes.append([float(c) for c in boxes])
                    except ValueError:
                        pass

                if not parsed_boxes:
                    for b in boxes:
                        if isinstance(b, str):
                            coords = [float(c) for c in b.replace(",", " ").split()]
                            if len(coords) == 4:
                                parsed_boxes.append(coords)
                        elif isinstance(b, (list, tuple)):
                            while len(b) == 1 and isinstance(b[0], (list, tuple)):
                                b = b[0]
                            if len(b) == 4:
                                parsed_boxes.append([float(c) for c in b])

                matched_set = set()
                for i, pbox in enumerate(parsed_boxes):
                    obj_extracted = None
                    try:
                        from mask_sam2 import predict_box_candidates
                        candidates = predict_box_candidates(overview_rgb, [pbox], prefer_sam2=True)
                        if candidates and candidates[0]:
                            best_mask = max(candidates[0], key=lambda x: x[1])[0]
                            if best_mask is not None and np.count_nonzero(best_mask > 0) >= 30:
                                sam_score = float(max(candidates[0], key=lambda x: x[1])[1])
                                save_sam_debug_visualizations(
                                    overview_rgb,
                                    best_mask,
                                    box=pbox,
                                    output_dir=output_dir,
                                    prefix=f"{model_name}_sam2_selected_{i+1}",
                                    label=f"Selected Object {i+1}",
                                    score=sam_score,
                                )
                                obj_extracted = extract_object_from_mask(
                                    best_mask, points, colors, scene_info, proj_meta,
                                    name=f"selected_object_{i+1}", obj_id=i+1
                                )
                                if obj_extracted:
                                    print(f"  [manually_detection] SAM2 successfully segmented object: {len(obj_extracted['points'])} points (size: {obj_extracted['extent'].round(3).tolist()})")
                    except Exception as e:
                        print(f"  [manually_detection] SAM2 fallback to 3D cluster ({e})")

                    if obj_extracted is not None:
                        target_objects.append(obj_extracted)
                    else:
                        print(f"  [Warning] [Fallback to 3D DBSCAN] SAM2 could not segment 3D points for box {pbox}. Falling back to nearest 3D geometric cluster (out of {len(objects)} tabletop objects).")
                        matched_obj = match_box_to_object(pbox, objects, proj_meta)
                        if matched_obj and matched_obj["id"] not in matched_set:
                            matched_set.add(matched_obj["id"])
                            target_objects.append(matched_obj)

                if target_objects:
                    names = ", ".join([f"{o['name']} ({len(o['points'])} pts)" for o in target_objects])
                    print(f"  -> User selected object(s): {names}")
                elif parsed_boxes:
                    print(f"  [Warning] [Fallback to 3D DBSCAN] Could not match drawn box to a 3D object. Extracted {len(objects)} tabletop objects resting on the table via DBSCAN fallback.")
                    target_objects = objects[:1]
                else:
                    print(f"  [Warning] [Fallback to 3D DBSCAN] No box was drawn. Extracted {len(objects)} tabletop objects resting on the table via DBSCAN fallback.")
                    target_objects = objects[:max_scene_objects]
            else:
                print(f"  [Warning] [Fallback to 3D DBSCAN] No bounding box was selected. Extracted {len(objects)} tabletop objects resting on the table via DBSCAN fallback.")
                target_objects = objects[:max_scene_objects]

        elif method == "dino_sam":
            prompt = p_kwargs.get("prompt") or getattr(cfg, "dino_prompt", "object")
            print(f"\nRunning Grounding DINO detection on tabletop view with prompt: '{prompt}'")
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                processor, gdino_model = load_gdino(device)
                box_th = float(p_kwargs.get("box_threshold", getattr(cfg, "dino_box_threshold", 0.25)))
                text_th = float(p_kwargs.get("text_threshold", getattr(cfg, "dino_text_threshold", 0.10)))
                max_obj = int(p_kwargs.get("max_objects", getattr(cfg, "dino_max_objects", 5)))

                detections = detect_boxes_for_phrase(
                    overview_rgb, prompt, processor, gdino_model, device,
                    box_threshold=box_th, text_threshold=text_th, max_candidates=max_obj
                )
                print(f"  -> Grounding DINO found {len(detections)} detection(s) matching '{prompt}'.")

                annotated_ov = overview_rgb.copy()
                matched_set = set()
                for score, box, label in detections:
                    x1, y1, x2, y2 = [int(round(c)) for c in box]
                    cv2.rectangle(annotated_ov, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_ov, f"{label} {score:.2f}", (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    obj_extracted = None
                    try:
                        from mask_sam2 import predict_box_candidates
                        candidates = predict_box_candidates(overview_rgb, [box], prefer_sam2=True)
                        if candidates and candidates[0]:
                            best_mask = max(candidates[0], key=lambda x: x[1])[0]
                            if best_mask is not None and np.count_nonzero(best_mask > 0) >= 30:
                                save_sam_debug_visualizations(
                                    overview_rgb,
                                    best_mask,
                                    box=box,
                                    output_dir=output_dir,
                                    prefix=f"{model_name}_dino_sam_{len(target_objects)+1}",
                                    label=f"{label}",
                                    score=float(score),
                                )
                                obj_extracted = extract_object_from_mask(
                                    best_mask, points, colors, scene_info, proj_meta,
                                    name=f"{label}_{len(target_objects)+1}", obj_id=len(target_objects)+1
                                )
                    except Exception:
                        pass

                    if obj_extracted is not None:
                        target_objects.append(obj_extracted)
                    else:
                        print(f"  [dino_sam] Note: Box {box} detected by DINO could not be isolated in 3D by SAM2. Skipping fallback to DBSCAN.")

                cv2.imwrite(os.path.join(output_dir, f"{model_name}_dino_detections.png"), annotated_ov)
            except Exception as e:
                print(f"  [Warning] Grounding DINO error ({e}).")

            if not target_objects:
                print("\n" + "=" * 70)
                print(f"  [dino_sam] RESULT: Grounding DINO detected 0 objects for '{prompt}'.")
                print("  -> NO fallback to 3D DBSCAN clustering is performed.")
                print("  -> 0 grasps will be generated.")
                print(f"  -> Reason: DINO confidence was below threshold (box_threshold={box_th:.2f}).")
                print("  -> Recommendations:")
                print("     1. Lower the threshold: --box-threshold 0.15 or 0.20")
                print("     2. Use visual descriptors: e.g. --prompt 'yellow object' or 'red object'")
                print("     3. Use manually_detection (Option 6) to draw the bounding box directly")
                print("=" * 70 + "\n")
                # Do NOT fall back to objects!

        else:
            # silhouette, sam_auto, sam2_auto, opencv methods
            print(f"  [Warning] [Fallback to 3D DBSCAN] Method '{method}' in 3D scene mode: Extracted {len(objects)} tabletop objects resting on the table via preliminary 3D geometric clusters.")
            target_objects = objects[:max_scene_objects]

    if not target_objects:
        print("\n[SCENE MODE] 0 objects targeted. Skipping grasp calculation.")
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "object", "view", "rank", "x_world", "y_world", "z_world",
                "theta", "width", "roll", "pitch", "nx_world", "ny_world", "nz_world"
            ])
        return [], []

    print(f"\nTargeting {len(target_objects)} object(s) for 3D grasp calculation:")
    for obj in target_objects:
        print(f"  - {obj['name']}: {len(obj['points'])} points, center={obj['center'].round(3).tolist()}")

    gripper_lines_list = []
    csv_rows = []
    views_to_process = list(ALL_VIEWS)

    all_annotated_views = {}

    for obj in target_objects:
        obj_name = obj["name"]
        obj_pts = obj["points"]
        obj_cols = obj["colors"]

        print(f"\n{'-'*10}\n--- Calculating Grasps for {obj_name} ---")
        for view_name in views_to_process:
            try:
                candidate_k = getattr(cfg, "candidate_pool_size", 12)
                top_k = getattr(cfg, "top_k", 6)
                rgb_image, best_grasps = generate_grasps_for_view(
                    None,
                    view_name=view_name,
                    config_path=None,
                    mask_method="silhouette" if method in ("silhouette", "manually_detection", "dino_sam") else method,
                    cfg=cfg,
                    points=obj_pts,
                    colors=obj_cols,
                    candidate_k=candidate_k,
                )

                if not best_grasps:
                    continue

                view_key = f"{obj_name}_{view_name}"
                view_data = build_view(obj_pts, obj_cols, view=view_name, cfg=cfg)
                depth_map = view_data["depth"]
                view_mask = (depth_map > 0).astype(np.uint8) * 255
                cv2.imwrite(os.path.join(output_dir, f"{model_name}_{view_key}_mask.png"), view_mask)
                clean_depth = preprocess_depth(
                    depth_map,
                    ground_tol=getattr(cfg, "ground_tol", 0.003),
                    kernel_size=getattr(cfg, "morph_kernel_size", 5),
                    bilateral_d=getattr(cfg, "bilateral_d", 9),
                    bilateral_sigma_color=getattr(cfg, "bilateral_sigma_color", 0.02),
                    bilateral_sigma_space=getattr(cfg, "bilateral_sigma_space", 5),
                )
                view_color = VIEW_COLORS.get(view_name, (1.0, 0.0, 1.0))
                view_valid_grasps = []

                for grasp_item in best_grasps:
                    cx, cy, theta, w = grasp_item["grasp"]
                    rank = grasp_item["rank"]

                    pose_info = calculate_grasp_3d_pose(
                        depth_map, cx, cy, theta,
                        w_2d=w,
                        roi_size=cfg.roi_size,
                        sigma_factor=cfg.svd_sigma_factor,
                        preprocessed_depth=clean_depth,
                    )
                    if pose_info is None:
                        continue

                    centroid = pose_info["centroid"]
                    z_center = pose_info["z_center"]
                    w_3d = pose_info["w_3d"]
                    normal = pose_info["normal"]
                    roll = pose_info["roll"]
                    pitch = pose_info["pitch"]
                    d_close = pose_info.get("d_close", None)

                    center_world = cam_to_world(np.asarray(centroid, dtype=float), view_data)
                    if not np.all(np.isfinite(np.asarray(center_world, dtype=float))):
                        continue

                    if not is_valid_grasp_3d(centroid, z_center, w_3d, normal, center_world,
                                            max_width=getattr(cfg, 'max_gripper_width', 0.25),
                                            d_close=d_close):
                        continue

                    try:
                        segments_cam = build_gripper_from_normal(
                            centroid, normal, theta - 90.0, w_3d,
                            finger_len=cfg.finger_len,
                            wrist_len=cfg.wrist_len,
                            d_close_vec=d_close,
                        )
                        segments_world = [
                            (cam_to_world(a, view_data), cam_to_world(b, view_data))
                            for a, b in segments_cam
                        ]
                        segments_world = [
                            (np.asarray(a, dtype=float), np.asarray(b, dtype=float))
                            for a, b in segments_world
                            if np.all(np.isfinite(a)) and np.all(np.isfinite(b))
                            and float(np.linalg.norm(np.asarray(b) - np.asarray(a))) > DEPTH_EPS
                        ]
                        if not segments_world:
                            continue

                        grasp_geom = build_grasp_geometry(
                            segments_world,
                            color=view_color,
                            style=getattr(cfg, "grasp_annotation_style", "tube"),
                            radius=float(getattr(cfg, "grasp_tube_radius", 0.0012)),
                        )
                        if grasp_geom is None:
                            continue
                        gripper_lines_list.append(grasp_geom)
                        view_valid_grasps.append(grasp_item)

                        nx, ny, nz = np.asarray(normal, dtype=float)
                        n_world = (
                            (nx * view_data["right"])
                            + (ny * view_data["down"])
                            + (nz * view_data["look"])
                        )

                        csv_rows.append([
                            obj_name, view_name, rank,
                            round(float(center_world[0]), 4), round(float(center_world[1]), 4), round(float(center_world[2]), 4),
                            round(float(theta), 2), round(float(w), 2),
                            round(float(roll), 2) if roll is not None else 0.0,
                            round(float(pitch), 2) if pitch is not None else 0.0,
                            round(float(n_world[0]), 4), round(float(n_world[1]), 4), round(float(n_world[2]), 4),
                        ])
                        if len(view_valid_grasps) >= top_k:
                            break
                    except Exception:
                        continue

                annotated_view = draw_2d_grasps(rgb_image, view_valid_grasps, title=f"{obj_name} {view_name.upper()} ({len(view_valid_grasps)} grasps)")
                all_annotated_views[view_key] = annotated_view
                cv2.imwrite(os.path.join(output_dir, f"{model_name}_{view_key}_2d_grasps.png"), annotated_view)
                cv2.imwrite(os.path.join(output_dir, f"{model_name}_{view_key}_raw.png"), rgb_image)
            except Exception as e:
                print(f"  [skip] Failed to process {view_name} view for {obj_name}: {e}")

    # Save multi-view montage of top object
    if all_annotated_views:
        sample_views = dict(list(all_annotated_views.items())[:6])
        montage = create_multiview_montage(
            sample_views,
            view_order=list(sample_views.keys()),
            title=f"{model_name} (Scene Mode) - 2D Grasps ({len(csv_rows)} 3D grasps)",
        )
        if montage is not None:
            cv2.imwrite(os.path.join(output_dir, f"{model_name}_all_views_2d_grasps.png"), montage)

    print(f"\nStep 3: Saving {len(csv_rows)} grasps to {csv_output}...")
    with open(csv_output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "object", "view", "rank", "x_world", "y_world", "z_world",
            "theta", "width", "roll", "pitch", "nx_world", "ny_world", "nz_world"
        ])
        writer.writerows(csv_rows)

    return gripper_lines_list, csv_rows

def get_xy_rotation_angle(geometry):
    """Calculates the rotation angle to align the flat edges using OpenCV's MinAreaRect."""
    if isinstance(geometry, o3d.geometry.PointCloud):
        pts = np.asarray(geometry.points)
    else:
        pts = np.asarray(geometry.vertices)

    # 1. Isolate the points on the XY plane
    xy_points = pts[:, :2].astype(np.float32)

    # 2. Use OpenCV's Minimum Area Rectangle algorithm
    # This evaluates the physical outer boundary (Convex Hull), guaranteeing
    # it locks onto the flat edges of the cube, completely ignoring diagonals.
    (center_x, center_y), (width, height), angle_deg = cv2.minAreaRect(xy_points)

    # 3. Ensure we align with the primary edge
    if width < height:
        angle_deg += 90.0

    angle_rad = np.radians(angle_deg)

    return angle_rad
# ---------------------------------------------------------------------------
# Pipeline Execution
# ---------------------------------------------------------------------------
def run_pipeline(
    input_file,
    config_file=None,
    csv_output="all_views_grasps.csv",
    output_dir=None,
    mask_method=None,
    provider_kwargs=None,
    show_3d_plot=None,
    renderer="gui",
    point_size=None,
    background=None,
    show_frame=False,
    cfg_overrides=None,
    mode="auto",
    target_object=None,
    max_scene_objects=8,
):
    cfg = load_config(config_file)
    if cfg_overrides:
        for k, v in cfg_overrides.items():
            if v is not None:
                setattr(cfg, k, v)

    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "output")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isabs(csv_output) and os.path.dirname(csv_output) == "":
        csv_output = os.path.join(output_dir, csv_output)

    model_name = Path(input_file).stem

    method = mask_method or getattr(cfg, "mask_method", "silhouette")
    mode = mode or getattr(cfg, "mode", "auto")
    renderer = renderer or getattr(cfg, "renderer", "legacy")
    if max_scene_objects is None:
        max_scene_objects = getattr(cfg, "max_scene_objects", 8)
    if show_3d_plot is not None:
        cfg.show_3d_plot = show_3d_plot

    p_kwargs = dict(provider_kwargs or {})

    set_random_seeds(int(getattr(cfg, "random_seed", 42)))
    print(f"\nStep 2: Loading 3D model: {input_file}")
    kind, geometry = load_geometry(input_file)
    extent = geometry.get_max_bound() - geometry.get_min_bound()
    if np.max(extent) > 2.0:
        geometry.scale(0.001, center=(0, 0, 0))
        print(f"  -> Detected millimeter CAD units ({extent[0]:.1f} x {extent[1]:.1f} x {extent[2]:.1f} mm); auto-scaled to meters (x0.001) for robot gripper compatibility.")
    if not p_kwargs.get("quiet", False):
        describe_geometry(kind, geometry)

    points, colors = prepare_pipeline_points(kind, geometry)
    print(f"Loaded {kind} with {len(points)} projection points using '{method}' masking method ...")

    # Detect whether this is a full 3D tabletop scene
    is_scene = False
    if mode == "scene":
        is_scene = True
    elif mode == "auto":
        is_scene = is_scene_point_cloud(points, ply_path=input_file)

    # --- CALCULATE PCA CAMERA ROTATION ANGLE (Isolated objects only) ---
    camera_angle_rad = 0.0
    no_align = p_kwargs.get("no_align", False)
    if not is_scene and not no_align:
        camera_angle_rad = get_xy_rotation_angle(geometry)
        if abs(camera_angle_rad) > 1e-4:
            print(f"  -> Applied XY Auto-Alignment: Rotating camera views by {-np.degrees(camera_angle_rad):.2f} degrees")
        else:
            print("  -> Object is already axis-aligned; keeping canonical camera views.")
    # -------------------------------------------------------------------

    if is_scene:
        gripper_lines_list, csv_rows = run_scene_pipeline(
            input_file=input_file,
            points=points,
            colors=colors,
            cfg=cfg,
            method=method,
            p_kwargs=p_kwargs,
            output_dir=output_dir,
            csv_output=csv_output,
            model_name=model_name,
            max_scene_objects=max_scene_objects,
            target_object_arg=target_object,
        )
    else:
        # Isolated CAD object mode
        _collision_ctx = build_object_collision_context(geometry, points, cfg)
        collision_kdtree = _collision_ctx["kdtree"]
        _cloud_pts = _collision_ctx["cloud_pts"]
        
        provider = build_mask_provider(method, p_kwargs, cfg)

        gripper_lines_list = []
        csv_rows = []
        view_annotated = {}
        views_to_process = list(ALL_VIEWS)
        all_view_looks = {v: get_view_axes(v, angle_rad=camera_angle_rad)[2] for v in views_to_process}

        print("\nProcessing Views and Calculating 3D Geometry...")
        for view_name in views_to_process:
            print(f"--- Processing {view_name.upper()} View ---")
            try:
                candidate_k = getattr(cfg, "candidate_pool_size", 12)
                top_k = getattr(cfg, "top_k", 6)

                # 1. Build the projection first: it decides whether this view has a
                #    structural hole (mug handle, ring, cavity) and it is handed to the
                #    grasp generator instead of being rebuilt there.
                view_data = build_view(points, colors, view=view_name, cfg=cfg, angle_rad=camera_angle_rad)

                # 2. 2D candidates. A hole-free view runs a single pass; a hole-bearing
                #    view adds a second, hole-aware pass on the unfilled mask.
                rgb_image, best_grasps = generate_dual_mask_grasps_for_view(
                    input_file,
                    view_name=view_name,
                    view_data=view_data,
                    config_path=config_file,
                    mask_method=method,
                    provider_kwargs=p_kwargs,
                    provider=provider,
                    cfg=cfg,
                    points=points,
                    colors=colors,
                    angle_rad=camera_angle_rad,
                    candidate_k=candidate_k,
                )

                # Clean depth so grasp width can align with local continuous surface
                depth_map = view_data["depth"]
                clean_depth = preprocess_depth(
                    depth_map,
                    ground_tol=getattr(cfg, "ground_tol", 0.003),
                    kernel_size=getattr(cfg, "morph_kernel_size", 5),
                    bilateral_d=getattr(cfg, "bilateral_d", 9),
                    bilateral_sigma_color=getattr(cfg, "bilateral_sigma_color", 0.02),
                    bilateral_sigma_space=getattr(cfg, "bilateral_sigma_space", 5),
                )

                view_valid_grasps = []

                # main.py and tools/grasp_rule_funnel.py share this single
                # evaluation, so both always keep exactly the same grasps.
                for grasp_item in best_grasps:
                    cx, cy, theta, w = grasp_item["grasp"]
                    rank = grasp_item["rank"]

                    verdict = evaluate_candidate_3d(
                      grasp_item,
                      view_name=view_name,
                      view_data=view_data,
                      clean_depth=clean_depth,
                      cfg=cfg,
                      kdtree=collision_kdtree,
                      cloud_pts=_cloud_pts,
                      all_view_looks=all_view_looks,
                  )
                    if verdict["stage"] == "P02" and verdict["error"] is not None:
                        reason = ("could not build gripper"
                                  if verdict["origin"] == "gripper"
                                  else "line set creation failed")
                        print(f"  [skip] {view_name} rank {rank}: {reason} ({verdict['error']})")
                        continue
                    if verdict["stage"] != "FINAL":
                        continue
# کد جدید که باید در main.py جایگزین شود:
                    center_world = verdict["center_world"]
                    n_world = verdict["n_world"]
                    roll = verdict["pose"]["roll"]
                    pitch = verdict["pose"]["pitch"]
                    w_3d = verdict["pose"]["w_3d"]

                    P1_w = np.asarray(verdict["segments_world"][0][0], dtype=float)
                    P2_w = np.asarray(verdict["segments_world"][1][0], dtype=float)
                    d_vec = P1_w - P2_w
                    d_norm = float(np.linalg.norm(d_vec))
                    d_world = (d_vec / d_norm) if d_norm > DEPTH_EPS else np.array([1.0, 0.0, 0.0])

                    gripper_lines_list.append(verdict["grasp_geometry"])
                    view_valid_grasps.append(grasp_item)

                    csv_rows.append([
                        "target_object", view_name, rank,
                        round(float(center_world[0]), 4), round(float(center_world[1]), 4), round(float(center_world[2]), 4),
                        round(float(theta), 2), round(float(w), 2),
                        round(float(roll), 2) if roll is not None else 0.0,
                        round(float(pitch), 2) if pitch is not None else 0.0,
                        round(float(n_world[0]), 4), round(float(n_world[1]), 4), round(float(n_world[2]), 4),
                        round(float(w_3d), 5),
                        round(float(d_world[0]), 5), round(float(d_world[1]), 5), round(float(d_world[2]), 5),
                    ])
                    if len(view_valid_grasps) >= top_k:
                        break

                title = f"{view_name.upper()} ({len(view_valid_grasps)} grasps)"
                annotated_view = draw_2d_grasps(rgb_image, view_valid_grasps, title=title)
                view_annotated[view_name] = annotated_view

                view_grasp_img_path = os.path.join(output_dir, f"{model_name}_{view_name}_2d_grasps.png")
                cv2.imwrite(view_grasp_img_path, annotated_view)

                view_raw_img_path = os.path.join(output_dir, f"{model_name}_{view_name}_raw.png")
                cv2.imwrite(view_raw_img_path, rgb_image)
            except Exception as e:
                print(f"Failed to process {view_name}: {e}")

        if view_annotated:
            montage = create_multiview_montage(
                view_annotated,
                view_order=views_to_process,
                title=f"{model_name} ({method}) - Multi-View 2D Grasps ({len(csv_rows)} 3D grasps)",
            )
            if montage is not None:
                montage_path = os.path.join(output_dir, f"{model_name}_all_views_2d_grasps.png")
                cv2.imwrite(montage_path, montage)

        print(f"\nStep 3: Saving {len(csv_rows)} grasps to {csv_output}...")
        with open(csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "object", "view", "rank", "x_world", "y_world", "z_world",
                "theta", "width", "roll", "pitch", "nx_world", "ny_world", "nz_world",
                "w_3d_m", "dx_world", "dy_world", "dz_world"
            ])
            writer.writerows(csv_rows)

    print(f"\nStep 3b: Saved 2D view images to: {output_dir}")

    # Step 3c: Save 4-view 3D visualization screenshot
    if gripper_lines_list:
        vis_3d_path = os.path.join(output_dir, f"{model_name}_3d_grasps_vis.png")
        try:
            render_multi_angle_3d(geometry, gripper_lines_list, output_path=vis_3d_path, title=f"{model_name} 3D Grasps")
            print(f"Step 3c: Saved 3D multi-angle visualization to: {vis_3d_path}")
        except Exception as e:
            print(f"Step 3c: Could not save 3D visualization: {e}")

    if cfg.show_3d_plot:
        if not gripper_lines_list:
            print("\nStep 4: 0 grasps were generated. Skipping 3D visualization.")
            return csv_output
        print("\nStep 4: Opening Interactive Open3D Window...")
        title = f"{os.path.basename(input_file)} ({method})"
        bg = tuple(background) if background is not None else (0.08, 0.08, 0.10)
        pt_size = point_size if point_size is not None else float(getattr(cfg, "render_point_size", 2.0))
        ln_width = float(getattr(cfg, "render_line_width", 15.0))

        if renderer == "gui":
            show_gui(
                kind=kind,
                geometry=geometry,
                gripper_lines_list=gripper_lines_list,
                title=title,
                point_size=pt_size,
                line_width=ln_width,
                show_frame=show_frame,
                background=bg,
            )
        else:
            show_legacy(
                kind=kind,
                geometry=geometry,
                gripper_lines_list=gripper_lines_list,
                title=title,
                point_size=pt_size,
                line_width=ln_width,
                show_frame=show_frame,
                background=bg,
            )
    else:
        print("\nStep 4: 3D visualization disabled. Processing complete.")

    return csv_output


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    args, parser = parse_args()

    # Masking method: interactive menu if not passed via CLI
    method = args.mask_method
    interactive_kwargs = {}
    if not method:
        method = _pick_method_interactive()
        interactive_kwargs = _prompt_for_method_interactive(method)
    elif method.lower() in ("opencv_methods", "opencv"):
        method = _pick_opencv_submethod_interactive()
        interactive_kwargs = _prompt_for_method_interactive(method)

    # 3D input model
    input_file = args.input or "data/nontextured7.ply"
    if not os.path.isabs(input_file):
        cand = os.path.join(PROJECT_ROOT, input_file)
        if os.path.exists(cand):
            input_file = cand

    config_file = args.config
    if config_file and not os.path.isabs(config_file):
        cand = os.path.join(PROJECT_ROOT, config_file)
        if os.path.exists(cand):
            config_file = cand

    csv_output = args.csv_output
    if not os.path.isabs(csv_output):
        csv_output = os.path.join(PROJECT_ROOT, "output", csv_output)

    # Build provider kwargs, combining CLI flags and interactive prompts
    provider_kwargs = {}
    if args.quiet:
        provider_kwargs["quiet"] = True
    if getattr(args, "no_align", False):
        provider_kwargs["no_align"] = True

    if method == "dino_sam":
        prompt = args.prompt or interactive_kwargs.get("prompt")
        if not prompt:
            parser.error("dino_sam requires --prompt (e.g. --prompt 'cup', 'box', 'can', or 'all')")
        provider_kwargs["prompt"] = prompt
        if args.box_threshold is not None:
            provider_kwargs["box_threshold"] = args.box_threshold
        if args.text_threshold is not None:
            provider_kwargs["text_threshold"] = args.text_threshold
        if args.max_objects is not None:
            provider_kwargs["max_objects"] = args.max_objects
    elif method == "manually_detection":
        boxes = args.box or interactive_kwargs.get("box")
        if boxes:
            provider_kwargs["boxes"] = boxes
    elif method == "from_file":
        files = args.mask_files or interactive_kwargs.get("mask_files")
        if not files:
            parser.error("from_file requires --mask-files path1 path2 ...")
        provider_kwargs["files"] = files
        provider_kwargs["mask_paths"] = files
    elif method in ("color_keying", "grabcut", "watershed"):
        if args.single_object:
            provider_kwargs["single_object"] = True

    show_3d = False if args.no_vis else None

    cfg_overrides = {
        "top_k": args.top_k,
        "min_width": args.min_width,
        "prune_distance": args.prune_distance,
        "prune_angle": args.prune_angle,
        "geometry_angle_tolerance": args.geometry_angle_tolerance,
        "middle_points_dist": args.middle_points_dist,
        "best_diversity_dist": args.best_diversity_dist,
        "best_diversity_angle": args.best_diversity_angle,
        "mask_cleanup": args.mask_cleanup,
        "grasp_tube_radius": args.grasp_radius,
        "grasp_annotation_style": args.grasp_style,
    }

    output_dir = args.output_dir or os.path.join(PROJECT_ROOT, "output")

    run_pipeline(
        input_file=input_file,
        config_file=config_file,
        csv_output=csv_output,
        output_dir=output_dir,
        mask_method=method,
        provider_kwargs=provider_kwargs,
        show_3d_plot=show_3d,
        renderer=args.renderer,
        point_size=args.point_size,
        background=args.background,
        show_frame=args.show_frame,
        cfg_overrides=cfg_overrides,
        mode=args.mode,
        target_object=args.target_object,
        max_scene_objects=args.max_scene_objects,
    )


if __name__ == "__main__":
    main()
