"""
config.py
---------
Central tunables and default settings for the generic 2D and 3D grasp pipeline.
All parameters previously split between config.json and config.py are merged here.
Modifying any parameter here immediately takes effect across the entire pipeline.
"""

import os
import json
from types import SimpleNamespace


# ===========================================================================
# 1. 2D Canonical Canvas & Projection Space
# ===========================================================================
# Grasp geometry is computed on a 256x256 canvas where the object fills
# a ~200px square (crop -> pad -> resize).
IMAGE_SIZE = 256
TARGET_SPAN = 200.0
TARGET_IMAGE_SIZE = float(IMAGE_SIZE)
TARGET_OBJ_SIZE = float(TARGET_SPAN)


# ===========================================================================
# 2. Segmentation & Mask Preprocessing
# ===========================================================================
# Default mask generation method:
#   "sam_auto", "silhouette", "color_keying", "grabcut", "watershed",
#   "dino_sam", "manually_detection", "from_file"

# Mask cleanup before grasp generation:
#   "light" - remove only tiny specks, keep real object parts.
#   "none"  - use the mask unchanged.
#   "heavy" - aggressive speck and hole removal.
MASK_CLEANUP_MODE = "light"
MASK_CLEANUP = "light"
MASK_MIN_COMPONENT_AREA = 40
MASK_MORPH_KERNEL_SIZE = 3

# Structural-hole detection (see ``Files/view_plot.py: build_view``).
# Every enclosed background region of the projected silhouette is a hole. Small
# ones (area < STRUCTURAL_HOLE_MIN_AREA px) are sparse point-cloud pinholes and
# are always filled; larger ones are real topological openings (mug handle,
# ring, hollow cavity). Only a view that contains at least one structural hole
# pays for the second, hole-aware 2D grasp pass.
STRUCTURAL_HOLE_MIN_AREA = 40

# Grounding DINO detection parameters (when using "dino_sam")
DINO_PROMPT = None
DINO_BOX_THRESHOLD = 0.35
DINO_TEXT_THRESHOLD = 0.10
DINO_MAX_OBJECTS = 8


# ===========================================================================
# 3. Grasp Geometry & Candidate Pruning
# ===========================================================================
# Angular tolerance of geometric keypoint checks in degrees.
# 10.0 accommodates perspective rims, slanted lids, and non-strictly-parallel edges.
GRASP_GEOMETRY_ANGLE_TOLERANCE = 10.0
GEOMETRY_ANGLE_TOLERANCE = 10.0

# Spacing between search points along skeleton branches in 256x256 canonical space.
SKELETON_MIDDLE_POINTS_DIST = 35.0
MIDDLE_POINTS_DIST = 30.0

# Duplicate-grasp pruning (applied after geometric candidate generation).
GRASP_PRUNE_DISTANCE_THRESHOLD = 20.0
GRASP_PRUNE_ANGLE_THRESHOLD = 30.0
PRUNE_DISTANCE = 20.0
PRUNE_ANGLE = 30.0


# ===========================================================================
# 4. Best Grasps Selection & Diversity Ranking
# ===========================================================================
# Ranked, diverse, width-first grasp selection per object.
BEST_GRASPS_TOP_K = 15
CANDIDATE_POOL_SIZE = 15

# Random seed for deterministic reproducibility across runs.
RANDOM_SEED = 42


# Minimum grasp opening width in pixels.
BEST_GRASPS_MIN_WIDTH = 10.0
MIN_GRASP_WIDTH_3D = 0.008

# Diversity distance (pixels) and angle (degrees) between retained best grasps.
BEST_GRASPS_DIVERSITY_DIST = 50.0

BEST_GRASPS_DIVERSITY_ANGLE = 50.0


# Weight for central grasping preference.
CENTRALITY_WEIGHT = 0.05


# ===========================================================================
# 5. Depth Preprocessing, Filtering & Culling
# ===========================================================================
# Depth quartile culling filter to eliminate background bleed on hollow/rim surfaces.
CULL_PERCENTILE = 5
CULL_WINDOW_SIZE = 35
CULL_FLAT_TOLERANCE = 0.015


# ===========================================================================
# 6. 3D Surface Normal Estimation & Gripper Geometry
# ===========================================================================
# Pixel radius around grasp center for local surface normal estimation (SVD plane fit).
ROI_SIZE = 2

# Ground/support plane tolerance (meters) for isolating tabletop objects.
GROUND_TOL = 0.003

# Morphological kernel size and bilateral filter tunables for depth map smoothing.
MORPH_KERNEL_SIZE = 5
BILATERAL_D = 9
BILATERAL_SIGMA_COLOR = 0.02
BILATERAL_SIGMA_SPACE = 5

# Outlier rejection factor for SVD surface normal estimation.
SVD_SIGMA_FACTOR = 1.0

# Physical robot gripper dimensions (in meters) for 3D visualization and unprojection.
FINGER_LEN = 0.055
WRIST_LEN = 0.02
MAX_GRIPPER_WIDTH = 0.25


# ===========================================================================
# 7. Pipeline Mode & Scene Detection
# ===========================================================================
# Processing mode: "auto" (detects scene vs CAD model), "scene" (tabletop scene), "object" (isolated model)
PIPELINE_MODE = "auto"

# Maximum number of tabletop objects to isolate and process in scene mode.
MAX_SCENE_OBJECTS = 8


# ===========================================================================
# 8. Visualization & Rendering Options
# ===========================================================================
# Renderer backend: "legacy" (OpenGL) or "gui" (Open3D Filament)
RENDERER = "gui"
RENDER_POINT_SIZE = 4.0
RENDER_LINE_WIDTH = 10.0
SHOW_3D_PLOT = True

# Grasp annotation style in the final 3D window:
#   "tube" - real 3D cylinder meshes (recommended). The legacy Open3D renderer
#            forwards LineSet width to glLineWidth, which most GPU drivers clamp
#            to ~1 px, so RENDER_LINE_WIDTH often has no visible effect.
#   "line" - the old LineSet behaviour, using RENDER_LINE_WIDTH.
GRASP_ANNOTATION_STYLE = "tube"

# Radius (meters) of each grasp tube when GRASP_ANNOTATION_STYLE == "tube".
# 0.004 m == 4 mm. Increase this to make the grasp annotations thicker.
GRASP_TUBE_RADIUS = 0.002
SAVE_3D_VIS = True


# ===========================================================================
# Central Configuration Dictionary & Loader
# ===========================================================================
DEFAULT_CONFIG = {
    # Mask & segmentation
    "mask_cleanup": MASK_CLEANUP_MODE,
    "mask_cleanup_mode": MASK_CLEANUP_MODE,
    "mask_min_component_area": MASK_MIN_COMPONENT_AREA,
    "mask_morph_kernel_size": MASK_MORPH_KERNEL_SIZE,
    "min_hole_area": STRUCTURAL_HOLE_MIN_AREA,

    # Grounding DINO detection
    "dino_prompt": DINO_PROMPT,
    "dino_box_threshold": DINO_BOX_THRESHOLD,
    "dino_text_threshold": DINO_TEXT_THRESHOLD,
    "dino_max_objects": DINO_MAX_OBJECTS,

    # 2D Geometry & candidate generation
    "prune_distance": GRASP_PRUNE_DISTANCE_THRESHOLD,
    "prune_angle": GRASP_PRUNE_ANGLE_THRESHOLD,
    "geometry_angle_tolerance": GRASP_GEOMETRY_ANGLE_TOLERANCE,
    "middle_points_dist": SKELETON_MIDDLE_POINTS_DIST,

    # Best grasps selection
    "top_k": BEST_GRASPS_TOP_K,
    "candidate_pool_size": CANDIDATE_POOL_SIZE,
    "min_width": BEST_GRASPS_MIN_WIDTH,
    "min_grasp_width_3d": MIN_GRASP_WIDTH_3D,
    "best_diversity_dist": BEST_GRASPS_DIVERSITY_DIST,
    "best_diversity_angle": BEST_GRASPS_DIVERSITY_ANGLE,
    "centrality_weight": CENTRALITY_WEIGHT,

    # Projection canvas
    "image_size": IMAGE_SIZE,
    "target_span": TARGET_SPAN,
    "target_obj_size": TARGET_OBJ_SIZE,
    "target_image_size": TARGET_IMAGE_SIZE,

    # Depth culling
    "cull_percentile": CULL_PERCENTILE,
    "cull_window_size": CULL_WINDOW_SIZE,
    "cull_flat_tolerance": CULL_FLAT_TOLERANCE,

    # 3D Normal & gripper
    "roi_size": ROI_SIZE,
    "ground_tol": GROUND_TOL,
    "morph_kernel_size": MORPH_KERNEL_SIZE,
    "bilateral_d": BILATERAL_D,
    "bilateral_sigma_color": BILATERAL_SIGMA_COLOR,
    "bilateral_sigma_space": BILATERAL_SIGMA_SPACE,
    "svd_sigma_factor": SVD_SIGMA_FACTOR,
    "finger_len": FINGER_LEN,
    "wrist_len": WRIST_LEN,
    "max_gripper_width": MAX_GRIPPER_WIDTH,

    # Mode & Scene
    "mode": PIPELINE_MODE,
    "max_scene_objects": MAX_SCENE_OBJECTS,

    # Visualization
    "renderer": RENDERER,
    "render_point_size": RENDER_POINT_SIZE,
    "render_line_width": RENDER_LINE_WIDTH,
    "grasp_annotation_style": GRASP_ANNOTATION_STYLE,
    "grasp_tube_radius": GRASP_TUBE_RADIUS,
    "show_3d_plot": SHOW_3D_PLOT,
}


def load_config(config_path=None):
    """
    Loads pipeline configuration.
    If a valid JSON file is provided (e.g. from demo_configs/),
    its values override the defaults.
    Otherwise, returns the centralized default parameters from config.py.
    """
    config = DEFAULT_CONFIG.copy()
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                user_config = json.load(f)
                config.update(user_config)
                print(f"Loaded custom configuration from {config_path}")
        except Exception as e:
            print(f"Warning: Could not read {config_path}: {e}. Using config.py defaults.")
    return SimpleNamespace(**config)


def get_config():
    """Returns the centralized default configuration as a SimpleNamespace."""
    return SimpleNamespace(**DEFAULT_CONFIG)
